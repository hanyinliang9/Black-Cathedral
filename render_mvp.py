from __future__ import annotations

# Single-file, no-handholding IR generator.
# Started as Monte Carlo grains; later bolted on bell cells for musicality.

import argparse
import math
import os
import re
from dataclasses import dataclass

import numpy as np
import soundfile as sf


@dataclass
class IRConfig:
    # Monte Carlo bed (first pass; no guards)
    duration_s: float = 4.0
    sample_rate: float = 192000.0

    # ----------------------------------
    # grain arrival parameters
    #----------------------------------

    rate_per_s: float | list[float] = 1500.0
    # rate of poisson arrivals per second
    decay_s: float | list[float] = 60.0
    gamma_shape: float | list[float] = 1.5
    # each arrival amplitude ~ Gamma(shape, scale)
    gamma_scale: float | list[float] = 0.12
    itd_ms: float | list[float] = 1.2
    width: float | list[float] = 0.5
    add_direct: bool = True
    # those do not go through the Monte Carlo process
    direct_energy: float = 0.9
    seed: int = 1234
    # doesn't really guarantee reproducibility
    freq_low_min: float | list[float] = 20.0
    freq_low_max: float | list[float] = 120.0
    freq_high_min: float | list[float] = 400.0
    freq_high_max: float | list[float] = 1200.0
    high_base_prob: float | list[float] = 0.01
    # see line 246 for usage

    # ----------------------------------
    # Macro parameters
    #----------------------------------

    # LFO modulations over time
    high_lfo_gain: float | list[float] = 0.6
    clarity_lfo_gain: float | list[float] = 1.0
    amp_lfo_gain: float | list[float] = 1.2
    grain_cycles: float | list[float] = 6.0
    # surge are random boosts in amplitude envelope
    surge_count: int = 3
    surge_gain: float = 2.5
    surge_width_s: float = 0.8
    # beta distribution that gives overall envelope shape
    beta_a: float | list[float] = 2.0
    beta_b: float | list[float] = 5.0
    macro_period_s: float | list[float] = 75.0
    # THIS is the wieght between LFO and Beta envelope.
    # THIS IS THE PARAMETER TO TWEAK FOR OVERALL FORM.
    beta_weight: float | list[float] = 0.65
    base_env: float | list[float] = 0.35
    event_intensity_floor: float | list[float] = 0.4
    event_intensity_peak: float | list[float] = 1.0
    # ----------------------------------
    # Bell cell parameters
    #----------------------------------
    cell_start_min_s: float = 10.0
    cell_rate_per_s: float | list[float] = 0.04
    cell_min_hz: float | list[float] = (220.0, 60.0, 40.0)
    cell_max_hz: float | list[float] = (440.0, 240.0, 1200.0)
    # the beating rate (bells are generated according to given beat frequency)
    cell_d_mean_hz: float | list[float] = (0.5, 5.0, 40.0)
    cell_level: float | list[float] = 0.35
    # intensity multiplier for cell spawn rate. Caution: high values can blow up CPU time.
    cell_intensity: float | list[float] = (0.4, 1.4)
    # seconds at end with no new cell spawns, good for a nice ending so the bells can finish ringing
    cell_end_freeze_s: float = 0.0


#helper functions

def _clamp(x, lo, hi):
    """float -> float: clamp x to [lo,hi]."""
    return max(lo, min(hi, x))


def _interp_param(val, pos: float) -> float:
    """(scalar|list, pos in [0,1]) -> float: linear interpolation over list parameters."""
    pos = _clamp(pos, 0.0, 1.0)
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, tuple):
        val = list(val)
    if isinstance(val, list):
        if len(val) == 0:
            return 0.0
        if len(val) == 1:
            return float(val[0])
        seg = 1.0 / (len(val) - 1)
        idx = min(int(pos / seg), len(val) - 2)
        local = (pos - idx * seg) / seg
        return float(val[idx] + local * (val[idx + 1] - val[idx]))
    return float(val)


def _parse_scalar_or_list(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return val
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    if any(ch in s for ch in [",", " "]):
        parts = [p for p in re.split(r"[,\s]+", s) if p]
        vals = [float(p) for p in parts]
        return vals if len(vals) > 1 else vals[0]
    try:
        return float(s)
    except ValueError:
        return val


def _log_uniform(rng, a, b):
    """rng, floats -> float: log-uniform draw between a and b."""
    return math.exp(rng.uniform(math.log(a), math.log(b)))

# grain synthesis functions

def _add_sine_grain(ir, start_s, amp_l, amp_r, freq, phase, cfg, cycles_override=None, piece_pos=0.0):
    """Write one sine grain into IR (ir shape (2,n)), with optional per-pos cycles override."""
    # Started with pure Monte Carlo grains; kept it bare to avoid extra overhead.
    sr = cfg.sample_rate
    period = 1.0 / max(freq, 1e-6)
    cycles_val = cycles_override if cycles_override is not None else _interp_param(cfg.grain_cycles, piece_pos)
    cycles = float(cycles_val)
    length = max(8, int(math.ceil(cycles * period * sr)))
    t = np.arange(length, dtype=np.float64) / sr
    env = np.hanning(length) if length > 2 else np.ones(length, dtype=np.float64)
    wave = np.sin(2.0 * math.pi * freq * t + phase) * env
    n0 = int(start_s * sr)
    n1 = n0 + length
    if n1 <= 0 or n0 >= ir.shape[1]:
        return
    s0 = max(0, n0)
    s1 = min(ir.shape[1], n1)
    w0 = s0 - n0
    w1 = w0 + (s1 - s0)
    if s0 < s1:
        ir[0, s0:s1] += wave[w0:w1] * amp_l
        ir[1, s0:s1] += wave[w0:w1] * amp_r


def _add_bell_cell(ir, start_s, rng, cfg, piece_pos):
    """Bell cell: gliss from unison into spaced chord, morph to new spacing, slow pan drift."""
    # Bell layer was bolted on later for musicality: Poisson cells, gliss, pan drift.
    sr = cfg.sample_rate
    fade_in = rng.uniform(3.0, 6.0)
    morph = rng.uniform(6.0, 10.0)
    hold = rng.uniform(3.0, 6.0)
    release = rng.uniform(3.0, 6.0)
    total = fade_in + morph + hold + release
    n = int(total * sr)
    if n <= 0:
        return
    t = np.arange(n, dtype=np.float64) / sr
    # finding chord
    notes = max(2, int(rng.poisson(3.0))) + 2
    d_mean = max(1e-4, _interp_param(cfg.cell_d_mean_hz, piece_pos))
    d = math.exp(math.log(d_mean) + rng.normal(0.0, 0.3))
    d_prime = d * rng.uniform(1.4, 2.8)
    base_min = _interp_param(cfg.cell_min_hz, piece_pos)
    base_max = _interp_param(cfg.cell_max_hz, piece_pos)
    if base_max < base_min:
        base_min, base_max = base_max, base_min
    base = _log_uniform(rng, base_min, base_max)
    # this means the frequencies can go negative if base is too low and notes too high.
    freqs_a = base + np.arange(notes) * d
    freqs_b = base + np.arange(notes) * d_prime
    lfo_freq = np.zeros(n, dtype=np.float64)
    # finding LFO frequency track
    t1 = fade_in
    t2 = fade_in + morph / 2.0
    t3 = fade_in + morph
    for i, ti in enumerate(t):
        if ti <= t1:
            lfo_freq[i] = d
        elif ti <= t2:
            lfo_freq[i] = d * (1.0 - (ti - t1) / (t2 - t1))
        elif ti <= t3:
            lfo_freq[i] = (ti - t2) / (t3 - t2) * d_prime
        else:
            lfo_freq[i] = d_prime
    lfo_phase = np.cumsum(2.0 * math.pi * lfo_freq / sr)
    def smoothstep(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)
    fade_env = smoothstep(t / fade_in)
    morph_pos = np.clip((t - fade_in) / max(morph, 1e-6), 0.0, 1.0)
    chord_a_wt = 1.0 - morph_pos
    chord_b_wt = morph_pos
    depth = 0.7 * (1.0 - np.clip((t - (fade_in + morph)) / max(hold, 1e-6), 0.0, 1.0))
    hold_env = 1.0 - smoothstep((t - (fade_in + morph)) / max(hold, 1e-6))
    release_env = 1.0 - smoothstep((t - (fade_in + morph + hold)) / max(release, 1e-6))
    amp_env = fade_env * hold_env * release_env
    lfo = 1.0 + depth * np.sin(lfo_phase)
    cell_center = rng.uniform(-0.9, 0.9)
    cell_spread = rng.uniform(0.15, 0.45)
    # adding some pan drift over duration
    pan_drift = rng.uniform(-0.15, 0.15)
    pans = np.clip(cell_center + rng.normal(0.0, cell_spread, size=notes), -1.0, 1.0)
    drift = np.linspace(0.0, pan_drift, num=n, dtype=np.float64)
    cell = np.zeros((2, n), dtype=np.float64)
    glide_dur = 2.0
    glide_env = smoothstep(t / glide_dur)
    base_matrix = np.full((notes, n), base, dtype=np.float64)
    chord_a_track = base_matrix + (freqs_a[:, None] - base_matrix) * glide_env
    chord_b_track = base_matrix + (freqs_b[:, None] - base_matrix)
    # final synthesis loop
    for idx in range(notes):
        freq_track = chord_a_wt * chord_a_track[idx] + chord_b_wt * chord_b_track[idx]
        phase = rng.uniform(0, 2 * math.pi)
        phases = np.cumsum(2.0 * math.pi * freq_track / sr) + phase
        wave = np.sin(phases) * lfo * amp_env
        pan_curve = np.clip(pans[idx] + drift, -1.0, 1.0)
        l_gain = 0.5 * (1.0 - pan_curve)
        r_gain = 0.5 * (1.0 + pan_curve)
        cell[0] += wave * l_gain
        cell[1] += wave * r_gain
    start_idx = int(start_s * sr)
    end_idx = start_idx + n
    if start_idx >= ir.shape[1]:
        return
    s0 = max(0, start_idx)
    s1 = min(ir.shape[1], end_idx)
    c0 = s0 - start_idx
    c1 = c0 + (s1 - s0)
    level = _interp_param(cfg.cell_level, piece_pos) * (0.6 + 0.6 * piece_pos)
    ir[:, s0:s1] += level * cell[:, c0:c1]


def generate_ir(cfg: IRConfig) -> np.ndarray:
    """Main render: returns np.ndarray shape (2, n_samples) stereo IR."""
    #boring monte carlo grains + bell cells
    sr = cfg.sample_rate
    n_samples = int(math.ceil(cfg.duration_s * sr))
    ir = np.zeros((2, n_samples), dtype=np.float64)
    rng = np.random.default_rng(cfg.seed)
    if cfg.add_direct:
        t0 = 0.01
        for offs, scale in [(0.0, 1.0), (0.006, 0.7), (0.013, 0.5)]:
            _add_sine_grain(ir, t0 + offs, cfg.direct_energy * scale, cfg.direct_energy * scale * 0.97, 45.0, rng.uniform(0, 2 * math.pi), cfg, piece_pos=0.0)
    surge_centers = list(rng.uniform(0.0, cfg.duration_s, size=cfg.surge_count)) if cfg.surge_count > 0 else []
    def lfo_val(t: float) -> float:
        x = max(0.0, min(1.0, t / max(cfg.duration_s, 1e-9)))
        a = max(_interp_param(cfg.beta_a, x), 0.1)
        b = max(_interp_param(cfg.beta_b, x), 0.1)
        val = (x ** (a - 1.0)) * ((1.0 - x) ** (b - 1.0))
        if a > 1.0 and b > 1.0:
            mode = (a - 1.0) / (a + b - 2.0)
            peak = (mode ** (a - 1.0)) * ((1.0 - mode) ** (b - 1.0))
            if peak > 0:
                val /= peak
        macro_period = _interp_param(cfg.macro_period_s, x)
        beta_wt = _interp_param(cfg.beta_weight, x)
        sine = 0.5 * (1.0 + math.sin(2.0 * math.pi * t / max(macro_period, 1e-3)))
        return float(beta_wt * val + (1.0 - beta_wt) * sine)
    def intensity_curve(t: float) -> float:
        x = _clamp(t / max(cfg.duration_s, 1e-9), 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)
    bins = 256
    dt = cfg.duration_s / bins
    times = []
    for b in range(bins):
        t0 = b * dt
        t_mid = t0 + 0.5 * dt
        pos_mid = t_mid / max(cfg.duration_s, 1e-9)
        inten = intensity_curve(t_mid)
        rate_base = _interp_param(cfg.rate_per_s, pos_mid)
        floor = _interp_param(cfg.event_intensity_floor, pos_mid)
        peak = _interp_param(cfg.event_intensity_peak, pos_mid)
        rate = rate_base * (floor + (peak - floor) * inten)
        k = rng.poisson(rate * dt)
        if k > 0:
            times.extend(list(t0 + rng.random(k) * dt))
    times = np.array(times, dtype=np.float64)
    times.sort()
    for t in times:
        # per-event
        pos = t / max(cfg.duration_s, 1e-9)
        amp = rng.gamma(shape=_interp_param(cfg.gamma_shape, pos), scale=_interp_param(cfg.gamma_scale, pos))
        macro = lfo_val(t)
        inten = intensity_curve(t)
        base_env = _interp_param(cfg.base_env, pos)
        env = base_env + (1.0 - base_env) * macro
        if surge_centers:
            sigma = max(cfg.surge_width_s, 1e-3)
            for c in surge_centers:
                amp *= 1.0 + cfg.surge_gain * math.exp(-0.5 * ((t - c) / sigma) ** 2)
        amp *= env * (0.5 + _interp_param(cfg.amp_lfo_gain, pos) * macro) * (_interp_param(cfg.event_intensity_floor, pos) + (_interp_param(cfg.event_intensity_peak, pos) - _interp_param(cfg.event_intensity_floor, pos)) * inten)
        width_now = _interp_param(cfg.width, pos) * (0.8 + 0.5 * inten)
        pan = rng.uniform(-width_now, width_now)
        ild_l = 1.0 - max(0.0, pan)
        ild_r = 1.0 + min(0.0, pan)
        itd_ms_now = _interp_param(cfg.itd_ms, pos)
        itd = rng.uniform(-itd_ms_now * 1e-3, itd_ms_now * 1e-3)
        t_l = t + itd * 0.5
        t_r = t - itd * 0.5
        if t_l < 0 or t_r < 0 or t_l >= cfg.duration_s or t_r >= cfg.duration_s:
            continue
        if rng.random() < (_interp_param(cfg.high_base_prob, pos) + _interp_param(cfg.high_lfo_gain, pos) * macro) * (0.3 + 0.7 * inten):
            fmin = _interp_param(cfg.freq_high_min, pos); fmax = _interp_param(cfg.freq_high_max, pos)
        else:
            fmin = _interp_param(cfg.freq_low_min, pos); fmax = _interp_param(cfg.freq_low_max, pos)
        if fmax < fmin:
            fmin, fmax = fmax, fmin
        freq = math.exp(rng.uniform(math.log(fmin), math.log(fmax)))
        clarity = 1.0 + _interp_param(cfg.clarity_lfo_gain, pos) * macro
        cycles = max(2.0, _interp_param(cfg.grain_cycles, pos) * clarity)
        phase = rng.uniform(0, 2 * math.pi)
        _add_sine_grain(ir, t_l, amp * ild_l, 0.0, freq, phase, cfg, cycles_override=cycles, piece_pos=pos)
        _add_sine_grain(ir, t_r, 0.0, amp * ild_r, freq, phase, cfg, cycles_override=cycles, piece_pos=pos)
    cell_times = []
    cell_bins = 128
    cell_dt = cfg.duration_s / cell_bins
    cutoff = cfg.duration_s - max(cfg.cell_end_freeze_s, 0.0)
    active_len = max(cutoff, 1e-6)
    for b in range(cell_bins):
        t0 = b * cell_dt
        t_mid = t0 + 0.5 * cell_dt
        if t_mid < cfg.cell_start_min_s or t_mid >= cutoff:
            continue
        pos_mid = _clamp(t_mid / active_len, 0.0, 1.0)
        inten = pos_mid * pos_mid * (3.0 - 2.0 * pos_mid)
        lam = _interp_param(cfg.cell_rate_per_s, pos_mid) * _interp_param(cfg.cell_intensity, pos_mid) * inten * cell_dt
        k = rng.poisson(lam)
        if k > 0:
            cell_times.extend(list(t0 + rng.random(k) * cell_dt))
    cell_times = np.array(cell_times, dtype=np.float64)
    cell_times.sort()
    for t_cell in cell_times:
        piece_pos = _clamp(t_cell / active_len, 0.0, 1.0)
        _add_bell_cell(ir, t_cell, rng, cfg, piece_pos)
    peak = np.max(np.abs(ir))
    if peak > 1e-9:
        ir *= 0.9 / peak
    return ir


def write_wav(out_dir: str, ir: np.ndarray, sample_rate: float):
    os.makedirs(out_dir, exist_ok=True)
    sf.write(f"{out_dir}/IR_stereo.wav", np.stack([ir[0], ir[1]], axis=1), int(sample_rate), subtype="PCM_24")


def main():
    p = argparse.ArgumentParser(description="Minimal Monte Carlo IR generator.")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--duration", type=float, default=4.0, help="IR length in seconds")
    p.add_argument("--samplerate", type=float, default=192000.0, help="Sample rate")
    p.add_argument("--seed", type=int, default=1234, help="RNG seed")
    p.add_argument("--no-direct", action="store_true", help="Disable deterministic early cluster")

    p.add_argument("--rate", type=str, default="1500.0", help="Arrival rate (events/sec) or list")
    p.add_argument("--decay", type=str, default="5.0", help="Decay time constant (s) or list")
    p.add_argument("--gamma-shape", type=str, default="1.5", help="Gamma distribution shape or list")
    p.add_argument("--gamma-scale", type=str, default="0.12", help="Gamma distribution scale or list")

    p.add_argument("--itd-ms", type=str, default="1.2", help="Max ITD per arrival (ms) or list")
    p.add_argument("--width", type=str, default="0.5", help="Stereo width (ILD factor 0..1) or list")

    p.add_argument("--freq-low-min", type=str, default="20.0", help="Low-band min frequency (Hz)")
    p.add_argument("--freq-low-max", type=str, default="120.0", help="Low-band max frequency (Hz)")
    p.add_argument("--freq-high-min", type=str, default="400.0", help="High-band min frequency (Hz)")
    p.add_argument("--freq-high-max", type=str, default="1200.0", help="High-band max frequency (Hz)")
    p.add_argument("--high-base-prob", type=str, default="0.01", help="Base probability of high-band events or list")
    p.add_argument("--high-lfo-gain", type=str, default="0.6", help="LFO gain for high-band probability or list")

    p.add_argument("--grain-cycles", type=str, default="6.0", help="Base cycles per sine grain or list")
    p.add_argument("--clarity-lfo-gain", type=str, default="1.0", help="LFO gain for grain length (clarity) or list")
    p.add_argument("--amp-lfo-gain", type=str, default="1.0", help="LFO gain for amplitude lift or list")

    p.add_argument("--surge-count", type=int, default=3, help="Number of random surge centers")
    p.add_argument("--surge-width", type=float, default=0.8, help="Surge width (s, std dev)")
    p.add_argument("--surge-gain", type=float, default=2.5, help="Surge amplitude multiplier")

    p.add_argument("--beta-a", type=str, default="2.0", help="Beta LFO alpha or list")
    p.add_argument("--beta-b", type=str, default="5.0", help="Beta LFO beta or list")
    p.add_argument("--macro-period", type=str, default="75.0", help="Period (s) of slow sine LFO or list")
    p.add_argument("--beta-weight", type=str, default="0.65", help="Blend between Beta LFO and slow sine (0..1) or list")
    p.add_argument("--base-env", type=str, default="0.35", help="Minimum envelope floor (0..1) or list")

    p.add_argument("--cell-start-min-s", type=float, default=10.0, help="Start time (s) of first cell")
    p.add_argument("--cell-rate-per-s", type=str, default="0.04", help="Base cell spawn rate (per second) or list")
    p.add_argument("--cell-min-hz", type=str, default="220,60,40", help="Cell base min freq list (early->late)")
    p.add_argument("--cell-max-hz", type=str, default="440,240,1200", help="Cell base max freq list (early->late)")
    p.add_argument("--cell-d-mean-hz", type=str, default="0.5,5.0,40.0", help="Cell spacing mean list (Hz)")
    p.add_argument("--cell-level", type=str, default="0.35", help="Mix level for bell cells or list")
    p.add_argument("--cell-intensity", type=str, default="0.4,1.4", help="Cell spawn intensity factor list")
    p.add_argument("--cell-end-freeze-s", type=float, default=0.0, help="Seconds at end with no new cell spawns")
    args = p.parse_args()

    cfg = IRConfig(
        duration_s=args.duration,
        sample_rate=args.samplerate,
        rate_per_s=_parse_scalar_or_list(args.rate),
        decay_s=_parse_scalar_or_list(args.decay),
        gamma_shape=_parse_scalar_or_list(args.gamma_shape),
        gamma_scale=_parse_scalar_or_list(args.gamma_scale),
        itd_ms=_parse_scalar_or_list(args.itd_ms),
        width=_parse_scalar_or_list(args.width),
        add_direct=not args.no_direct,
        seed=args.seed,
        freq_low_min=_parse_scalar_or_list(args.freq_low_min),
        freq_low_max=_parse_scalar_or_list(args.freq_low_max),
        freq_high_min=_parse_scalar_or_list(args.freq_high_min),
        freq_high_max=_parse_scalar_or_list(args.freq_high_max),
        high_base_prob=_parse_scalar_or_list(args.high_base_prob),
        high_lfo_gain=_parse_scalar_or_list(args.high_lfo_gain),
        clarity_lfo_gain=_parse_scalar_or_list(args.clarity_lfo_gain),
        amp_lfo_gain=_parse_scalar_or_list(args.amp_lfo_gain),
        grain_cycles=_parse_scalar_or_list(args.grain_cycles),
        surge_count=args.surge_count,
        surge_width_s=args.surge_width,
        surge_gain=args.surge_gain,
        beta_a=_parse_scalar_or_list(args.beta_a),
        beta_b=_parse_scalar_or_list(args.beta_b),
        macro_period_s=_parse_scalar_or_list(args.macro_period),
        beta_weight=_parse_scalar_or_list(args.beta_weight),
        base_env=_parse_scalar_or_list(args.base_env),
        cell_start_min_s=args.cell_start_min_s,
        cell_rate_per_s=_parse_scalar_or_list(args.cell_rate_per_s),
        cell_min_hz=_parse_scalar_or_list(args.cell_min_hz),
        cell_max_hz=_parse_scalar_or_list(args.cell_max_hz),
        cell_d_mean_hz=_parse_scalar_or_list(args.cell_d_mean_hz),
        cell_level=_parse_scalar_or_list(args.cell_level),
        cell_intensity=_parse_scalar_or_list(args.cell_intensity),
        cell_end_freeze_s=args.cell_end_freeze_s,
    )

    ir = generate_ir(cfg)
    write_wav(args.out, ir, cfg.sample_rate)
    print(f"Done. Check output file: {args.out}")


if __name__ == "__main__":
    main()
