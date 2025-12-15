# Black Cathedral — memo

One-file IR generator. Stereo only. Monte Carlo arrivals + sine grains + bell cells. Lists interpolate over piece position.

## Run
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python render_mvp.py --out ir/mvp \
  --duration 300 --samplerate 48000 \
  --rate 300,900,300 --decay 300,60,300 \
  --gamma-shape 4,1.2,4 --gamma-scale 0.309,1.03,0.309 \
  --itd-ms 0.1,1.2,0.1 --width 0.15,0.65,0.15 \
  --freq-low-min 20 --freq-low-max 140 --freq-high-min 250 --freq-high-max 660 \
  --grain-cycles 7,2,7 \
  --surge-count 17 --surge-width 1.5 --surge-gain 1.1 \
  --beta-a 3.236 --beta-b 2.0 --macro-period 30 --beta-weight 0.25,0.95,0.25 --base-env 0.2,0.6,0.2 \
  --cell-start-min-s 7 --cell-rate-per-s 0.05,1,0.05 --cell-end-freeze-s 30 \
  --cell-min-hz 440,40,20 --cell-max-hz 880,260,1200 \
  --cell-d-mean-hz 0.5,6,30,0.3 --cell-level 0.2,0.7,0.2 --cell-intensity 1 \
  --seed 382
```
Output: `IR_stereo.wav` (PCM_24) under `--out`.
IR = impulse response. Everything lives in `render_mvp.py` plus deps.

### Flag reminders (interpolated lists go start→mid→end)
- `--duration`: length of output in seconds; sets IR time axis.
- `--samplerate`: output sample rate; 48k/96k/192k typical.
- `--rate`: Poisson event density; list ramps density across piece.
- `--decay`: global decay time constant; list for evolving tail length.
- `--gamma-shape/--gamma-scale`: amplitude distribution; shape = rough→smooth, scale = loudness/variance.
- `--itd-ms`: max interaural time offset; higher = wider timing image.
- `--width`: ILD width; higher = stronger level-based stereo.
- `--freq-low-min/max`, `--freq-high-min/max`: low/high bands for grain frequencies; lists can shift spectrum over time.
- `--grain-cycles`: cycles per grain; low = percussive, high = smooth.
- `--surge-count/width/gain`: number, duration (stddev), and strength of Gaussian swells.
- `--high-base-prob/--high-lfo-gain`: baseline and LFO-driven bright-event odds.
- `--clarity-lfo-gain/--amp-lfo-gain`: LFO depth for grain length and amplitude lift.
- `--beta-a/--beta-b`: Beta envelope shape; mean = a/(a+b); front/back loading.
- `--macro-period/--beta-weight`: slow sine period and blend with Beta envelope.
- `--base-env`: amplitude floor; keeps energy from vanishing.
- `--cell-start-min-s`: earliest bell spawn time.
- `--cell-rate-per-s`: base cell spawn rate (interpolated); multiplied by `cell-intensity` and global intensity.
- `--cell-end-freeze-s`: stop spawning bells in final N seconds.
- `--cell-min-hz/--cell-max-hz`: bell base frequency range (interpolated).
- `--cell-d-mean-hz`: bell spacing mean; controls beating/gliss target over time.
- `--cell-level`: bell mix level; list to push/pull bells through the arc.
- `--cell-intensity`: extra factor on bell spawn tied to intensity curve.
- `--seed`: RNG seed.

## Flags (self-notes)
- Scalars or comma lists interpolate over time: rate, decay, gamma-shape/scale, itd-ms, width, grain-cycles, high-prob/gain, clarity/amp gains, beta-a/b, macro-period, beta-weight, base-env, cell-*, etc.
- Surges: count/width/gain = Gaussian lifts.
- Bells: Poisson cells; base freq/spacing/level/time all interpolate; gliss from unison into chord; stop spawning in last `cell-end-freeze-s`.
