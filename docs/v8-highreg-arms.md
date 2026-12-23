# v8: high-register retrain for Brandy (`AV-41e4`), 2026-12-23

**Not promoted.** No checkpoint of either arm beats the served `G_389` at
700-1100 Hz on both level dropout and inharmonic excess. Serving is unchanged.

## Corpus (`experiments/build_corpus_v8.py`)

- 340 real 10 s chunks: `brandy.mp4` clips, singing videos 1-5 and 7, one more
  singing video and six iPhone takes of the evening of 4 September (stamped
  5 September UTC) that were not in the profile.
- 164 WORLD +12/+16 st copies, and the 7 chunks with real singing at or above
  550 Hz written three times.
- Arm `world`: that base (518 files). Arm `comb`: base plus 116 octave-up comb
  copies (634 files).

New recordings are not picked up automatically: extract the audio and pass each
file with `--extra`.

## Training

Fine-tuned from `G_389` with its recipe: LR 2e-5, uv-contract masking, crepe uv
0.3, mel loss weighted 1x to 4x from 400 to 800 Hz. **One deviation: batch 16,
not 48** (48 and 32 overrun 16 GB under WSL). `world` ran to epoch 450, `comb`
to 439. Needs `patches/svcfork_numpy2_plot.patch` and the crop-loop fix in
`patches/svcfork_keyshift_cond.patch`.

## Hero, 4 renders per model

Raw renders with `G_389`'s config and serving flags, scored by
`experiments/score_multi.py`. Dropout and inharmonic excess are at 700-1100 Hz;
lower is better. Steps are optimizer steps past `G_389`.

| Model | Steps | Dropout % [min, max] | Inharmonic % [min, max] | Centroid Hz |
|---|---:|---|---|---:|
| source | | | | 868 |
| `G_389` (served) | 0 | 34.8 [33.2, 35.8] | 71.6 [68.1, 75.9] | 749 |
| world | 363 | 81.1 [79.2, 83.5] | 70.8 [67.7, 73.1] | 465 |
| world | 792 | 79.8 [78.6, 81.5] | 73.3 [69.8, 77.5] | 467 |
| world | 1188 | 70.6 [67.2, 72.5] | 73.9 [70.5, 79.8] | 492 |
| world | 1584 | 73.1 [71.5, 74.5] | 69.7 [65.3, 75.0] | 467 |
| world | 2013 | 61.2 [58.5, 65.0] | 69.4 [65.0, 76.0] | 508 |
| comb | 440 | 58.9 [52.3, 61.7] | 69.9 [64.5, 77.0] | 501 |
| comb | 840 | 57.6 [56.6, 58.9] | 64.0 [57.7, 74.7] | 495 |
| comb | 1240 | 64.7 [60.9, 68.2] | 63.3 [55.9, 72.0] | 486 |
| comb | 1640 | 40.1 [33.6, 49.1] | 56.6 [48.8, 65.0] | 545 |
| comb | 2000 | 57.5 [54.2, 62.5] | 63.8 [57.4, 75.9] | 506 |

- `comb` has the lower mean dropout at all five step budgets, but the ranges
  overlap at two of them (about 1200 and 2000 steps). One source song: a lead
  to test, not a result.
- `comb` 1640 is closest: less inharmonic than `G_389` (ranges disjoint), dropout
  overlapping but not lower.
- Every candidate is cleaner than `G_389` lower down: inharmonic excess 33-55%
  against 138% at 250-400 Hz, and 15-55% against 84% at 400-550 Hz.
- Every candidate is much darker: 3-8 kHz at -22.7 to -24.9 dB against
  `G_389`'s -17.2 (source -20.0). Cause not isolated; the newly included phone
  takes are dark, and corpus and batch size changed together.
- Identity to `G_389` stays at 0.99 or above.

The two other songs were not rendered, since nothing passed on Hero. Run that
check before promoting `comb` 1640 on a by-ear preference. History entries
tagged `av41e4` hold the source, `G_389` and `comb` 1640 on the same 20 s of Hero.
