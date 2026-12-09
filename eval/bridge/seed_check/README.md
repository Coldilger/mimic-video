# mimic-video on other seeds (pilot, 2026-12-08)

All mimic-video closed-loop results so far use seed 0: the pipeline's
`seed: int = 0` default (`model/cosmos_predict2/pipelines/video2world2action.py`
L35) fixes the starting noise of the video model and the decoder, so repeat
launches are identical (`experiment1_ablation/README.md`, "Method note").

Question: does the deployed policy (`k = 1`, 5 actions per decision) work
as well with other seeds, before any experiment is extended to seeds 0-2?

Setup: `experiment9_depth/closed_loop_v2.slurm` with `CONDITION=seedavg`,
`VIDEO_SEEDS=s`, `DECODER_SEED=s` (one seed, so no averaging: this is the
production pipeline called with `seed=s`), `STOP=1`, the same 4 tasks x 24
episodes as Experiment 1, save tags `seedcheck_baseline_stop1_seed{1,2}`.
Reference: Experiment 1's seed-0 baseline, 46/96. Job ids: `jobs.txt`.

## Results (2026-12-09, jobs 814173-814180, all `EVAL_EXIT=0`)

Paired with Experiment 1's seed-0 baseline (`exp1_baseline_stop1_seed0`) on
the same 96 episodes (`paired_stats.paired_report`):

| seed | success | Wilson 95% | diff vs seed 0 [95% CI] | McNemar p | lost / gained | Carrot / Eggplant / Spoon / Stack | grasped | moved correct object |
|---|---|---|---|---|---|---|---|---|
| 0 (all experiments) | 46/96 | [38.2, 57.8] | — | — | — | 9 / 21 / 12 / 4 | 61 | 64 |
| 1 | 25/96 | [18.3, 35.6] | −21.9 pp [−32.3, −11.5] | 0.0002 | 26 / 5 | 6 / 11 / 7 / 1 | 51 | 50 |
| 2 | 1/96 | [0.2, 5.7] | −46.9 pp [−56.3, −37.5] | <0.0001 | 46 / 1 | 0 / 0 / 1 / 0 | 26 | 43 |

## Wrapper check and video/decoder split (2026-12-09, jobs 815326-815337, all `EVAL_EXIT=0`)

Same 96 episodes, paired with the seed-0 baseline. `v{V}d{D}` = video-model
seed V, decoder seed D.

| condition | success | Wilson 95% | diff vs seed 0 [95% CI] | McNemar p | lost / gained | Carrot / Eggplant / Spoon / Stack | grasped | moved correct object |
|---|---|---|---|---|---|---|---|---|
| `v0d0` | 46/96 | [38.2, 57.8] | 0.0 pp [0.0, 0.0] | 1.0 | 0 / 0 | 9 / 21 / 12 / 4 | 61 | 64 |
| `v2d0` | 44/96 | [36.2, 55.8] | −2.1 pp [−10.4, +5.2] | 0.80 | 9 / 7 | 9 / 22 / 10 / 3 | 67 | 65 |
| `v0d2` | 1/96 | [0.2, 5.7] | −46.9 pp [−55.2, −38.5] | <0.0001 | 45 / 0 | 0 / 0 / 1 / 0 | 21 | 44 |

**What this shows.**
- The wrapper reproduces the production seed-0 run exactly: all 96 episode
  outcomes identical. The seed-1/seed-2 drops above are not a wrapper artefact.
- Changing only the video model's seed to 2 changes 16 of 96 outcomes in
  both directions with no net effect (interval rules out drops larger than
  about 10 pp).
- Changing only the decoder's seed to 2 reproduces the full seed-2 collapse
  (1/96). The collapse comes from the decoder's fixed starting noise, not
  from the video model's.

**What it does not show.** Why decoder noise sample 2 fails (e.g. a
gripper or arm dimension pushed out of range) is not yet examined, and
seed 1 was not split. Every mimic-video closed-loop result in this thesis
uses decoder noise sample 0; how typical that sample is among decoder
seeds is not known from three seeds.

Note on the mechanism: the seed is fixed per call, so with seed s the same
starting noise is used at every decision of every episode; a seed is one
fixed noise sample for the whole run, not a draw per decision.
