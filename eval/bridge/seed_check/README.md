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

**Not yet interpreted.** Before reading this as "mimic-video's success
depends on the fixed noise sample", the wrapper must reproduce seed 0
exactly on all 96 episodes (the Experiment 9 smoke check covered only 2
episodes). Running (jobs in `jobs.txt`, all paired with seed 0):

- `v0d0`: video seed 0, decoder seed 0 through the same wrapper (must give
  46/96, episode by episode);
- `v2d0` / `v0d2`: seed 2 only in the video model / only in the decoder,
  to locate which fixed noise sample matters.

Note on the mechanism: the seed is fixed per call, so with seed s the same
starting noise is used at every decision of every episode; a seed is one
fixed noise sample for the whole run, not a draw per decision.
