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

Results: pending.
