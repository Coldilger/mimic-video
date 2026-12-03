# Advisor's point 10 on SimplerEnv-Bridge: results per task (2026-12-03)

The four Bridge tasks (Carrot, Spoon, Stack, Eggplant) are one task type,
short single-stage pick-and-place (thesis Section 4.5), so results are split
by task, not by type. The question is whether an effect is carried by one
task rather than spread over all four.

- `by_task.py` reads every closed-loop run under `SimplerEnv/results`
  (outcome from the evaluator's video names) and writes per-task counts
  (`mimic_bytask.json`) and per-episode outcomes (`mimic_bytask_episodes.json`).
- `per_task_stats.py mimic` pairs each key condition with its reference on
  (task, seed, episode): per-task paired difference (bootstrap stratified by
  seed), exact McNemar, and a heterogeneity test across tasks (exact
  permutation test on the discordant pairs: is the share of
  condition-gained among discordant pairs the same in every task?).
  Output: [`mimic_per_task_stats.md`](mimic_per_task_stats.md), `mimic_per_task_stats.json`.
- Run as `by_task.slurm` (short_cpu).

The heterogeneity test checks the *direction* of changes only; when a
condition fails in every episode of every task (all discordant pairs lost)
it returns p = 1 even though the size of the drop follows each task's
baseline.

## Result

No condition's effect differs significantly between tasks (smallest
heterogeneity p = 0.056, uncorrected, over 17 conditions). Every condition
that collapses the policy (zero, mean, shuffle, coherent other clip, stale
forecast, other scene, static future, observed A / future B, replanning at
every step, video model without Bridge finetune) gives 0–1 of 24 on every
task. Among the partial conditions, Eggplant (baseline 21/24) loses most in
absolute terms (own forecast ±1 decision: 5/24; depth k = 16: 1/24), and
the forecast of another Eggplant episode keeps 18/24 while the same swap
gives 0/24 on the other three tasks (heterogeneity p = 0.056). The real
future (+0) and observed B / future A stay near the control on every task.
