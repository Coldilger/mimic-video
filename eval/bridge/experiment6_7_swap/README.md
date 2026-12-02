# Experiments 6–7 — Graded and horizon-shifted foresight replacement (mimic-video)

**Questions (advisor's points 1 and 6).** (6) Replace the forecast with one from
another episode, another task or another scene: how wrong must the forecast be
before the action and the success change? (7) Feed a forecast made for an
earlier or later moment: does the timing of the predicted future matter?
Method: interchange interventions (Geiger et al., 2021), as in F1-VLA's and
LDA-1B's `experiment6_7_swap` (this directory follows their design).

## What is replaced, and what is not

The decoder reads one context of 19,200 tokens: tokens 0–2399 are the 2
observed latent frames (the 5 input frames), tokens 2400–19199 the future
positions (Experiment 1, `ablation_sanity/future_removal_test.py`). Experiment
1's replacements changed the whole context and so removed perception too. Here
**only the 16,800 future tokens** are replaced by a donor's; the observed
tokens, the robot state, the instruction and the decoder seed stay the
decision's own (`vam_swap_inference.py`).

**Limit of this design at the deployed depth (stop=1).** At stop=1 the future
positions are dominated by the start noise: another video seed changes them by
about 106% (relative L2; smoke, 2 Carrot episodes, 24 decisions). Every donor
here therefore uses the *same* start noise (video seed 0), so a donor differs
from the own tokens through its content, not through another noise draw. That
content is not only a forecast: each donor's tokens are computed from the
*donor's* observation and instruction, so they also carry the donor's
perception, and a replacement that hurts cannot be read as "the decoder needs
the correct forecast" without that caveat. This is the same confound
Experiment 1 documents. (An earlier version of this paragraph said the content
depends little on the video seed; the measurement contradicts it.)

## Conditions

| `SWAP` | donor of the future tokens | point |
|---|---|---|
| `control` | the decision's own future tokens, fed back through the same hook (must reproduce the own action) | check |
| `own:-2`, `own:-1` | this rollout's own future tokens of decision k−2 / k−1 | 6 (earlier) |
| `own:+1`, `own:+2` | own future tokens the deployed policy would have at decision k+1 / k+2 (lookahead) | 6 (later) |
| `bank:same_task` | another episode of the same task ((e+1) mod 24), same decision index | 1 |
| `bank:other_task` | another task on the same table (Carrot → Spoon → Stack → Carrot; not defined for Eggplant), same episode id and decision index | 1 |
| `bank:other_scene` | the other scene (table tasks ← Eggplant, Eggplant ← Carrot), same episode id and decision index | 1 |
| `real:static` | training-style context (`video2world2action_gtvid.py` construction, observed clip + future video noised to the stop=1 sigma) whose future is the current frame repeated 56 times | 6 (no future) |
| `real:0` | the same construction with the true next 56 frames (lookahead under the normal policy; the copy keeps simulating past the episode limit, so the 56 frames always exist) | 6 (oracle) |

Bank donors use the stored 5-frame input clip of the donor episode (deployed policy, `control` run with
`BANK_STORE=1`; video seed 0) and recompute its context with the donor's own
instruction, time matched by decision index. Donors that cannot exist (first decisions, end of the episode, shorter donor) fall back to the
nearest available one and are flagged (`fallback`).

**Scope decisions.** (i) Horizon-shifted *real* frames beyond the static and
the true-future (+0) conditions (e.g. the future clip shifted by ±8 or +16
frames) are not run: every such condition needs a lookahead of 56+ frames per
decision, and at stop=1 the content of the real future is heavily noised
(sigma 68 of 80). (ii) A whole-context swap is not repeated (it is Experiment
1's shuffle). (iii) the noise of the training-style contexts is the same draw as the own context's (seed 0, `arch_invariant_rand`), so a difference to `control` is the future's content plus the difference between the own sampled future (x0 prediction) and a real video noised to the stop sigma; `real:0` and `real:static` pass through the training-style
construction, so a difference between them and `control` also contains the
difference between "own sampled future" and "real video, noised"; `real:static` vs `real:0`
isolates the future content, `control` is not their like-for-like reference.

## Lookahead and exactness

`EnvTap` (F1-VLA's) builds a second environment of the same episode, replays
every executed action and compares the simulator state with the main one
(`lookahead_diff`, stored per decision). The policy's Python state (image /
proprio history, action plan, target position) is rewound to before the
current step and restored after the lookahead, so the main rollout is not
touched. Checks: `control` with `DIAG=1` captures the future tokens the
lookahead predicts for the next decision and compares them with the next
decision's own tokens (`diag_prev_lookahead_rel` = 0 expected).

Executed chunk: first 5 of 15 planned steps (deployed), decoded from the swapped
context with decoder seed 0. Reference floor: own context from video seed 1.

## Files

`vam_swap_inference.py` policy, `main_inference_swap.py` entry point,
`swap_closed_loop.slurm` job script (env vars `SWAP`, `TASK`, `SEED`, `BANK_STORE`, `DIAG`, `TAG`),
`analyze_exp67.py` analysis (paired with `control`; `--smoke` for the 2-episode runs).
Records (scratch): `outputs/exp67/records/<cond>_seed<S><TAG>/<TASK>/episode_NNN.npz`;
bank: `outputs/exp67/bank<TAG>/<TASK>/`; `outputs` is a scratch symlink
(`setup_scratch_links.sh`).

## Result (2026-12-02, 4 tasks x 24 episodes, seed 0)

Check: `control` gives exactly Experiment 1's baseline, 46/96, with the same
outcome in every episode. Full output: `analyze_exp67.out`
(`analyze_exp67.py`; paired with `control`, exact McNemar, Holm over the nine
conditions).

| future tokens from | point | success (control 46/96) | diff [95% CI] | Holm p |
|---|---|---|---|---|
| own, 2 decisions earlier | 7 | 1/96 | -46.9 pp [-55.2, -38.5] | 4e-13 |
| own, 1 decision earlier | 7 | 13/96 | -34.4 pp [-43.8, -25.0] | 5e-08 |
| own, 1 decision later | 7 | 13/96 | -34.4 pp [-44.8, -24.0] | 4e-07 |
| own, 2 decisions later | 7 | 0/96 | -47.9 pp [-56.2, -39.6] | 3e-13 |
| same task, another episode | 6 | 18/96 | -29.2 pp [-38.5, -19.8] | 7e-07 |
| same table, another task (no Eggplant; control 25/72) | 6 | 8/72 | -23.6 pp [-33.3, -13.9] | 4e-04 |
| other scene | 6 | 0/96 | -47.9 pp [-56.2, -39.6] | 3e-13 |
| current frame repeated (no motion) | 7 | 1/96 | -46.9 pp [-55.2, -38.5] | 4e-13 |
| true next 56 frames | 7 | 44/96 | -2.1 pp [-10.4, +6.2] | 0.82 |

Single decision (same state, same decoder seed; mean L2 per step of the
normalised action): the true future moves the action by 0.158 against 0.126
for another video seed (+0.032 [+0.016, +0.049]); every other donor by
0.47–1.29. A first decision without an earlier donor falls back to the nearest
one (own -2: 13.3% of decisions, own -1: 6.7%, other scene: 20%); this can
only make those losses smaller. The lookahead matched the main environment
exactly (state difference 0).

**Reading.** mimic-video succeeds only with future tokens that fit the
episode's actual next moments: its own and the true future work equally well,
and everything else fails, including its own tokens from one decision (5
steps) earlier or later. The cleanest pair is `real:static` vs `real:0`: same
construction, same observed tokens, future = no motion (1/96) or the true
motion (44/96), so the motion in the future tokens decides the action.

**Limits.** The donors' tokens also carry what the donor saw (perception);
`real:static` is unusual input (a video without motion); seed 0 only.
