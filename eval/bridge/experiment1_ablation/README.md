# Experiment 1 — Ablation of the world-model signal (mimic-video)

**Status: complete.** Both variants run closed-loop (all 4 tasks × 24
episodes each) — the decisive result. Recomputed 2026-08-21 at the
model's actual correct operating point (`--vam-stop-video-denoising-step=1`,
not `=23`) — see "Recompute at the correct operating point" below for the
canonical numbers; baseline averages 47.9% (not 11.5%), shuffled still
collapses to exactly 0.0% on every task at both settings. (An offline probe
also ran first; retired to `OFFLINE_PROBE_BACKLOG.md` — no held-out split,
not a citable result, see below.)

**Re-checked 2026-10-28 (advisor review):** zero-ablation does push the
decoder off its activation distribution, so its 0% alone is not clean
evidence — but on-distribution controls (task-mean context, coherent and
per-step shuffle) collapse to 0% just as completely in a paired rerun. The
content-dependence conclusion holds; see "Ablation sanity check" below.

## What this tests

One hypothesis, two opposite interventions, applied per-model depending on
whether the model's world-model computation normally runs at inference:

- Where it **normally runs** (F1, mimic-video): turn it **off**, and see if
  action prediction gets worse.
- Where it **normally doesn't run** (LDA-1B): turn it **on**, and see if
  action prediction gets better.

This is the complement to Experiment 2 (oracle injection): E2 asks "does a
*perfect* future help", E1 asks "does the *actual, currently-computed*
future matter at all, in either direction."

## mimic-video's mechanism: suppress the cross-attention embedding

mimic's action decoder (`world2action_pipeline`) never looks at a
finished/rendered image — it reads `crossattn_emb`, hidden activations from
one specific layer of the video-diffusion backbone (Cosmos-Predict2), passed
in as a plain tensor argument
(`model/cosmos_predict2/pipelines/video2world2action.py:60-67`). Unlike F1's
KV-cache-based connection (see `../experiment1_ablation` in the F1-VLA repo),
there is no existing "leave this slot empty" code path to exploit here,
since `crossattn_emb` is a required positional argument, not an optional
cache entry that the model already knows how to skip.

**Variant 1 (implemented): force `crossattn_emb` to zeros.**
`zero_world_model_pipeline.py`'s `ZeroWorldModelPipeline` is a new,
standalone class with the same `__call__` signature as the real
`Video2World2ActionPipeline` — a drop-in replacement for `VAMInference.model`
(`vam_ablated_inference.py`'s `VAMAblatedInference`). Nothing under
`model/cosmos_predict2/pipelines/` is touched. To genuinely skip the
(expensive) video-diffusion computation rather than just discarding its
output: `crossattn_emb`'s shape and the paired context-timestep value are
data-independent (fixed by the backbone's architecture, not by the input
video's content), so both are computed for real exactly once (first call),
cached, and reused as zeros/constants on every later call — only the very
first sample in an eval run pays the cost of running the real video
backbone.

**What this means for what the action decoder actually sees under
ablation.** Only three things feed `world2action_pipeline`:
`crossattn_emb` (forced to zero here), `context_timesteps` (real once,
then a cached constant, data-independent by construction — carries no
per-sample information at all, not even indirectly), and `state_B_HO_O`
(real robot proprioception — position/rotation/gripper history). State is
informative, but it's held identical across every Exp1 condition
(baseline/ablated/shuffled/oracle), so it can't explain a difference
*between* them. Net effect: under ablation, the decoder is left with zero
genuinely-varying visual/world-model signal at all — not "a degraded
version," a complete absence — decisions come entirely from proprioceptive
history. This sharpens the closed-loop result below: ablated isn't losing
some of the foresight channel's information, it's losing all of it.

**Variant 2 (implemented): shuffle the world model's input image across
episodes.** Unlike F1's KV-cache mechanism, mimic's video-diffusion backbone
has exactly one input that determines `crossattn_emb`: the image history fed
to `video2world_pipeline` (`VAMInference.step`'s `image` argument ->
`_add_image_to_history` -> `input_vid`; proprioceptive state is built
separately from `ee_pose_proprio`/`gripper_proprio` and never touches
`image`). So unlike variant 1, this needs no new pipeline class at all --
`shuffle_offline_probe.py` calls the real, unmodified `VAMInference` with a
different episode's real frame standing in for the current one, while state
and task description stay matched to the real, current sample. Same
shift-by-`samples_per_episode` pairing scheme as F1's
`kv_shuffle_offline_probe.py`, on the same (episode, t) samples as variant 1.

## Offline probe (both variants) — retired to backlog

Both variants were first checked with an offline probe (predicted action
vs. logged action on real `bridge_orig_lerobot` moments) before the real
closed-loop runs below. Not reported here: no held-out split, so any result
is confounded with memorization — same reasoning that makes closed-loop
success rate this experiment's actual metric. Kept for the record, not
cited, in `OFFLINE_PROBE_BACKLOG.md`. Unlike F1-VLA (where the retired
offline probe at least showed *some* pattern), mimic's version found no
signal in any direction — which, as the closed-loop results below show, was
itself uninformative about what closed-loop success rate would do.

## Results — closed-loop (variant 1, zero out)

Real SimplerEnv rollouts, on the same 4 tasks × 24 episodes as F1-VLA/LDA-1B
(`eval_ablated.slurm`), each condition launched 3× per task, 2026-08-16/17.
See "Method note: the three runs per task are not three seeds" below before
reading the per-run counts.

| task | baseline | ablated (zero crossattn) |
|---|---|---|
| Put Carrot on Plate | 41.7% | **0.0%** |
| Put Spoon on Towel | 45.8% | **0.0%** |
| Stack Green Cube | 16.7% | **0.0%** |
| Put Eggplant in Basket | 95.8% | **0.0%** |
| **average** | **50.0%** | **0.0%** |

**0 of 24 episodes succeeded on any of the 4 tasks.** Every job completed
cleanly (`EVAL_EXIT=0`, 24 episodes each, no crashes) — this is a real
result, not a harness failure.

**This is a much larger effect than F1-VLA's ablation**, which hurt every
task but stayed well above zero (48.6% → 34.7% average, still succeeding on
a real fraction of episodes — see F1-VLA's `experiment1_ablation/README.md`).
mimic-video's world-model signal, once removed, doesn't just degrade
performance — closed-loop success collapses entirely on all four tasks,
including Eggplant, which baseline solved 95.8% of the time. The
world-model computation is clearly causally load-bearing for mimic-video's
closed-loop behavior, more so than for F1-VLA.

## Results — closed-loop (variant 2, shuffle)

Same protocol, `eval_shuffled.slurm` (first attempt at `--time=01:00:00`
timed out on every job, since shuffled runs the real, expensive
video-diffusion backbone every replan — same ~10s/decision as baseline per
Experiment 3, unlike ablated's ~130ms; resubmitted at `--time=04:00:00`),
2026-08-17. Implementation: `main_inference_shuffled.py` ->
`VAMShuffledInference`, which overrides `_add_image_to_history` (the only
entry point `VAMInference.step()` uses to push an observed frame) to
discard the real frame and push one drawn from a 64-frame pool instead.

**Precisely what "wrong episode" means here (verified against the code,
2026-08-21, same check run against F1-VLA's copy of this mechanism — see
that repo's own README): the pool (`_load_frame_pool`) is built once via
`rng.choice(meta.total_episodes, size=64, replace=False)`
(`np.random.default_rng(seed=123)`) over every episode in the entire
`bridge_orig_lerobot` dataset, no task filtering — while evaluating Carrot,
the substituted frame can come from Spoon, Stack, or Eggplant (a different
scene, and for Eggplant a different camera rig) just as easily as from a
different Carrot episode. A fresh index is drawn from this pool on every
control step (`self._shuffle_rng.integers(...)`, seed 123), not fixed once
per episode.**

| task | baseline | ablated (zero) | shuffled (wrong episode/task real) |
|---|---|---|---|
| Put Carrot on Plate | 41.7% | 0.0% | **0.0%** |
| Put Spoon on Towel | 45.8% | 0.0% | **0.0%** |
| Stack Green Cube | 16.7% | 0.0% | **0.0%** |
| Put Eggplant in Basket | 95.8% | 0.0% | **0.0%** |
| **average** | **50.0%** | **0.0%** | **0.0%** |

**Shuffled collapses just as completely as ablated — 0 of 24 episodes
succeeded on any task.** All 24 episodes per job completed cleanly on every job (no
timeouts, no crashes) — a real result.

**This is the sharpest contrast with F1-VLA in the whole experiment.** For
F1, shuffled (real image, wrong episode, and — per the pool mechanism above
— often a wrong task/camera rig too) recovers success almost exactly to
baseline on every task, closed-loop — the model apparently only needs
*some* real visual grounding in that slot, not the right one.
For mimic-video, shuffled is statistically indistinguishable from ablated:
a real image from a different episode (or a different task entirely) helps exactly as much as zeros do,
i.e. not at all. The picture for mimic-video is unusually clean and
severe: the action decoder isn't reacting to "is there a real-shaped signal
present" the way F1's does — it needs the *correct, current-episode*
`crossattn_emb` specifically, and any substitute, real or not, is as good as
no signal at all. Where F1-VLA's world-model dependency is about the *act*
of conditioning on real visual information, mimic-video's is about the
*content* being right — a genuinely different failure mode between the two
architectures, not just a difference in effect size.

## Method note: the three runs per task are not three seeds

Each condition above was launched three times per task, and earlier versions
of this document described that as "3 seeds". It isn't, and the distinction
matters for how much statistical weight these numbers carry.

`SimplerEnv`'s evaluator has no seed argument at all — for *any* model. The
recorded `Namespace(...)` of two supposedly-different-seed runs differs only
in `additional_env_save_tags` (the output directory name); nothing about the
environment or the policy is reseeded. Object layouts come from
`--obj-variation-mode episode`, which is a deterministic function of the
episode index, not of a seed.

For mimic-video specifically, the pipeline is then fully deterministic:
`model/cosmos_predict2/pipelines/video2world2action.py` takes `seed: int = 0`
as a hardcoded default and passes it to `generate_noise`
(`pipelines/base.py:147`, `torch.Generator(device).manual_seed(seed)`), so the
video-diffusion backbone always denoises from the same starting noise. Three
launches of the same task therefore produce byte-identical rollouts.

Verified empirically by the baseline sanity re-run (2026-08-17,
`eval_baseline.slurm`): PutCarrotOnPlate scored `0.20833333333333334` on both
"seeds" — matching to 17 decimal places, with an identical per-episode
success pattern. StackGreenCube likewise scored `0.041666666666666664` twice.

**Consequence:** the effective sample size is 24 episodes per task, not 72.
The three launches are exact repeats and add no variance information.

This does not change any conclusion here — 0 successes out of 24 distinct
episodes is still a complete collapse, on every task, against a baseline
that succeeds on a real fraction of those same episodes (see below). What it
changes is the precision of the claim: the effect is measured across 24
episodes per task, not replicated across three independent runs.

**This is a mimic-video-specific property, not a general SimplerEnv one.**
F1-VLA's repeat launches *do* differ from each other (Carrot 41.7% / 25.0% /
37.5%, Eggplant 62.5% / 58.3% / 87.5%; see `slurm/logs/seeded-*` in the
F1-VLA repo), because F1's policy does not pin its sampling RNG. So F1's
three runs are genuine samples of run-to-run variance even though they, too,
were never passed an explicit seed. mimic-video could be given the same
property by plumbing a varying seed into the pipeline call; that has not been
done, so mimic's numbers here are single deterministic measurements.
Deferred (2026-11-29): rerun the baseline and the key conditions with
seeds 0-2, like F1-VLA's 288 episodes, if the advisor asks for it.

## Baseline sanity re-run (2026-08-17)

The 0.0% results above were produced after this session's `model/.venv`
rebuild, so the unmodified model was re-run through the identical protocol
(`eval_baseline.slurm`, real `VAMInference`, no Experiment 1 subclass) to
confirm they aren't an artifact of the rebuilt environment:

| task | baseline, this re-run (`stop=23`) | baseline, July sweep (table above) | ablated | shuffled |
|---|---|---|---|---|
| Put Carrot on Plate | 20.8% | 41.7% | 0.0% | 0.0% |
| Put Spoon on Towel | 12.5% | 45.8% | 0.0% | 0.0% |
| Stack Green Cube | 4.2% | 16.7% | 0.0% | 0.0% |
| Put Eggplant in Basket | 8.3% | 95.8% | 0.0% | 0.0% |
| **average** | **11.5%** | **50.0%** | **0.0%** | **0.0%** |

The unmodified model succeeds on a real fraction of episodes on every task
measured, through the same venv, partition, and launcher that produced the
0.0% ablated/shuffled results — so those zeros are a real effect of the
intervention, not a broken harness.

**Why these differ from the baseline column in the tables above.** Those
figures (41.7% / 45.8% / 16.7% / 95.8%) come from the original July sweep
(`../eval.sh`), which ranged `--vam-stop-video-denoising-step` over
`stop_steps=(0 … 35)`; the recorded numbers are from that sweep rather than
from the fixed `stop=23` used by every Experiment 1 condition. The
apples-to-apples comparison is therefore this re-run's column against
ablated/shuffled — both at `stop=23` — and it tells the same story, with the
same sign and the same collapse to zero. The July run's own logs are no
longer on disk (scratch's 30-day purge), so the exact per-`stop` provenance
of those four numbers could not be re-derived directly.

**Read the ablation's magnitude off the matched column, not the July one.**
At the settings every Experiment 1 condition actually used, baseline averages
**11.5%**, not 50.0%. The intervention still drives every task to exactly
zero, so the qualitative finding — mimic-video's world-model signal is
causally load-bearing, and a wrong-episode substitute is worth no more than
zeros — is unaffected. But the drop is 11.5 → 0.0 points, not 50 → 0, and the
interpretation paragraphs above were written against the larger figure.

**Eggplant is an outlier in this discrepancy and is not fully explained.**
Carrot/Spoon/Stack land at 0.25-0.50× their July figures, which a
best-of-sweep selection effect covers comfortably. Eggplant lands at 0.09×
(8.3% vs 95.8%) — an order of magnitude, not a factor of two to four. Either
that task is unusually sensitive to `--vam-stop-video-denoising-step`, or
something else differs that has not been identified; with the July logs gone,
this was not resolved. Statements elsewhere in this document that lean on
Eggplant's 95.8% (e.g. "including Eggplant, which baseline solved 95.8% of
the time") describe the July sweep's figure, which did not reproduce at
`stop=23`.

**Decision: not pursuing further.** The July logs that could have settled
this are gone (30-day `/scratch` purge), and the qualitative finding this
discrepancy sits next to (ablation drives every task to exactly zero) is
unaffected by which baseline figure is correct. Documenting as an open,
unresolved measurement anomaly rather than spending more compute chasing it.

**Update 2026-08-21 — this is resolved below.** The "Eggplant anomaly" was
never a real anomaly: `stop=23` was simply the wrong operating point. See the
next section — at the correct setting (`stop=1`), Eggplant reproduces the
July figure almost exactly (87.5% vs 95.8%).

## Recompute at the correct operating point (`stop=1`, 2026-08-21)

Everything above (this doc's headline table, the "Baseline sanity re-run,"
the Eggplant discrepancy) was measured at `--vam-stop-video-denoising-step=23`
— a value nobody had explicitly justified, just inherited from an early
config. The user independently supplied a saved July 2026 sweep table
(`stop=0` through `stop=10`) showing `stop=1` maximizes average success
across all four tasks, consistent with this model's own paper (best
performance near `τv≈1`, i.e. minimal denoising). This section re-runs
Experiment 1 at `stop=1` to check whether that holds up post-venv-rebuild
and whether the ablation/shuffle findings survive at the corrected setting.

**A real debugging detour first, worth recording so it doesn't repeat.**
The first attempt at this recompute looked catastrophically slow — jobs
killed by their 30-minute walltime having completed only 1-2 of 24
episodes. Two separate things turned out to be going on, and conflating
them cost real time:
1. **A real bug:** `eval_baseline_stop1.slurm`/`eval_shuffled_stop1.slurm`
   (sed-derived from `eval_baseline.slurm`/`eval_shuffled.slurm`) were
   missing `ulimit -t unlimited`. At `stop=23`, GPU compute so thoroughly
   dominates wall-clock time that the default `RLIMIT_CPU` soft limit
   (~600s of actual CPU-seconds) is never reached; at `stop=1`, GPU compute
   per decision drops enough that the same CPU-bound simulator/Python work
   now accumulates 600s of real CPU time within a normal run, and jobs died
   mid-episode with `CPU time limit exceeded` (exit 152) — see
   `project_hpc_cpu_time_limit` memory. Fixed by adding the `ulimit` line
   to both scripts (now also added to the base scripts as a precaution).
2. **A red herring, briefly mistaken for a second bug:** an indirect timing
   proxy (gaps between `svulkan2` GLFW-warning timestamps in the log, used
   as a stand-in for per-decision latency) showed a suspiciously consistent
   ~39-44s "per replan" on H100 and ~28-29s on H200 — which looked like a
   recurring CUDA-graph-recapture bug. A direct measurement from the
   purpose-built timing wrapper (job 632645, same `stop=1` setting)
   settled it: **median latency is 1060ms**, matching the original
   prediction. The indirect proxy was measuring something other than pure
   decision latency (most likely full 5-env-step SimplerEnv cycles,
   physics+rendering included, not the model call in isolation) and should
   not be trusted as a latency measurement again.

### Results (24 episodes/task, all `EVAL_EXIT=0`, no crashes)

| task | baseline, `stop=1` | July sweep (`stop=1`, reference) | baseline, `stop=23` | shuffled, `stop=1` | shuffled, `stop=23` | ablated, `stop=1` |
|---|---|---|---|---|---|---|
| Put Carrot on Plate | **37.5%** | 41.7% | 20.8% | **0.0%** | 0.0% | **0.0%** |
| Put Spoon on Towel | **50.0%** | 45.8% | 12.5% | **0.0%** | 0.0% | **0.0%** |
| Stack Green Cube | **16.7%** | 16.7% | 4.2% | **0.0%** | 0.0% | **0.0%** |
| Put Eggplant in Basket | **87.5%** | 95.8% | 8.3% | **0.0%** | 0.0% | **0.0%** |
| **average** | **47.9%** | **50.0%** | **11.5%** | **0.0%** | **0.0%** | **0.0%** |

**Baseline at `stop=1` reproduces the July figures within single-episode
noise on every task** (Stack matches to one decimal place) — confirms the
venv rebuild didn't silently change anything, and confirms `stop=1` really
is the model's genuine operating point, not `stop=23`. `stop=23`'s own
baseline (11.5% avg) undersells this model by more than 4x.

**Shuffled collapses to exactly 0.0% on every task at `stop=1` too —
identical to `stop=23`.** This is the more important result for the
thesis's actual research question: the total-collapse-under-content-mismatch
finding is not an artifact of running at a bad operating point. It holds
identically whether the honest baseline is 11.5% or 47.9%. If anything this
strengthens the finding — a model achieving a real 47.9% average is not
somehow "already near zero anyway"; a genuinely competent baseline still
collapses completely the instant the world-model signal comes from the
wrong scene.

**Ablated, rerun at `stop=1` (2026-08-22, `eval_ablated_stop1.slurm`,
jobs 633963-633966, `EVAL_EXIT=0` on all four, `ulimit -t unlimited` added
— the original script never had it, same class of bug as
baseline/shuffled's own `stop=1` recompute).** Collapses to exactly 0.0%
on every task, same as shuffled — the previous `stop=23`-only ablated
number is now confirmed at the model's real operating point too, closing
the last gap in this table. mimic-video now has the complete 3-condition
picture F1-VLA has (baseline / ablated / shuffled, all at one consistent
setting): removing the world-model signal entirely (0.0%) and corrupting
its content (0.0%) are indistinguishable from each other and both total —
unlike F1-VLA, where ablated and shuffled diverge sharply (see that
model's own README), for mimic-video *any* content mismatch, missing or
wrong alike, is fatal.

**Cost per decision also changes materially** — see
`experiment3_cost/README.md`'s own update: median latency at `stop=1` is
1060ms, not 10227ms. This closes most (not all) of the "40-77x more
expensive than F1/LDA" gap; see that doc for the corrected comparison.

**Live oracle probe at `stop=1`** — see `experiment2_oracle/ORACLE_EXPERIMENT.md`'s
own update; the oracle-vs-trivial-baseline comparison looks slightly
different at this setting (oracle now marginally worse than trivial, vs.
marginally better at `stop=23`) — flagged there as a real but small-sample
observation, not over-interpreted.

**Decision on which numbers are canonical going forward:** `stop=1` is now
the reported operating point for mimic-video's baseline/shuffled/oracle/cost
numbers throughout this thesis; `stop=23`'s numbers stay in this document
for provenance (and because the *qualitative* Exp1 finding was independently
confirmed at both), but are superseded, not deleted.

## Ablation sanity check (advisor review, started 2026-10-27) — in progress

The thesis advisor asked, before the 0% above is attributed to the loss of
world-model *information*, to check shapes, masks, attention, activation
values, and whether the action branch still runs correctly under each
ablation. The standard concern (Heimersheim & Nanda 2024, *How to use and
interpret activation patching*) is that zero-ablation can push a network
off its activation distribution, so a collapse can mean "the computation
broke", not "the information was used". Mean- or resample-ablation is the
usual control.

**Findings from reading the code (not yet measured — hypotheses to test,
not results):**

1. **Zero-ablation does not deliver "nothing" to the decoder.**
   `world2action_dit.py` applies `self.ctx_norm = nn.LayerNorm(D)` (affine)
   to `crossattn_emb` before any cross-attention. A zero input normalizes to
   exactly the LayerNorm's learned bias β, identical for every token. Keys
   are then identical across tokens, so cross-attention is uniform and
   returns one constant vector, `v_proj(β)`, at every step. The decoder
   therefore sees a specific constant context it never saw in training.
2. **That constant is out of distribution by construction.** Training
   drops out the proprio *state* embedding (`obs_dropout=0.2`,
   `world2action_model.py`), never the video context — so the decoder was
   never trained to act without (or with a constant) `crossattn_emb`.
3. **The shuffle condition mixes two perturbations.** The image history is
   a 5-frame deque (`--vam-img-horizon 5`) and `VAMShuffledInference`
   draws a new pool frame on *every* control step. At each replan the video
   backbone therefore sees five frames from up to five unrelated episodes:
   not "a coherent clip from another episode" but a temporally incoherent
   clip. "Wrong content" and "no temporal coherence" are confounded.
4. Checked and fine: the pool frames go through the same
   `VAMInference._process_image` as live frames; the decoder's
   cross-attention is built with `attn_mask_type="no_mask"`, so an all-zero
   context cannot produce a fully masked (NaN) softmax.

**Planned measurement** (`ablation_sanity/`, runs along a real baseline
rollout so every condition is evaluated on identical inputs): per replan,
record raw and post-`ctx_norm` statistics of `crossattn_emb`, the
cross-attention entropy of every decoder block, and the decoded actions
under: real, zero (as above), mean-ablation (mean real context over other
episodes), norm-matched noise, stale context (first replan of the episode),
per-step shuffle (as above), and coherent shuffle (one other episode's
consecutive frames). Closed-loop runs follow only for the conditions that
separate "information removed" from "computation broken" (mean-ablation,
coherent shuffle).

### Results (2026-10-28)

**Setup.** Diagnostic: `ablation_sanity/` on all 4 tasks × 24 episodes at
`stop=1` (Carrot: 22, its first two episodes were the smoke test). The
diagnostic drives a normal baseline rollout — its success rates match the
baseline exactly (37.5 / 50.0 / 16.7 / 87.5%), and the driving action
equals the "real" condition to machine precision. 1416 replans in total;
records in `ablation_sanity/records/`, table in `ablation_sanity/summary.md`.
Closed loop: `closed_loop/closed_loop.slurm`, one script for every
condition, same 24 episodes per task, compared episode by episode with
`../paired_stats.py` (thesis protocol: paired differences, Wilson CIs,
stratified paired bootstrap, exact McNemar).

**Diagnostic, identical inputs (means over 1416 replans):**

| context | attention entropy (1 = uniform) | tokens identical? (mean cos) | translation | rotation validity error | decoder state |
|---|---|---|---|---|---|
| real | 0.74 | 0.14 | 0.045 | 0.006 | — |
| zero (Exp1 variant 1) | **1.00** | **1.00** | **0.007** | **0.055** | broken |
| norm-matched noise | 0.84 | 0.01 | **0.010** | **0.052** | broken |
| task mean (mean-ablation) | 0.81 | 0.17 | **0.008** | 0.006 | valid, near-static |
| stale (first replan's) | 0.77 | 0.13 | 0.079 | 0.006 | valid |
| per-step shuffle (Exp1 variant 2) | 0.77 | 0.12 | 0.036 | 0.005 | valid |
| coherent shuffle | 0.75 | 0.11 | 0.050 | 0.005 | valid |

(translation: mean norm of the predicted position deltas; rotation validity:
mean |column norm − 1| of the predicted 6D rotation, 0 for a valid rotation.
No condition produced NaNs.)

The code-reading findings are confirmed: under zero-ablation every context
token is identical after `ctx_norm` and cross-attention is exactly uniform.
Zero and noise also push the decoder off-manifold: its rotations become
invalid (~9× the real error) and it barely moves. **So Exp1's zero-ablation
0% cannot by itself be read as "the world-model information was used"** —
the decoder's computation itself breaks. Mean-ablation, stale and both
shuffles keep the decoder on-manifold (normal attention entropy, valid
rotations).

**Attention share, keys / values and actions on simulator rollouts
(2026-12-01, `attention_shares.py`, jobs 801607-801610, `summarize_shares.py`).**
Unchanged stop=1 baseline rollouts (46/96 successes: Carrot 9, Spoon 12, Stack 4,
Eggplant 21), 1440 decisions; at each one the decoder is re-run on the same
state and seed under every context. Share = cross-attention on the 2400 observed
tokens (uniform 0.125). K/V change = relative L2 against `real`, mean over
blocks, first denoising step. Action = relative L2 of the normalised action
(whole chunk) against `real`.

| context | n | observed share | entropy | keys obs / fut | values obs / fut | action change | translation | rot. error |
|---|---|---|---|---|---|---|---|---|
| real | 1440 | 0.123 | 0.737 | - | - | 0 | 0.045 | 0.006 |
| zero | 1440 | 0.125 | 1.000 | 0.74 / 0.84 | 0.94 / 0.96 | 0.62 | 0.007 | 0.055 |
| noise | 1440 | 0.125 | 0.837 | 1.27 / 1.29 | 1.82 / 1.72 | 0.63 | 0.010 | 0.052 |
| mean | 1380 | 0.095 | 0.806 | 0.40 / 0.40 | 0.52 / 0.47 | 0.60 | 0.009 | 0.006 |
| stale | 1440 | 0.083 | 0.765 | 0.42 / 0.45 | 0.56 / 0.54 | 0.92 (0.99 without decision 0) | 0.080 | 0.006 |
| shuffle_perstep | 1440 | 0.152 | 0.765 | 0.99 / 0.84 | 1.35 / 1.07 | 0.77 | 0.036 | 0.005 |
| shuffle_coherent | 1440 | 0.144 | 0.746 | 0.87 / 0.82 | 1.21 / 1.06 | 0.87 | 0.050 | 0.005 |

Observed share of `real` per decision: mean 0.123, 5-95% 0.089-0.194, range
0.077-0.221; per task Carrot 0.120, Spoon 0.126, Stack 0.135, Eggplant 0.118.
The decoder spreads its attention over observed and future positions about as
a uniform reader would. Every replacement reaches the keys and values and
changes the action by 60-99%. `stale` equals `real` at decision 0 (by
construction); `mean` misses one episode per task (60 decisions). The 16-clip
open-loop measurement below gave 14% on real Bridge clips.

**Mask / attention test (2026-10-28, `ablation_sanity/mask_attention_test.py`,
results in `mask_attention_test.json`).** Two claims above rested on reading
the code — that the decoder's cross-attention has no mask, and that the
fused kernel computes plain softmax attention (so the recomputed entropy is
the real one). Tested on the real model, 5 real Bridge frames, all 24
decoder blocks, 19,200 context tokens:

| check | real context | zero context |
|---|---|---|
| kernel output vs manual mask-free softmax attention (max relative error) | 1.8e-3 (bf16 precision) | 0 |
| perturbing one context token at positions 0 / 4800 / 9600 / 14400 / 19199 changes the real module's output | yes, every position (smallest relative change 1.5e-3) | yes, every position |
| attention weights | 5e-11 … 0.26 | exactly 1/19,200 for every token (uniform) |
| control: same perturbation on a deliberately masked position (manual attention) | 0 change | 0 change |

So there is no mask, the kernel is standard softmax attention, and under
zero-ablation attention is exactly uniform. Caveat: no unperturbed re-run of
the kernel was done, so the smallest real-context change (1.5e-3) is not
separated from kernel nondeterminism by a direct measurement; the masked
control giving exactly 0 shows the test can detect a mask.

**Closed loop, paired (baseline 46/96 = 47.9%, Wilson 95% [38.2, 57.8]):**

| condition | successes | paired difference [95% CI] | moved the correct object |
|---|---|---|---|
| baseline (rerun) | 46/96 | — | 64/96 |
| zero | 0/96 | −47.9 pp [−56.2, −39.6] | 0/96 |
| per-step shuffle | 0/96 | −47.9 pp [−56.2, −39.6] | 0/96 |
| coherent shuffle | 0/96 | −47.9 pp [−56.2, −39.6] | 0/96 |
| task mean | 0/96 | −47.9 pp [−56.2, −39.6] | 0/96 |
| stale (first replan's real context) | 0/96 | −47.9 pp [−56.2, −39.6] | 12/96 (grasped 4/96) |

Exact McNemar p < 0.0001 for every completed condition (all discordant
pairs are baseline-only). The rerun baseline reproduces the August
`stop=1` numbers on every task.

**What this means.**
1. The 0% collapse is **not** an artifact of breaking the decoder: the
   on-manifold controls collapse just as completely. Mean-ablation gives a
   valid but almost motionless policy — the average forecast carries no
   usable plan. Both shuffles give valid, normally sized motions that never
   even touch the correct object — the decoder follows the wrong forecast.
2. Temporal incoherence is **not** the explanation for the shuffle result:
   a coherent clip from another episode is exactly as fatal as the per-step
   mix.
4. An *outdated* forecast of the right episode is also fatal, but not
   content-free: reusing the episode's first-replan context gives 0/96
   successes yet still moves the correct object in 12/96 episodes (grasps
   it in 4/96) — the only intervention with any partial progress. The
   decoder needs a forecast that is both correct and current. This is the
   natural entry point for Experiment 7 (horizon-shifted foresight).
3. Exp1's qualitative conclusion for mimic-video therefore stands, on firmer
   ground: the action decoder depends on the *content* of the current,
   correct forecast. For reporting, the shuffle and mean conditions are the
   citable evidence; the zero-ablation number should be quoted only with
   the off-manifold caveat above.

   **Revised 2026-11-07, see the next section.** `crossattn_emb` is the
   decoder's only view of the scene and the task: it has no image or text
   input of its own. Every condition above replaced all of it, so they
   remove perception together with the forecast. "Depends on the forecast"
   is not separated from "depends on seeing the scene".

### Can the future be removed while keeping perception? (2026-11-07)

`ablation_sanity/future_removal_test.py` (job 745541, results in
`future_removal_test.json`, log `future-rm-745541.out`). The context has
16 latent frames × 1200 tokens: tokens 0–2399 are the 2 observed latent
frames (the 5 input frames), tokens 2400–19199 the 14 future frames. At
`stop=1` (sigma 68.3 of 80) the future positions start from seed-fixed noise
that is identical for every input, so whatever they carry beyond that noise
comes from the observed frames and the prompt through the video model's
self-attention.

16 real Bridge clips (8 episodes × 2 time points, own task string), same
robot state and seed for every condition, decoder output compared to the
unmodified context (`full`). Open loop, no simulator.

| context given to the decoder | tokens | action change vs full (rel. L2) | translation | rotation validity error |
|---|---|---|---|---|
| full (as in the policy) | 19200 | 0 (repeat: 0) | 0.069 | 0.007 |
| future part only (observed tokens dropped) | 16800 | **0.05** | 0.066 | 0.007 |
| observed part of full only (future dropped after the video model) | 2400 | 0.38 | 0.027 | 0.010 |
| video model run on the 2 observed frames only, no future positions at all | 2400 | 0.29 | **0.006** | 0.010 |
| same + other clips' mean future (token count restored) | 19200 | 0.33 | **0.004** | 0.005 |
| full's observed part + other clips' mean future | 19200 | 0.26 | 0.019 | 0.006 |

Other measurements:

- Shapes as expected: `[1, 16, 30, 40, 2048]` vs `[1, 2, 30, 40, 2048]`;
  same sigma (68.3) in both runs; no NaN in any condition.
- Without future positions the observed tokens themselves change a lot:
  relative L2 0.79, cosine 0.67 to the same tokens in the full run. Inside
  the video model the observed and future tokens mix heavily by layer 20.
- The decoder's attention on the observed tokens is 14% (uniform would be
  2400/19200 = 12.5%): it reads mostly the future positions.
- The decoder's cross-attention has no positional encoding (RoPE only in its
  self-attention), so dropping tokens does not shift any positions; the
  19200-token controls rule out the token count as the cause.

**What this means.**
1. The decoder takes almost everything it uses from the future positions:
   dropping the observed tokens changes the action by 5%, dropping the
   future ones by 29–38%.
2. Every way of removing the future (before or after the video model, with
   or without restoring the token count) gives a near-static policy:
   translation falls from 0.069 to 0.004–0.027. The same symptom preceded
   the closed-loop 0% of the task-mean condition.
3. At `stop=1` the future positions are not a separate forecast that can be
   switched off while perception stays. They are where the video model puts
   its processed view of the observed frames and the prompt. In mimic-video
   as deployed, "remove the forecast" and "remove perception" cannot be
   separated by ablating context tokens, so Experiment 1's 0% does not show
   that the decoder uses *predicted future* content.
4. A test that can separate them has to vary how far the forecast is
   generated (more denoising steps before the context is read, the
   advisor's point 4 / Experiment 9), not which tokens are removed.

Caveats: open loop on 16 clips with one fixed robot state; "near-static" is
judged from the predicted translation, not from closed-loop success.

## Not yet done

- [ ] **Confound not yet separated:** same as F1-VLA's copy of this
      experiment — the shuffle pool draws from the entire
      `bridge_orig_lerobot` dataset with no task filtering (verified
      2026-08-21), so "wrong episode, same task" and "wrong task entirely"
      are mixed into one condition. Given mimic already collapses to 0%
      under this mixed condition, a same-task-only variant could only
      sharpen the finding (rule out "maybe a same-task wrong episode would
      have partially worked"), not weaken it — lower priority than F1's
      version of this gap, where the direction of a possible correction
      actually matters.
