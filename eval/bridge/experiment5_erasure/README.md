# Experiment 5 — Concept erasure (mimic-video)

**Status: Level A run and decisive. Level B (causal downstream re-injection)
not started, scoped pending Level A's outcome.**

## Motivation

Experiment 4's decisive control found the probe ~3.5x WORSE than a constant
predictor on current end-effector pose, while an episode-identity probe
scored near-perfect (see the corrected number below — the original "100%,
40x chance" figure had a bug, fixed as part of this experiment). Read
together, this is consistent with the representation being dominated by
which-scene-is-this, with a probe fit on ~30 training episodes extrapolating
catastrophically to unseen scenes regardless of pooling design (confirmed
across two structurally different extraction designs, see
`experiment4_probing/README.md`'s "Cross-model finding").

Rather than re-extracting with more episodes (expensive, ~1.5h/run, unclear
payoff given Bridge episodes cluster into a handful of scene families) this
tests the hypothesis directly and cheaply: **surgically remove the
scene-identity direction from the already-extracted features, then check
whether pose becomes recoverable in what's left.** If it does, scene
dominance was masking real pose information. If it doesn't, the problem is
elsewhere (extraction/pooling or genuine data scarcity), and no amount of
"more episodes" alone would have been guaranteed to fix it either.

## Method: LEACE, not INLP

Belrose, Schneider-Joseph, Ravfogel, Cotterell, Raff, Biderman, "LEACE:
Perfect linear concept erasure in closed form" (NeurIPS 2023,
arXiv:2306.03819). Chosen over the more commonly-cited INLP (Ravfogel et
al. 2020) for three concrete reasons relevant here, not just novelty:

- **Continuous/vector targets are native, not a retrofit.** INLP's machinery
  and guarantees are built around linear *classifiers*; LEACE is derived
  directly from the cross-covariance `Cov(X, Z)`, well-defined for any real
  vector `Z`. Level B's actual target (9-D pose) needs this; Level A's
  target (episode identity) is used here as a one-hot vector for the same
  reason, so both stages share one method.
- **Provably minimal distortion.** Among all affine maps that make `Z`
  linearly unrecoverable from the result, LEACE's closed-form choice is the
  one minimizing `E[||r(x)-x||^2]`. This matters for Level B's planned
  comparison against Experiment 1's full-signal ablation: if erasure itself
  over-damaged the representation, a resulting behavior change wouldn't be
  attributable to removing *just* the pose-relevant content.
- **Closed-form.** No iterative train/remove/retrain loop (unlike INLP), so
  the same code runs across multiple models/checkpoints without a separate
  training cycle each time -- practical given this needs to run on 2+
  checkpoints across at least 2 models.

**Not used: O-LEACE (the oracle variant).** The paper documents that fitting
a per-point erasure directly from that point's own true label can
paradoxically leave *more* nonlinearly-recoverable concept information than
proper train-fit/held-out-apply erasure -- the opposite of the goal. `fit_leace`
is only ever called on the train split; `erase()` is then applied unchanged
to held-out data. Same train/val discipline already used for feature
standardization and ridge alpha selection elsewhere in this experiment, not
a new one introduced here.

**Implementation notes** (`leace.py`): whitening uses ridge-regularized
eigenvalues of `Cov(X)`, not a raw pseudo-inverse -- with `d` in the
thousands and `n` in the hundreds, `Cov(X)` has rank <= n-1, and
un-regularized whitening would divide by near-zero eigenvalues and amplify
noise directions. Validated on synthetic data with a KNOWN injected concept
direction before ever touching real features (`python leace.py`):

```
R^2 before erasure: 0.6694   (d=200 < n=300 regime)
R^2 after erasure:  -0.0052  (held-out, never seen by fit)
SELF_TEST_PASSED

R^2 before (d=3072 >> n=300, matching our real regime): 0.3787
R^2 after erasure:  0.0026
relative distortion: 0.0619
PASS
```

## A bug found and fixed along the way

Building this surfaced a real leak in `experiment4_probing/positive_control.py`:
its alpha was selected by directly maximizing accuracy **on the held-out val
set** -- val used for both hyperparameter selection and evaluation. This
inflated the originally-reported "100%, 40x chance" episode-identity result
for both mimic-video and F1-VLA. Fixed to select alpha via k-fold CV within
the train split only (matching `train_probe.py`/`compare_targets.py`'s
already-correct methodology), and re-run -- see
`experiment4_probing/positive_control.py`'s updated docstring and the
corrected numbers there. The qualitative finding survives (episode identity
is still far above chance), the specific magnitude needed correcting.

A related design subtlety surfaced while building Level A's own
episode-identity validation: it must stay within the SAME set of episodes
the eraser was fit to distinguish. Checking a 30-episode eraser's effect
against a *different* 40-episode/different-split classification task tests
a higher-rank problem (up to 39 separating directions vs. the 29 the eraser
targets) that a working eraser isn't obligated to solve -- this produced a
misleadingly bad "erasure failed" reading before being caught by checking
against fresh samples of the *same* 30 episodes instead.

## Results

Run 2026-08-18, features from `experiment4_probing/features_{variant}.npz`
(the original mean+std-pooled extraction), episode-level split (30 train /
10 val episodes), n=400.

| variant | episode-ID before | episode-ID after erasure | current-pose gain before | current-pose gain after |
|---|---|---|---|---|
| finetuned | 100.0% (chance 3.3%) | **2.7%** | −251.4% | **−250.0%** |
| pretrained | 97.3% (chance 3.3%) | **4.0%** | −247.1% | **−249.9%** |

Erasure worked as designed -- episode identity collapses from near-perfect
to indistinguishable from chance, on fresh held-out samples of the exact
episodes it was fit to separate, for both checkpoints. **Current pose does
not become recoverable.** The gain over a constant predictor is essentially
unchanged (within noise) before and after erasure.

## Verdict: scene dominance is refuted as the (sole) explanation

The hypothesis motivating this experiment -- "pose information is present
but masked by the scene-identity confound" -- does not hold. Once the
confound is genuinely and completely removed (verified independently, not
assumed), pose recoverability doesn't improve at all. Whatever limits
current-pose recovery is not simply "the probe was distracted by a stronger,
irrelevant signal."

This narrows, rather than closes, the remaining explanations from
`experiment4_probing/README.md`:
- extraction/pooling is still too lossy (plausible for the original
  mean+std-over-19200-tokens design; less clear for F1-VLA's
  individually-kept 30 tokens -- see that repo's Experiment 5 results)
- genuine data scarcity: not enough distinct episodes/samples for a linear
  probe to find a real but weak pose signal at all, confound or not
- the representation genuinely does not encode pose linearly at this
  extraction point

## Level B: not started

The causal downstream test -- erase the pose-relevant direction specifically
(once one can be reliably identified), re-inject the erased representation
into the frozen action decoder at the same hook point as Experiment 1
(`crossattn_emb`), and compare the resulting action sensitivity/success rate
against Experiment 1's full-signal ablation -- was scoped to run only if
Level A suggested a real, recoverable pose direction worth erasing causally.
Given Level A's negative result (pose isn't reliably identifiable as a
direction in the first place, confound removed or not), building Level B on
top of a noisy, poorly-identified erasure target would not be interpretable
right now. Revisit if a future extraction change makes pose linearly
recoverable at all.

## Files

- `leace.py` -- LEACE fit/erase implementation + synthetic self-test
- `scene_erasure_diagnostic.py` / `scene_erasure.slurm` -- Level A

## Not yet done

- [ ] Re-run against `experiment4_probing/features_*_v2.npz` (spatial-grid
      pooled re-extraction) once that finishes, for a same-model
      before/after-pooling-fix comparison.
- [ ] Decide on Level B based on whether any future extraction change makes
      pose linearly identifiable.

## Rerun with the corrected probe (2026-12-15, `erasure_fixed.py`, `future_beyond_current.py`)

The earlier Level A numbers were measured with the Experiment 4 ridge probe
that had no intercept, so their pose gains carry no information. Rerun on the
2026-12-14 re-extracted features with the corrected probe (intercept,
episode-grouped CV) and the Experiment 4 episode split. Gains over the
constant on held-out episodes; LEACE fit on the train split only.

| | F1-VLA | mimic-video | LDA-1B |
|---|---|---|---|
| before: current / future | +12.3% / −0.9% | +2.9% / −0.2% | +81.7% / +58.7% |
| episode identity erased (id acc. → ) | −1.1% / −0.4% (1.00 → 0.01) | −6.7% / +0.2% (1.00 → 0.05) | +71.3% / +55.6% (0.98 → 0.57) |
| current pose erased | 0.0% / −1.8% | 0.0% / −0.3% | 0.0% / −0.1% |
| random subspace of the same rank erased, 5 draws (mean) | +10.1% / −0.7% | −2.9% / −0.2% | +21.6% / −9.7% |
| future from the TRUE current pose alone (no features) | +2.6% | +2.1% | +66.3% |
| future minus its linear prediction from the true current pose, from the features | −1.1% | −0.1% | +3.0% |

Reading:

- **F1-VLA:** the little current pose it carries (+12%) goes with episode
  identity (erasing which scene it is removes it); no future information.
- **mimic-video:** current pose at noise level (random erasures move it by
  −16 to +4 points); no future information.
- **LDA-1B:** the pose is not a by-product of scene identity (erasing
  identity, only partly successful, leaves +71% / +56%). Erasing current pose
  removes the future readout, but so does erasing a random subspace of the
  same size (116 of 5120 dims with 600 samples), so the erasure alone cannot
  say why. The residual test answers it: the true current pose alone predicts
  the future change better (+66%) than the features do (+59%), and what the
  current pose does not explain is barely readable from the features (+3%,
  one split, no interval). So LDA-1B's "future" readout is almost entirely
  the current pose implying the next movement, not separate information about
  the future.
- **Caveat for F1-VLA and mimic-video:** on Bridge, even the true current
  pose predicts the 5-step future change only by +2-3%, so this target leaves
  little room for any representation to show future information.

## Nonlinear probes (2026-12-15, `mlp_probes.py`)

Does the conclusion above hold for a nonlinear probe ("the future is there,
just not linearly")? The ridge intercept flaw never applied to MLPs, but the
earlier MLP runs used older feature files and chose their stopping epoch on
the validation episodes. Here: the ProbeHead of
`experiment4_probing/train_probe.py` (2 × 256, ReLU, dropout 0.1), the same
episode split as above, weight decay and epochs chosen by 5-fold CV grouped by
episode on the training episodes only, refit with 3 initialisation seeds
(mean, range in brackets). Conditional probing (Hewitt et al. 2021): future
from [true current pose, features] minus future from the true current pose
alone; > 0 would mean the features add future information. Jobs 836070–836072
(300 epochs max); LDA-1B rerun with up to 1500 epochs (836106) because its CV
hit the 300-epoch cap; the 1500-epoch numbers are shown.

| gain over constant, % | F1-VLA | mimic-video | LDA-1B |
|---|---|---|---|
| current pose from features | +11.4 [+8.1, +14.9] | −24.0 [−33.5, −18.1] | +83.5 [+83.0, +84.2] |
| future change from features | −2.1 | −10.3 | +73.3 |
| future change from the true current pose | +2.7 | +2.2 | +80.0 |
| future from pose + features | −1.7 | −6.1 | +74.8 |
| **conditional gain (pp)** | **−4.4** | **−8.3** | **−5.2** |
| residual future from features | −1.6 | −12.5 | −13.8 |

Reading: no model's features add future information beyond the true current
pose for a nonlinear probe either; adding them to the pose makes the
prediction worse (more inputs to overfit, nothing to gain). LDA-1B's MLP reads
the future change better than ridge did (+73% vs +59%), but the true current
pose through the same MLP does better still (+80%). mimic-video's MLP falls
below the constant (4096 dims, 300 training samples): no pose readable.
F1-VLA's MLP matches the linear probe (+11% vs +12% current pose).
Same caveats: one split; LDA-1B 16 episodes.

## Intervals: every episode held out once (2026-12-15, `probe_ci.py`)

Advisor's point 3 applied to the probes: the numbers above come from one
episode split (a quarter of the episodes evaluated, no interval). Here the
corrected ridge probe is cross-fitted (4 folds by episode, so every episode is
held out once; 5 repeats with different fold assignments, held-out errors
averaged), and the 95% CI comes from a bootstrap over episodes. Gain over
the constant predictor, %; conditional = future from [true pose, features]
minus future from true pose (points, paired bootstrap).

| | F1-VLA (40 ep.) | mimic-video (40 ep.) | LDA-1B (16 ep.) |
|---|---|---|---|
| current pose from features | +5.0 [−0.1, +9.6] | −0.1 [−4.9, +3.9] | +79.3 [+74.2, +83.7] |
| future change from features | −0.0 [−0.2, +0.2] | +0.0 [−0.2, +0.3] | +56.8 [+44.8, +67.0] |
| future change from the true current pose | +0.4 [−1.2, +1.9] | +0.5 [−1.1, +1.8] | +65.7 [+52.6, +76.1] |
| future from pose + features | −0.0 [−0.3, +0.2] | +0.0 [−0.2, +0.3] | +60.4 [+49.1, +69.9] |
| **conditional (points)** | **−0.5 [−1.9, +1.2]** | **−0.5 [−1.8, +1.1]** | **−5.3 [−10.1, −1.2]** |
| residual future from features | +0.3 [−0.1, +0.6] | +0.1 [−0.2, +0.4] | +1.2 [+0.5, +2.3] |

Reading: the single split was favourable for F1-VLA (+12.3% there vs +5.0%
here, interval touching 0) and mimic-video (+2.9% vs −0.1%); these
cross-fitted numbers supersede it. No model's features add future
information beyond the true current pose: the conditional gain is never
positive and is significantly negative for LDA-1B; the residual version
finds at most 1–2%. LDA-1B rests on 16 episodes; an extension to 48
(`experiment4_probing/probe_more.slurm`, scene seeds 7016–7047) is running.

## LDA-1B on 48 episodes (2026-12-17, job 840808, `probe_ci_48.json`)

The LDA-1B column above rested on 16 episodes. 32 more live RoboCasa
episodes were extracted (scene seeds 7016–7047, jobs 836179–836182,
`LDA-1B/eval/bridge/experiment4_probing/probe_more.slurm`) and merged with
the first 16 (`merge_more.py`; 48 episodes × 50 decisions = 2400 samples).
Same cross-fitted probe and intervals.

| LDA-1B | 16 episodes | **48 episodes** |
|---|---|---|
| current pose from features | +79.3 [+74.2, +83.7] | **+86.3 [+82.8, +88.8]** |
| future change from features | +56.8 [+44.8, +67.0] | **+70.1 [+64.8, +74.3]** |
| future change from the true current pose | +65.7 [+52.6, +76.1] | **+68.9 [+60.2, +75.8]** |
| future from pose + features | +60.4 [+49.1, +69.9] | **+72.9 [+67.8, +76.9]** |
| **conditional (points)** | **−5.3 [−10.1, −1.2]** | **+4.0 [+0.4, +8.5]** |
| residual future from features | +1.2 [+0.5, +2.3] | **+10.0 [+7.3, +13.3]** |

Reading:

- The sign of the conditional gain flipped. With 16 episodes, adding the
  5120 features to the true pose made the prediction worse (too few
  episodes to fit that many inputs); with 48, the features add a small,
  significant amount beyond the current pose (+4.0 points; residual +10%).
- So the earlier statement "LDA-1B holds no future information beyond its
  current pose" does not hold on 48 episodes. The hidden state carries the
  pose and a little more about the next movement.
- **What that extra information is, is not tested.** The model sees a
  short history of frames, so its hidden state can hold the recent motion
  (velocity), which the current pose alone does not contain; information
  about where the arm is moving is not the same as a forecast. The direct
  test is a stronger baseline: condition on the current *and the previous*
  pose (both are in the data, consecutive decisions of each episode) and
  see whether the features still add anything.
