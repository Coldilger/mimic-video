# Experiment 2 — Oracle injection (mimic-video)

**Status: recomputed 2026-12-01 with the protocol shared by the three models.**
It extends the oracle study of the mimic-video paper (arXiv:2512.15692, Sec. III
/ Fig. 2). Here the output is a distance between actions in identical states,
not a success rate.

## Protocol
The unchanged deployed policy (`stop=1`, video and decoder seed 0) drives the
robot. After each episode, every decision is decoded again from the same
observation and state under other contexts (`vam_exp2_inference.py`).
Reference: the action from the model's own context; it reproduces the executed
chunk exactly (max difference 0.0). `rel = |a - own| / |own|` over the 5
executed steps x 10 dims, normalised.

The real-future contexts follow the training construction (56 real future
frames, noised to the `stop=1` sigma) with the own context's start noise.

96 episodes (4 tasks x 24 scenes), 1440 decisions (1380 for `oracle_oth`; 384
have all 56 real future frames, later ones repeat the last frame). Intervals:
bootstrap over episodes. Run `exp2_mimic.slurm`, analysis `analyze_exp2.py`,
output `analyze_exp2.out`.

| decoded with | mean [95% CI] | median | p99 | only full future (n=384): mean |
|---|---|---|---|---|
| own context, other decoder seed (`noise2`) | 26.1% [25.2, 27.0] | 25.2% | 80% | 30.5% |
| own context, other video seed (`own2`) | 8.4% [7.6, 9.3] | 4.3% | 68% | 8.3% |
| real future (`oracle`) | 10.4% [9.4, 11.7] | 5.6% | 74% | 10.7% |
| current frame repeated (`static`) | 26.4% [24.8, 28.0] | 17.2% | 105% | 43.1% |
| another episode's future (`oracle_oth`) | 13.7% [12.3, 15.2] | 6.0% | 82% | 13.8% |

Paired, oracle minus X: own2 +2.0 pp [+1.2, +3.0]; oracle_oth −3.4 pp
[−4.5, −2.4]; static −16.0 pp [−17.3, −14.7]; noise2 −15.6 pp [−16.6, −14.7].

## Reading
The real future moves the action 2.0 pp more than another sample of the model's
own forecast does, less than another episode's future, and much less than a
future with no motion. Unlike F1-VLA, mimic's action therefore reacts to the
content of the future tokens.

Not shown: anything about success (nothing here is executed).

Limits: the oracle context is built by the training construction, the own
context by the sampler, and that difference in construction was not measured
separately, so it can be part of the +2.0 pp. `static` is also unusual input (a
video with no motion). In `oracle_oth` the observed frames and the future come
from different episodes. The future tokens also carry what the model saw, so
this does not show that the forecast, rather than perception, matters.

## Superseded
The live probe of `ORACLE_EXPERIMENT.md` used one task. Its earlier summary
("the gap between oracle and the trivial baseline is almost zero") came from
offline replay and is not cited (`OFFLINE_PROBE_BACKLOG.md`).
