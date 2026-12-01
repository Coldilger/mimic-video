"""Experiments 6-7 (mimic-video): replaced / horizon-shifted FUTURE TOKENS of
the decoder context (README.md). Same readings as F1-VLA's analyze_exp67.py.

1. Closed loop: success of each condition paired with `control` by (task, episode)
   (the deployed policy through the same hook), paired_stats (Wilson, stratified
   paired bootstrap, exact McNemar), Holm over the conditions. The check row
   compares `control` with Experiment 1's baseline (`exp1_baseline_stop1_seed0`).
2. Single decision: d(donor, own) over the 5 executed steps of the normalised
   10-d action (L2 norm per step, mean over steps) against the floor
   d(own2, own) from a second video seed; per-episode means, bootstrap over
   episodes within task. Also the relative change of the future tokens (donor
   vs own; own2 vs own), fallback share, lookahead exactness (max state
   difference of the twin env at the start of the lookahead), and for the
   smoke's DIAG runs the relative difference between the lookahead's tokens and
   the next real decision's tokens.

    python analyze_exp67.py [--smoke]   # writes exp67_summary.json
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired_stats import load_outcomes, paired_report  # noqa: E402

RESULTS = HERE.parent / "SimplerEnv" / "results"
REC = HERE.parents[2] / "outputs" / "exp67" / "records"
SFX = "_smoke2" if "--smoke2" in sys.argv else "_smoke" if "--smoke" in sys.argv else ""
CONDS = {
    "own_m2": ("own future tokens, 2 decisions earlier", "6"),
    "own_m1": ("own future tokens, 1 decision earlier", "6"),
    "own_p1": ("own future tokens, 1 decision later (lookahead)", "6"),
    "own_p2": ("own future tokens, 2 decisions later (lookahead)", "6"),
    "bank_same_task": ("same task, another episode", "1"),
    "bank_other_task": ("same table, another task", "1"),
    "bank_other_scene": ("other scene", "1"),
    "real_static": ("current frame as the whole future (no future)", "6"),
    "real_0": ("true next 56 frames (oracle)", "6"),
}


def outcomes(tag):
    return load_outcomes(RESULTS / "mimic_swap", tag=f"mimic_swap_{tag}{SFX}_seed")


def holm(ps):
    order, out, run = sorted(ps, key=ps.get), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def decisions(tag):
    eps = {}
    for f in sorted((REC / f"{tag}_seed0{SFX}").glob("*/episode_*.npz")):
        rr = np.load(f, allow_pickle=True)["records"]
        eps[(f.parent.name, int(f.stem.split("_")[1]))] = [
            np.mean([r["d_donor"] for r in rr]), np.mean([r["d_floor"] for r in rr]), np.mean([r["fc_rel_donor"] for r in rr]),
            np.mean([r["fc_rel_seed"] for r in rr]), np.mean([r["fallback"] for r in rr]), len(rr),
            max([r["lookahead_diff"] for r in rr if r.get("lookahead_diff") is not None], default=np.nan),
            np.nanmax([r.get("diag_prev_lookahead_rel") if r.get("diag_prev_lookahead_rel") is not None else np.nan for r in rr])
            if any(r.get("diag_prev_lookahead_rel") is not None for r in rr) else np.nan,
            np.mean([r["seconds"] for r in rr])]
    return eps


def boot(keys, x, n=10000, seed=0):
    tasks = np.array([k[0] for k in keys])
    g = [np.flatnonzero(tasks == t) for t in np.unique(tasks)]
    rng = np.random.default_rng(seed)
    bs = [x[np.concatenate([rng.choice(i, len(i)) for i in g])].mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ctl = outcomes("control")
    base = load_outcomes(RESULTS / "mimic_exp1_closed_loop", tag="exp1_baseline_stop1_seed")
    summary = {"closed_loop": {}, "single_decision": {}}
    if base and ctl:
        r = paired_report(base, ctl)
        print(f"Check: exp1 baseline {r['base_successes']}/{r['n']} vs control {r['cond_successes']}/{r['n']}, "
              f"{100 * r['diff']:+.1f} pp [{100 * r['diff_ci95'][0]:+.1f}, {100 * r['diff_ci95'][1]:+.1f}], p = {r['mcnemar_p']:.3g}\n")
        summary["control_vs_baseline"] = {k: r[k] for k in ("n", "base_successes", "cond_successes", "diff", "mcnemar_p")}
    reps = {}
    for t in CONDS:
        cond = outcomes(t)
        if cond:
            reps[t] = paired_report(ctl, cond)
    adj = holm({t: r["mcnemar_p"] for t, r in reps.items()})
    print("## Closed loop, paired with `control`\n\n| condition | point | n | control | condition | diff [95% CI] | McNemar p | Holm p | lost / gained |\n|---|---|---|---|---|---|---|---|---|")
    for t, (lab, pt) in CONDS.items():
        if t not in reps:
            print(f"| `{t}` {lab} | {pt} | — | | | pending | | | |")
            continue
        r = reps[t]
        print(f"| `{t}` {lab} | {pt} | {r['n']} | {r['base_successes']} | {r['cond_successes']} | {100 * r['diff']:+.1f} pp "
              f"[{100 * r['diff_ci95'][0]:+.1f}, {100 * r['diff_ci95'][1]:+.1f}] | {r['mcnemar_p']:.3g} | {adj[t]:.3g} | "
              f"{r['discordant_base_only']} / {r['discordant_cond_only']} |")
        summary["closed_loop"][t] = {k: r[k] for k in ("n", "base_successes", "cond_successes", "diff", "diff_ci95", "mcnemar_p",
                                                       "discordant_base_only", "discordant_cond_only", "per_task")} | {"holm_p": adj[t]}
    print("\n## Single decision (same state, same decoder seed)\n\n| condition | episodes | decisions | d(donor, own) | floor d(own2, own) | donor − floor [95% CI] | "
          "future-token change donor / reseed | fallback | lookahead state diff | diag: lookahead tokens vs next decision (rel) | s / decision |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for t in ("control",) + tuple(CONDS):
        e = decisions(t)
        if not e:
            continue
        keys = sorted(e)
        m = np.array([e[k] for k in keys], float)
        d = m[:, 0] - m[:, 1]
        lo, hi = boot(keys, d)
        s = {"episodes": len(keys), "decisions": int(m[:, 5].sum()), "d_donor": float(m[:, 0].mean()), "d_floor": float(m[:, 1].mean()),
             "diff": float(d.mean()), "diff_ci": (lo, hi), "fc_rel_donor": float(m[:, 2].mean()), "fc_rel_seed": float(m[:, 3].mean()),
             "fallback": float(np.average(m[:, 4], weights=m[:, 5])), "lookahead_state_diff": float(np.nanmax(m[:, 6])) if not np.isnan(m[:, 6]).all() else None,
             "diag_rel": float(np.nanmax(m[:, 7])) if not np.isnan(m[:, 7]).all() else None, "seconds": float(np.average(m[:, 8], weights=m[:, 5]))}
        summary["single_decision"][t] = s
        fmt = lambda v: "—" if v is None else f"{v:.2e}"
        print(f"| `{t}` | {s['episodes']} | {s['decisions']} | {s['d_donor']:.4f} | {s['d_floor']:.4f} | {s['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
              f"{s['fc_rel_donor']:.2f} / {s['fc_rel_seed']:.2f} | {100 * s['fallback']:.1f}% | {fmt(s['lookahead_state_diff'])} | {fmt(s['diag_rel'])} | {s['seconds']:.1f} |")
    (HERE / f"exp67{SFX}_summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
