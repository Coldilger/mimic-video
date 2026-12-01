"""Exp 2 for mimic-video (vam_exp2_inference.py): distance of every condition's
normalised action (5 executed steps x 10 dims) to the action decoded from the
model's OWN context (video seed 0), same state and decoder seed.

    python analyze_exp2.py       # markdown; writes exp2_oracle_summary.json

rel = |a - own|_F / |own|_F per decision; own2 = other video seed, noise2 =
other decoder seed. Intervals: bootstrap over EPISODES (task x scene,
stratified by task). `full` restricts to decisions with all 56 real future
frames (later ones repeat the last frame)."""
import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
CONDS = ("noise2", "own2", "oracle", "static", "oracle_oth")
eps = []
for d in sorted((HERE / "records_exp2").iterdir()):
    for f in sorted(d.glob("episode_*.npz")):
        eps.append((d.name, int(f.stem.split("_")[1]), list(np.load(f, allow_pickle=True)["records"])))
allr = [r for *_, rr in eps for r in rr]
A = lambda r, c: np.asarray(r["norm"][c], float)
print(f"episodes {len(eps)}, decisions {len(allr)}, shape {A(allr[0], 'own').shape}, full future {sum(r['n_real_future'] == 56 for r in allr)}")
print("own vs executed, max abs (raw):", max(r["own_vs_executed_max"] for r in allr))
print("available:", {c: sum(c in r["norm"] for r in allr) for c in CONDS}, "non-finite:", sum(not np.isfinite(A(r, c)).all() for r in allr for c in r["norm"]))
print("identical to own:", {c: sum(np.array_equal(A(r, c), A(r, "own")) for r in allr if c in r["norm"]) for c in CONDS})
rel = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-8))
def stat(get, keep=lambda r: True):
    g = {}
    for t, e, rr in eps:
        v = [get(r) for r in rr if keep(r)]; v = [x for x in v if x is not None]
        if v: g[(t, e)] = v
    keys = sorted(g); rng = np.random.default_rng(0)
    strata = [[k for k in keys if k[0] == t] for t in sorted({k[0] for k in keys})]
    S = {k: (np.sum(g[k]), len(g[k])) for k in keys}; bs = []
    for _ in range(2000):
        p = [S[st[i]] for st in strata for i in rng.integers(0, len(st), len(st))]
        bs.append(sum(x for x, _ in p) / sum(n for _, n in p))
    v = np.concatenate([np.asarray(g[k], float) for k in keys])
    return v, float(v.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
out = {}
for lab, keep in (("all", lambda r: True), ("full", lambda r: r["n_real_future"] == 56)):
    print(f"\n[{lab}]\n| condition | n | rel: mean [95% CI] | median | p90 | p99 | max | cosine median |\n|---|---|---|---|---|---|---|---|")
    for c in CONDS:
        v, m, ci = stat(lambda r: rel(A(r, c), A(r, "own")) if c in r["norm"] else None, keep)
        cs = [float(np.dot(A(r, c).ravel(), A(r, "own").ravel()) / (np.linalg.norm(A(r, c)) * np.linalg.norm(A(r, "own")) + 1e-8)) for r in allr if c in r["norm"] and keep(r)]
        out[f"{lab}/{c}"] = dict(n=len(v), mean=m, ci=ci, median=float(np.median(v)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)), max=float(v.max()), cos_median=float(np.median(cs)))
        o = out[f"{lab}/{c}"]
        print(f"| {c} | {o['n']} | {100*m:.1f}% [{100*ci[0]:.1f}, {100*ci[1]:.1f}] | {100*o['median']:.1f}% | {100*o['p90']:.1f}% | {100*o['p99']:.1f}% | {100*o['max']:.0f}% | {o['cos_median']:.3f} |")
    print("paired by decision, rel(oracle) - rel(X):")
    for x in ("own2", "noise2", "static", "oracle_oth"):
        d = stat(lambda r: rel(A(r, "oracle"), A(r, "own")) - rel(A(r, x), A(r, "own")) if x in r["norm"] else None, keep)
        out[f"{lab}/oracle-{x}"] = dict(mean=d[1], ci=d[2], n=len(d[0]))
        print(f"  oracle - {x}: {100*d[1]:+.1f} pp [{100*d[2][0]:+.1f}, {100*d[2][1]:+.1f}], median {100*np.median(d[0]):+.1f}, n={len(d[0])}")
print("\nby task (mean/median %):")
for t in sorted({e[0] for e in eps}):
    print(f"  {t}:", "; ".join(f"{c} {100*np.mean(v):.1f}/{100*np.median(v):.1f}" for c in CONDS for v in [[rel(A(r, c), A(r, 'own')) for k, _, rr in eps if k == t for r in rr if c in r['norm']]]))
print("\nby decision index (mean %):", " ".join(CONDS))
for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 30)):
    print(f"  {lo}-{hi-1}:", " ".join(f"{100*np.mean([rel(A(r, c), A(r, 'own')) for r in allr if lo <= r['k'] < hi and c in r['norm']] or [np.nan]):.1f}" for c in CONDS))
(HERE / "exp2_oracle_summary.json").write_text(json.dumps(out, indent=1))
