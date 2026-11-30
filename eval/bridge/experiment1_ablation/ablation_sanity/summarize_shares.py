"""Summary of records_shares*/<TASK>/episode_*.json (attention_shares.py):
mean over decisions per condition, the per-episode spread of the real share,
and the same numbers per task.   python summarize_shares.py records_shares"""
import json, pathlib, sys
import numpy as np
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "records_shares")
eps = [(f.parent.name, f.name, json.loads(f.read_text())) for f in sorted(root.glob("*/episode_*.json"))]
rows = [(t, f, r) for t, f, d in eps for r in d["rows"]]
print(f"episodes {len(eps)}, decisions {len(rows)}; T {sorted({r['T'] for _, _, r in rows})}, n_obs {sorted({r['n_obs'] for _, _, r in rows})}")
COLS = ("share", "entropy", "obs_k", "obs_v", "fut_k", "fut_v", "rel_l2_norm_action", "rel_l2_raw_action", "translation", "rot_err", "rot_change", "nan")
print("| condition | n | " + " | ".join(COLS) + " |\n|---|---|" + "---|" * len(COLS))
for n in ("real", "zero", "mean", "noise", "stale", "shuffle_perstep", "shuffle_coherent"):
    c = [r["conditions"][n] for _, _, r in rows if n in r["conditions"]]
    if c:
        print(f"| {n} | {len(c)} | " + " | ".join("—" if k not in c[0] else f"{np.mean([x[k] for x in c]):.3f}" for k in COLS) + " |")
s = [r["conditions"]["real"]["share"] for _, _, r in rows]
print("real observed share: mean", round(float(np.mean(s)), 4), "5-95%:", np.percentile(s, [5, 95]).round(4), "min/max", round(min(s), 4), round(max(s), 4))
for t in sorted({t for t, _, _ in rows}):
    print(t, round(float(np.mean([r["conditions"]["real"]["share"] for tt, _, r in rows if tt == t])), 4))
