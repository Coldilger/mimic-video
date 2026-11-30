"""Share of the action decoder's cross-attention that goes to the observed vs
the future positions of the context, on simulator rollouts (advisor point 2;
same question as F1-VLA's und / history / forecast shares; the 16-clip
open-loop measurement is future_removal_test.py).

Reuses sanity_pipeline.SanityPipeline unchanged: a normal stop=1 baseline
rollout in which, at every replan, the decoder is re-run eagerly on the same
state and seed under every context condition. Here the entropy hook also sums
the attention weights over the observed tokens (first 2400 = 2 latent frames
when the input clip has 5 frames; 1200 = 1 latent frame when it has 1) and
over the rest. Averaged over batch, heads, query tokens; one value per decoder
block x denoising step. Output: records_shares/<TASK>/episode_XXX.json; nothing
in records/ (entropy records, mean pool) is touched.

Run via attention_shares.slurm; summarise with summarize_shares.py.
"""

import json
import math
import os
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/3295540/mimic-video/eval/bridge/SimplerEnv")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import sanity_pipeline as SP  # noqa: E402

N_TOK_PER_LATENT_FRAME = 30 * 40


class ShareHook(SP._CrossAttnEntropyHook):
    """Adds the observed-token share; entropies exactly as in the parent."""

    def __init__(self, blocks):
        super().__init__(blocks)
        self.shares = []
        self.n_obs = 2 * N_TOK_PER_LATENT_FRAME
        self.n_blocks = len(blocks)
        self.is_real, self.real_kv, self.kv_diff = True, [], {}

    def _hook(self, module, args, kwargs):
        if not self.enabled:
            return
        x = args[0] if len(args) > 0 else kwargs["x"]
        context = args[1] if len(args) > 1 else kwargs.get("context")
        q, k, _ = module.compute_qkv(x, context)
        p = (torch.einsum("bshd,bnhd->bhsn", q.float(), k.float()) / math.sqrt(module.head_dim)).softmax(dim=-1)
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
        self.entropies.append(float(ent.mean() / math.log(k.shape[1])))
        self.shares.append(float(p[..., : self.n_obs].sum(-1).mean()))
        # keys / values of this block, first denoising step only (the context is
        # fixed over steps): relative L2 change vs the real condition, observed
        # and future positions separately -- F1's "gen_rel_diff_to_real"
        b = len(self.shares) - 1
        if b < self.n_blocks:
            _, k, v = module.compute_qkv(x, context)
            if self.is_real:
                self.real_kv.append((k.clone(), v.clone()))
            else:
                for nm, t, r in (("k", k, self.real_kv[b][0]), ("v", v, self.real_kv[b][1])):
                    for part, sl in (("obs", slice(0, self.n_obs)), ("fut", slice(self.n_obs, None))):
                        d = (t[0, sl].float() - r[0, sl].float()).norm() / (r[0, sl].float().norm() + 1e-8)
                        self.kv_diff.setdefault(f"{part}_{nm}", []).append(float(d))


SP._CrossAttnEntropyHook = ShareHook


class SharePipeline(SP.SanityPipeline):
    def _decode(self, state, emb, sigma, seed, use_cuda_graphs, record_attention):
        self._hook.shares = []
        self._hook.kv_diff = {}
        self._hook.is_real = record_attention and len(self._mass_log) == 0  # CONDITIONS[0] == "real"
        if self._hook.is_real:
            self._hook.real_kv = []
        out, ent = super()._decode(state, emb, sigma, seed, use_cuda_graphs, record_attention)
        if record_attention:
            self._mass_log.append(list(self._hook.shares))
            self._kv_log.append({k: float(np.mean(v)) for k, v in self._hook.kv_diff.items()})
        return out, ent

    @torch.no_grad()
    def __call__(self, input_vid, *a, **k):
        T = input_vid.shape[2]
        self._hook.n_obs = (1 if T == 1 else 2) * N_TOK_PER_LATENT_FRAME
        self._mass_log, self._kv_log = [], []
        out = super().__call__(input_vid, *a, **k)
        rec = self.records[-1]
        assert len(self._mass_log) == len(rec["conditions"])
        for c, s in zip(rec["conditions"].values(), self._mass_log):
            c["obs_share_per_call"] = s  # len = blocks x denoising steps
        # actions in the model's normalised space, as in F1's internals (raw
        # actions mix metres, 6D rotation columns and gripper)
        nrm = self.world2action_pipeline.normalizer.norms["action/lowdim_concat"]
        na = {n: nrm(torch.from_numpy(c["action"])[None].cuda().float())[0].float().cpu().numpy()
              for n, c in rec["conditions"].items()}
        ref = na["real"]
        for (n, c), kv in zip(rec["conditions"].items(), self._kv_log):
            c["kv_diff"] = kv
            c["rel_l2_norm_action"] = float(np.linalg.norm(na[n] - ref) / (np.linalg.norm(ref) + 1e-8))
            a = c["action"]
            c["translation"] = float(np.linalg.norm(a[:, :3], axis=-1).mean())
            c["rot_err"] = float((np.abs(np.linalg.norm(a[:, 3:6], axis=-1) - 1).mean()
                                  + np.abs(np.linalg.norm(a[:, 6:9], axis=-1) - 1).mean()) / 2)
            c["rot_change"] = float(np.linalg.norm(a[:, 3:9] - rec["conditions"]["real"]["action"][:, 3:9], axis=-1).mean())
            c["rel_l2_raw_action"] = float(c["l2_to_real"] / (np.linalg.norm(rec["conditions"]["real"]["action"]) + 1e-8))
        self._hook.real_kv = []
        rec["T"], rec["n_obs"] = int(T), int(self._hook.n_obs)
        rec["n_tokens"] = int(self._last_n_tokens())
        return out

    def _last_n_tokens(self):
        return self._stale.shape[1]


import vam_sanity_inference as V  # noqa: E402  (after the patch; it imports SanityPipeline by name)

V.SanityPipeline = SharePipeline
from simpler_env.evaluation.argparse import get_args  # noqa: E402
from simpler_env.evaluation.maniskill2_evaluator import maniskill2_evaluator  # noqa: E402


class VAMShareInference(V.VAMSanityInference):
    def _flush(self) -> None:
        if self._episode_counter < 0 or not self.model.records:
            return
        rows = [{"k": i, "T": r["T"], "n_obs": r["n_obs"], "n_tokens": r["n_tokens"],
                 "conditions": {n: {"share": float(np.mean(c["obs_share_per_call"])), "calls": len(c["obs_share_per_call"]),
                                    "entropy": float(np.mean(c["attn_entropy_per_block"])), "nan": c["action_nan"], **c["kv_diff"],
                                    **{m: c[m] for m in ("rel_l2_norm_action", "rel_l2_raw_action", "translation", "rot_err", "rot_change")}} for n, c in r["conditions"].items()},
                 "per_block_real": r["conditions"]["real"]["obs_share_per_call"]} for i, r in enumerate(self.model.records)]
        path = self._out_dir / f"episode_{self._episode_counter:03d}.json"
        path.write_text(json.dumps({"task": self.task_description, "rows": rows}))
        self.model.records = []

    def close(self) -> None:
        self._flush()


if __name__ == "__main__":
    args = get_args()
    os.environ["DISPLAY"] = ""
    model = VAMShareInference(
        args.vam_experiment_name, args.vam_video_model_path, args.vam_action_model_path,
        args.vam_dataset_statistics_path, args.vam_img_horizon, args.vam_lowdim_horizon,
        args.vam_stop_video_denoising_step, args.vam_num_execute_actions, out_dir=os.environ["SHARES_OUT_DIR"])
    success_arr = maniskill2_evaluator(model, args)
    model.close()
    print(" " * 10, "Average success", np.mean(success_arr))
