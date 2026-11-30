"""Experiment 2, same protocol for the three models (2026-12-01); mimic-video.
Replaces the live oracle probe (main_inference_live_oracle.py: one task, other
instance, successful episodes only).

The unchanged deployed VAMInference drives the robot (stop=1). Every decision's
inputs (5-frame clip, proprio, instruction) and its action are kept; when the
episode ends, the real future frames are known and the same state and decoder
seed are decoded under:
    own         the model's own context (video seed 0) -- the reference; must
                reproduce the executed chunk
    own2        own context with video seed 1: forecast floor
    noise2      own context with decoder seed 1: action-noise floor
    oracle      context built from the REAL future video noised to the stop=1
                sigma, the training construction (56 future frames, as
                video2world2action_gtvid.py); past the episode end the last
                frame repeats (n_real_future = number of real frames)
    static      same construction, future = the current frame repeated
    oracle_oth  same construction, future of the previous episode at the same
                decision index
Actions are stored in the model's normalised space (first num_execute_actions
steps x 10 dims) and raw; nothing is executed.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch
from einops import rearrange
from imaginaire.utils import misc

sys.path.insert(0, "/home/3295540/mimic-video/eval/bridge/SimplerEnv")
from simpler_env.policies.vam.video_action_model import VAMInference  # noqa: E402

N_FUT = 56


class _Recorder(torch.nn.Module):
    """Calls the deployed pipeline unchanged and keeps the call's inputs and output."""

    def __init__(self, base):
        super().__init__()
        self.base, self.calls = base, []

    def __call__(self, *args, **kw):
        out = self.base(*args, **kw)
        self.calls.append({"vid": kw["input_vid"].detach().float().cpu(), "state": kw["state_B_HO_O"].detach().float().cpu(),
                           "prompt": kw["prompt"], "out": out.detach().float().cpu(), "t": None})
        return out

    def __getattr__(self, n):
        try:
            return super().__getattr__(n)
        except AttributeError:
            return getattr(super().__getattr__("base"), n)


class VAMExp2Inference(VAMInference):
    def __init__(self, *args, out_dir: str, **kwargs):
        kwargs["is_hil"] = False
        super().__init__(*args, **kwargs)
        self._rec = _Recorder(self.model)
        self.model = self._rec
        self._out = pathlib.Path(out_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._frames, self._episode, self._decs, self._prev_fut = [], -1, [], []

    def step(self, image, task_description, ee_pose_proprio, gripper_proprio):
        n0 = len(self._rec.calls)
        self._frames.append(image.copy())
        out = super().step(image, task_description, ee_pose_proprio, gripper_proprio)
        if len(self._rec.calls) > n0:
            c = self._rec.calls[-1]
            c["t"] = len(self._frames) - 1
            c["k"] = len(self._decs)
            c["lowdim"] = np.stack(self._lowdim_history, axis=0)
            self._decs.append(c)
        return out

    # --- contexts ---
    def _context(self, c, seed):
        v2w = self._rec.base.video2world_pipeline
        w2a = self._rec.base.world2action_pipeline
        vid = c["vid"].cuda().bfloat16()
        emb, sigma = v2w.generate_video(
            vid_input=vid, is_video_embedding=False, num_latent_conditional_frames=1 if vid.shape[2] == 1 else 2,
            prompt=c["prompt"], prompt_embedding=None, negative_prompt="", guidance=0.0, num_sampling_step=35, seed=seed,
            use_cuda_graphs=False, return_context_at_step=self.stop_video_denoising_step, hidden_state_layer_idx=w2a.config.xattn_layer_idx)
        return emb.reshape(emb.shape[0], -1, emb.shape[-1]), sigma.unsqueeze(1)

    def _future_context(self, c, fut, seed=0):
        """Training construction: real video = the 5 observed frames + future, noised to sigma(stop)."""
        v2w = self._rec.base.video2world_pipeline
        w2a = self._rec.base.world2action_pipeline
        vid = c["vid"].cuda().bfloat16()
        batch = {"obs/workspace_rgb": vid, "action/workspace_rgb": torch.from_numpy(fut[None]).cuda().bfloat16(),
                 "obs/language_embedding": v2w.encode_prompt(c["prompt"]).to(v2w.torch_dtype),
                 "num_conditional_frames": v2w.tokenizer.get_latent_num_frames(vid.shape[2]), "is_preprocessed": True}
        video, cond = v2w.get_mimic_data_and_condition(batch)
        # the SAME start noise as the own context (generate_video: arch_invariant_rand(shape, seed)), so a
        # difference to it comes from the future's content, not from another noise draw
        eps = misc.arch_invariant_rand(tuple(video.size()), torch.float32, "cuda", seed).to(torch.bfloat16)
        v2w.scheduler.set_timesteps(35, device="cuda")
        sigma = v2w.scheduler.sigmas[self.stop_video_denoising_step].repeat(1).unsqueeze(1)
        pred = v2w.denoise(video + eps * rearrange(sigma, "b t -> b 1 t 1 1"), sigma, cond, use_cuda_graphs=False,
                           return_only_hidden_states_up_to=w2a.config.xattn_layer_idx, return_decoded_video=False)
        emb = pred.hidden_states[w2a.config.xattn_layer_idx]
        return emb.reshape(1, -1, emb.shape[-1]), sigma

    def _decode(self, c, ctx, sigma, seed=0):
        w2a = self._rec.base.world2action_pipeline
        a = w2a(state_B_HO_O=c["state"].cuda().bfloat16(), crossattn_emb=ctx, context_timesteps_B_1=sigma, seed=seed, use_cuda_graphs=False)
        nrm = self._rec.base.world2action_pipeline.normalizer.norms["action/lowdim_concat"]
        a = a.float()
        return nrm(a)[0].float().cpu().numpy(), a[0].cpu().numpy()

    def _future_clip(self, frames, t):
        n = len(frames)
        idx = [min(t + 1 + j, n - 1) for j in range(N_FUT)]
        return np.concatenate([self._process_image(frames[i]) for i in idx], axis=1), int(min(N_FUT, n - 1 - t))

    @torch.no_grad()
    def _evaluate(self):
        rows, futs = [], []
        ex = self.num_execute_actions
        for c in self._decs:
            fut, n_real = self._future_clip(self._frames, c["t"])
            static = np.repeat(self._process_image(self._frames[c["t"]]), N_FUT, axis=1)
            futs.append(fut)
            own, sig = self._context(c, 0)
            norm, raw = {}, {}
            def put(name, ctx, s, seed=0):
                n, r = self._decode(c, ctx, s, seed)
                norm[name], raw[name] = n[:ex], r[:ex]
            put("own", own, sig)
            rec = {"k": c["k"], "t": c["t"], "n_real_future": n_real, "executed_raw": c["out"][0, :ex].numpy(),
                   "own_vs_executed_max": float(np.abs(raw["own"] - c["out"][0, :ex].numpy()).max())}
            put("noise2", own, sig, seed=1)
            o2, s2 = self._context(c, 1)
            put("own2", o2, s2)
            octx, osig = self._future_context(c, fut)
            put("oracle", octx, osig)
            sctx, ssig = self._future_context(c, static)
            put("static", sctx, ssig)
            if c["k"] < len(self._prev_fut):
                octx, osig = self._future_context(c, self._prev_fut[c["k"]])
                put("oracle_oth", octx, osig)
            rec["norm"], rec["raw"] = norm, raw
            rows.append(rec)
        self._prev_fut = futs
        if rows:
            np.savez_compressed(self._out / f"episode_{self._episode:03d}.npz", records=np.array(rows, dtype=object))
            print(f"[exp2] episode {self._episode} decisions={len(rows)} own_vs_executed_max={max(r['own_vs_executed_max'] for r in rows):.4f} "
                  f"full_future={sum(r['n_real_future'] == N_FUT for r in rows)}", flush=True)

    def reset(self, task_description):
        self._flush_episode()
        super().reset(task_description)
        self._episode += 1

    def _flush_episode(self):
        if self._decs:
            self._evaluate()
        self._frames, self._decs, self._rec.calls = [], [], []

    def close(self):
        self._flush_episode()
