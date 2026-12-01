"""Experiments 6-7 (advisor's points 1 and 6) for mimic-video, closed loop.
Design as in F1-VLA's eval/bridge/experiment6_7_swap and LDA-1B's
eval/robocasa/experiment6_7_swap. README.md beside this file.

What is replaced. The action decoder reads one context of 19,200 tokens:
tokens 0-2399 are the 2 observed latent frames (5 input frames), tokens
2400-19199 the future positions. Replacing the whole context would remove
perception too (Experiment 1), so here ONLY the 16,800 future tokens are
replaced by those of a donor context; the observed tokens, proprio,
instruction and decoder seed stay the decision's own. Caveat: at stop=1 the
future positions carry mostly the processed observation, so a donor's future
tokens also carry the donor's perception (README).

SWAP:
    control            own future tokens fed back (must reproduce the own action)
    own:-d             own future tokens of this rollout's decision k-d
    own:+d             the future tokens the normal policy would have at
                       decision k+d (lookahead in an exact copy of the sim)
    bank:same_task     another episode of the same task, (e+1) mod 24, same k
    bank:other_task    another task on the same table, same episode id and k
    bank:other_scene   the other scene (sink <-> table), same episode id and k
    real:static        training-style context whose future is the current
                       frame repeated 56 times (a future with no future)
    real:0             training-style context of the TRUE next 56 frames
                       (lookahead with the normal policy, which keeps running past the
                       episode limit in the copy), i.e. the oracle
Donors that cannot exist (first decisions, end of the episode, bank shorter)
fall back to the nearest available and are flagged (`fallback`).

Executed: the action decoded from the swapped context. Seeds: video seed 0 and
decoder seed 0 everywhere (as deployed); floor = own context from video seed 1.
"""
from __future__ import annotations

import collections
import os
import pathlib
import sys
import time

import numpy as np
import torch
from einops import rearrange
from imaginaire.utils import misc

sys.path.insert(0, "/home/3295540/mimic-video/eval/bridge/SimplerEnv")
from simpler_env.policies.vam.video_action_model import VAMInference  # noqa: E402
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict  # noqa: E402

N_OBS = 2400   # observed tokens (2 latent frames)
N_FUT = 56     # future frames of the training construction
TASKS = ["PutCarrotOnPlateInScene-v0", "PutSpoonOnTableClothInScene-v0",
         "StackGreenCubeOnYellowCubeBakedTexInScene-v0", "PutEggplantInBasketScene-v0"]
OTHER_TASK = {TASKS[0]: TASKS[1], TASKS[1]: TASKS[2], TASKS[2]: TASKS[0]}
OTHER_SCENE = {TASKS[0]: TASKS[3], TASKS[1]: TASKS[3], TASKS[2]: TASKS[3], TASKS[3]: TASKS[0]}
CTRL = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"


def proprio(env):
    c = env.agent.controllers[CTRL]
    grip = (c.controllers["gripper"].qpos.mean() - 0.015) / (0.037 - 0.015)
    return c.controllers["arm"].ee_pose_at_base, grip


class EnvTap:
    """Evaluator environment, reset options, executed actions, and the exact
    lookahead copy (F1-VLA's EnvTap, experiment6_7_swap/f1_swap_inference.py):
    a fresh environment of the same episode that replays the executed actions."""

    def __init__(self):
        self.env = None
        self.build = None
        self.reset_options = None
        self.actions: list[np.ndarray] = []
        self._replay = None

    def wrap_builder(self, builder):
        def build(env_name, **kwargs):
            env = builder(env_name, **kwargs)
            self._close_replay()
            self.env, self.build = env, (builder, env_name, dict(kwargs))
            orig_reset, orig_step = env.reset, env.step

            def reset(*a, **kw):
                self.reset_options = kw.get("options")
                self.actions = []
                return orig_reset(*a, **kw)

            def step(action):
                self.actions.append(np.array(action, copy=True))
                return orig_step(action)

            env.reset, env.step = reset, step
            return env
        return build

    def _close_replay(self):
        if self._replay is not None:
            self._replay.close()
            self._replay = None

    def replay(self):
        self._close_replay()
        builder, name, kwargs = self.build
        self._replay = builder(name, **kwargs)
        env = self._replay
        obs, _ = env.reset(options=self.reset_options)
        for a in self.actions:
            obs, *_ = env.step(a)
        diff = float(np.abs(env.unwrapped.get_state() - self.env.unwrapped.get_state()).max())
        return env, obs, diff


class _Interceptor(torch.nn.Module):
    """The deployed pipeline's call site; delegates to VAMSwapInference.decide."""

    def __init__(self, base, owner):
        super().__init__()
        self.base, self._owner = base, owner

    def __call__(self, *args, **kw):
        return self._owner.decide(**kw)

    def __getattr__(self, n):
        try:
            return super().__getattr__(n)
        except AttributeError:
            return getattr(super().__getattr__("base"), n)


class VAMSwapInference(VAMInference):
    def __init__(self, *args, swap: str, task: str, tap: EnvTap, out_dir: str, bank_dir: str, bank_store: bool, **kwargs):
        kwargs["is_hil"] = False
        super().__init__(*args, **kwargs)
        self._base = self.model
        self.model = _Interceptor(self._base, self)
        self._swap = swap
        self._kind, _, self._arg = swap.partition(":")
        assert self._kind in ("control", "own", "bank", "real"), swap
        self._task, self._tap = task, tap
        self._out = pathlib.Path(out_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._bank_dir = pathlib.Path(bank_dir)
        self._bank_store = bank_store
        if bank_store:
            self._bank_dir.mkdir(parents=True, exist_ok=True)
        self._lookahead, self._la_calls, self._la_capture, self._la_tokens = False, 0, None, None
        self._episode = -1
        self._ep_id, self._recs, self._own_fut, self._clips = None, [], [], []
        self._v2w, self._w2a = self._base.video2world_pipeline, self._base.world2action_pipeline

    # ------------------------------------------------------------- contexts
    def _ctx(self, vid, prompt, seed):
        emb, sigma = self._v2w.generate_video(
            vid_input=vid, is_video_embedding=False, num_latent_conditional_frames=1 if vid.shape[2] == 1 else 2, prompt=prompt,
            prompt_embedding=None, negative_prompt="", guidance=0.0, num_sampling_step=35, seed=seed, use_cuda_graphs=False,
            return_context_at_step=self.stop_video_denoising_step, hidden_state_layer_idx=self._w2a.config.xattn_layer_idx)
        return emb.reshape(emb.shape[0], -1, emb.shape[-1]), sigma.unsqueeze(1)

    def _future_ctx(self, vid, fut, prompt, seed=0):
        """Training construction (video2world2action_gtvid.py): the observed clip
        followed by the given future, noised to the stop sigma."""
        batch = {"obs/workspace_rgb": vid, "action/workspace_rgb": torch.from_numpy(fut[None]).cuda().bfloat16(),
                 "obs/language_embedding": self._v2w.encode_prompt(prompt).to(self._v2w.torch_dtype),
                 "num_conditional_frames": self._v2w.tokenizer.get_latent_num_frames(vid.shape[2]), "is_preprocessed": True}
        video, cond = self._v2w.get_mimic_data_and_condition(batch)
        # the SAME start noise as the own context (generate_video: arch_invariant_rand(shape, seed)), so a
        # difference to it comes from the future's content, not from another noise draw
        eps = misc.arch_invariant_rand(tuple(video.size()), torch.float32, "cuda", seed).to(torch.bfloat16)
        self._v2w.scheduler.set_timesteps(35, device="cuda")
        sigma = self._v2w.scheduler.sigmas[self.stop_video_denoising_step].repeat(1).unsqueeze(1)
        pred = self._v2w.denoise(video + eps * rearrange(sigma, "b t -> b 1 t 1 1"), sigma, cond, use_cuda_graphs=False,
                                 return_only_hidden_states_up_to=self._w2a.config.xattn_layer_idx, return_decoded_video=False)
        emb = pred.hidden_states[self._w2a.config.xattn_layer_idx]
        return emb.reshape(1, -1, emb.shape[-1]), sigma

    def _dec(self, state, ctx, sigma):
        a = self._w2a(state_B_HO_O=state, crossattn_emb=ctx, context_timesteps_B_1=sigma, seed=0, use_cuda_graphs=False)
        nrm = self._w2a.normalizer.norms["action/lowdim_concat"]
        return a, nrm(a.float())[0, : self.num_execute_actions].cpu().numpy()

    @staticmethod
    def _rel(x, r):
        return float((x.float() - r.float()).norm() / (r.float().norm() + 1e-8))

    # ------------------------------------------------------------- decision
    def decide(self, input_vid, state_B_HO_O, prompt, num_sampling_step=35, stop_after_step=None, seed=0, use_cuda_graphs=False, **_):
        vid, state = input_vid.cuda().bfloat16(), state_B_HO_O.cuda().bfloat16()
        if self._lookahead:  # the normal policy inside a lookahead
            j, self._la_calls = self._la_calls, self._la_calls + 1
            ctx, sig = self._ctx(vid, prompt, 0)
            if self._la_capture is not None and j == self._la_capture:
                self._la_tokens = ctx[:, N_OBS:].clone()
            out, _ = self._dec(state, ctx, sig)
            return out
        t0 = time.time()
        k = len(self._recs)
        ctx, sig = self._ctx(vid, prompt, 0)
        ctx2, _ = self._ctx(vid, prompt, 1)
        own, own_n = self._dec(state, ctx, sig)
        own2, own2_n = self._dec(state, ctx2, sig)
        fut_own = ctx[:, N_OBS:].clone()
        diag_rel = None if getattr(self, "_diag_tok", None) is None else self._rel(self._diag_tok.to(fut_own), fut_own)
        self._diag_tok = None
        self._own_fut.append(fut_own.float().cpu())
        don, rec_don = self._donor(k, ctx, sig, vid, prompt)
        swapped = torch.cat([ctx[:, :N_OBS], don.to(ctx)], dim=1)
        out, out_n = self._dec(state, swapped, sig)
        if self._bank_store:
            self._clips.append({"vid": np.round((vid[0].float().cpu().numpy() / 2 + 0.5) * 255).clip(0, 255).astype(np.uint8),
                                "prompt": prompt})
        rec = {"k": k, "action_own": own_n, "action_own2": own2_n, "action_donor": out_n,
               "d_donor": float(np.linalg.norm(out_n - own_n, axis=-1).mean()),
               "d_floor": float(np.linalg.norm(own2_n - own_n, axis=-1).mean()),
               "fc_rel_donor": self._rel(don.cuda(), fut_own.cuda()), "fc_rel_seed": self._rel(ctx2[:, N_OBS:], fut_own.cuda()),
               "seconds": time.time() - t0, "diag_prev_lookahead_rel": diag_rel, **rec_don}
        self._recs.append(rec)
        return out

    def _donor(self, k, ctx, sig, vid, prompt):
        fut = ctx[:, N_OBS:]
        a, d0 = self._arg, {}
        if self._kind == "control":
            if os.environ.get("DIAG") == "1":  # lookahead exactness: its tokens must be the next decision's own tokens
                tok, diff = self._lookahead_run(capture=1, steps=self.num_execute_actions)
                self._diag_tok = None if tok is None else tok.float().cpu()
                return fut, {"fallback": 0, "lookahead_diff": diff, "diag_captured": int(tok is not None)}
            return fut, {"fallback": 0}
        if self._kind == "own" and a.startswith("-"):
            dk = k + int(a)
            fb = int(dk < 0)
            return self._own_fut[max(0, dk)].to(fut), {"fallback": fb, "donor_k": max(0, dk)}
        if self._kind == "own":
            d = int(a)
            tok, diff = self._lookahead_run(capture=d, steps=d * self.num_execute_actions)
            if tok is None:  # the episode ended before decision k+d
                return fut, {"fallback": 1, "lookahead_diff": diff}
            return tok.to(fut), {"fallback": 0, "lookahead_diff": diff}
        if self._kind == "bank":
            return self._bank_donor(k, fut)
        # real:static / real:0
        now = self._process_image(self._last_image)
        if a == "static":
            f = np.repeat(now, N_FUT, axis=1)
            ctx2, _ = self._future_ctx(vid, f, prompt)
            return ctx2[:, N_OBS:], {"fallback": 0}
        assert a == "0", a
        frames, diff, ended = self._lookahead_frames(N_FUT)
        idx = [min(i, len(frames) - 1) for i in range(N_FUT)]
        fut_vid = np.concatenate([self._process_image(frames[i]) for i in idx], axis=1)
        ctx2, _ = self._future_ctx(vid, fut_vid, prompt)
        return ctx2[:, N_OBS:], {"fallback": int(ended), "lookahead_diff": diff, "n_real_future": len(frames)}

    def _bank_donor(self, k, fut):
        e = self._ep_id if self._ep_id is not None else self._episode
        tag = {"same_task": self._task, "other_task": OTHER_TASK.get(self._task), "other_scene": OTHER_SCENE[self._task]}[self._arg]
        assert tag is not None, f"{self._swap} undefined for {self._task}"
        de = (e + 1) % 24 if self._arg == "same_task" else e
        p = self._bank_dir / tag / f"episode_{de:03d}.npz"
        fb = 0
        if not p.exists():  # only when an episode of the donor task is missing
            fb, p = 1, sorted((self._bank_dir / tag).glob("episode_*.npz"))[0]
        b = np.load(p, allow_pickle=True)
        if k >= len(b["vids"]):
            fb = 1
        i = min(k, len(b["vids"]) - 1)
        vid = torch.from_numpy((b["vids"][i].astype(np.float32) / 255 - 0.5) * 2)[None].cuda().bfloat16()
        ctx, _ = self._ctx(vid, str(b["prompts"][i]), 0)
        return ctx[:, N_OBS:], {"fallback": fb, "donor_task": tag, "donor_episode": int(p.stem.split("_")[1]), "donor_k": i}

    # ------------------------------------------------------------- lookahead
    def _snapshot(self):
        return {"hist": None if self._image_history is None else list(self._image_history),
                "low": None if self._lowdim_history is None else list(self._lowdim_history),
                "obs": list(self._obs_hist), "viz": list(self._viz_records), "ab": self.action_buffer, "abi": self.action_buffer_idx,
                "plan": self._plan_abs_Ts, "ltp": None if self._last_target_p is None else np.array(self._last_target_p, copy=True),
                "gs": self._global_step, "td": self.task_description}

    def _restore(self, s):
        self._image_history = None if s["hist"] is None else collections.deque(s["hist"], maxlen=self._image_horizon)
        self._lowdim_history = None if s["low"] is None else collections.deque(s["low"], maxlen=self._lowdim_horizon)
        self._obs_hist, self._viz_records = s["obs"], s["viz"]
        self.action_buffer, self.action_buffer_idx, self._plan_abs_Ts = s["ab"], s["abi"], s["plan"]
        self._last_target_p, self._global_step, self.task_description = s["ltp"], s["gs"], s["td"]

    def _start_lookahead(self):
        """Twin env in the main env's current state; the wrapper is rewound to
        before the current step so the policy redoes this decision in the twin."""
        full = self._snapshot()
        env, obs, diff = self._tap.replay()
        self._restore(self._pre)  # state before this step pushed its observation
        self.action_buffer, self.action_buffer_idx = None, 0
        self._lookahead, self._la_calls = True, 0
        return full, env, obs, diff

    def _end_lookahead(self, full):
        self._lookahead = False
        self._restore(full)

    def _lookahead_run(self, capture, steps):
        """Normal policy from the current decision; future tokens at lookahead
        decision `capture` (None if the episode ends first)."""
        full, env, obs, diff = self._start_lookahead()
        self._la_capture, self._la_tokens = capture, None
        img = get_image_from_maniskill2_obs_dict(env, obs)
        try:
            for j in range(steps + 1):
                ee, grip = proprio(env)
                a = VAMInference.step(self, img, self.task_description, ee, grip)
                if self._la_tokens is not None:
                    break
                # the episode limit is ignored: the simulation continues past it (the copy is never shown to
                # the main episode), so a donor at decision k+d exists even near the end
                obs, _, _done, _trunc, _ = env.step(np.concatenate([a["world_vector"], a["rot_axangle"], a["gripper"]]))
                img = get_image_from_maniskill2_obs_dict(env, obs)
        finally:
            tok, self._la_capture = self._la_tokens, None
            self._end_lookahead(full)
        return tok, diff

    def _lookahead_frames(self, n):
        """Normal policy from the current decision; frames t+1 .. t+n of the twin (shorter if the episode ends)."""
        full, env, obs, diff = self._start_lookahead()
        self._la_capture, self._la_tokens = None, None
        img, frames, ended = get_image_from_maniskill2_obs_dict(env, obs), [], False  # ended: kept for the record, never set
        try:
            while len(frames) < n:
                ee, grip = proprio(env)
                a = VAMInference.step(self, img, self.task_description, ee, grip)
                obs, _, _done, _trunc, _ = env.step(np.concatenate([a["world_vector"], a["rot_axangle"], a["gripper"]]))
                img = get_image_from_maniskill2_obs_dict(env, obs)
                frames.append(img.copy())
        finally:
            self._end_lookahead(full)
        return frames, diff, ended

    # ------------------------------------------------------------- wrapper
    def step(self, image, task_description, ee_pose_proprio, gripper_proprio):
        if not self._lookahead:
            self._last_image = image.copy()
            self._pre = self._snapshot()
        return super().step(image, task_description, ee_pose_proprio, gripper_proprio)

    def reset(self, task_description):
        if not self._lookahead:
            self._flush()
            self._episode += 1
            opts = self._tap.reset_options or {}
            self._ep_id = (opts.get("obj_init_options") or {}).get("episode_id")
        super().reset(task_description)

    def _flush(self):
        if self._recs:
            e = self._ep_id if self._ep_id is not None else self._episode
            np.savez_compressed(self._out / f"episode_{e:03d}.npz", records=np.array(self._recs, dtype=object))
            if self._bank_store:
                d = self._bank_dir / self._task
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"episode_{e:03d}.npz", vids=np.stack([c["vid"] for c in self._clips]),
                                    prompts=np.array([c["prompt"] for c in self._clips]))
            diffs = [r["lookahead_diff"] for r in self._recs if r.get("lookahead_diff") is not None]
            print(f"[swap] episode {e} decisions={len(self._recs)} d(donor,own)={np.mean([r['d_donor'] for r in self._recs]):.4f} "
                  f"floor={np.mean([r['d_floor'] for r in self._recs]):.4f} fallback={sum(r['fallback'] for r in self._recs)} "
                  f"lookahead_diff={max(diffs) if diffs else float('nan'):.2e} s/decision={np.mean([r['seconds'] for r in self._recs]):.1f}", flush=True)
        self._recs, self._own_fut, self._clips = [], [], []
        self._diag_tok = None  # the lookahead may run past the episode end: never compare across episodes

    def close(self):
        self._flush()
