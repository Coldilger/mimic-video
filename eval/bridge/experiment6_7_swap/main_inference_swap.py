"""Entry point of Experiments 6-7, mimic-video (vam_swap_inference.py). Environment: SWAP, TASK, SWAP_OUT, BANK_DIR, BANK_STORE."""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, "/home/3295540/mimic-video/eval/bridge/SimplerEnv")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import simpler_env.evaluation.maniskill2_evaluator as ev  # noqa: E402
from simpler_env.evaluation.argparse import get_args  # noqa: E402
from vam_swap_inference import EnvTap, VAMSwapInference  # noqa: E402

if __name__ == "__main__":
    args = get_args()
    os.environ["DISPLAY"] = ""
    tap = EnvTap()
    ev.build_maniskill2_env = tap.wrap_builder(ev.build_maniskill2_env)
    model = VAMSwapInference(
        args.vam_experiment_name, args.vam_video_model_path, args.vam_action_model_path, args.vam_dataset_statistics_path,
        args.vam_img_horizon, args.vam_lowdim_horizon, args.vam_stop_video_denoising_step, args.vam_num_execute_actions,
        swap=os.environ["SWAP"], task=os.environ["TASK"], tap=tap, out_dir=os.environ["SWAP_OUT"],
        bank_dir=os.environ["BANK_DIR"], bank_store=os.environ.get("BANK_STORE", "0") == "1")
    success_arr = ev.maniskill2_evaluator(model, args)
    model.close()
    print(" " * 10, "Average success", np.mean(success_arr))
