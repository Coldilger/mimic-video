"""Entry point of Experiment 2, mimic-video (vam_exp2_inference.py)."""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, "/home/3295540/mimic-video/eval/bridge/SimplerEnv")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from simpler_env.evaluation.argparse import get_args  # noqa: E402
from simpler_env.evaluation.maniskill2_evaluator import maniskill2_evaluator  # noqa: E402
from vam_exp2_inference import VAMExp2Inference  # noqa: E402

if __name__ == "__main__":
    args = get_args()
    os.environ["DISPLAY"] = ""
    model = VAMExp2Inference(args.vam_experiment_name, args.vam_video_model_path, args.vam_action_model_path,
                             args.vam_dataset_statistics_path, args.vam_img_horizon, args.vam_lowdim_horizon,
                             args.vam_stop_video_denoising_step, args.vam_num_execute_actions, out_dir=os.environ["EXP2_OUT"])
    success_arr = maniskill2_evaluator(model, args)
    model.close()
    print(" " * 10, "Average success", np.mean(success_arr))
