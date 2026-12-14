#!/bin/bash
#SBATCH --job-name=mimic_probe_fix
#SBATCH --partition=medium_gpunew
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/mimic-video/eval/bridge/experiment4_probing/probe_fixed-%j.out
# Test of the ridge-probe intercept flaw (README, 2026-12-14) for mimic-video.
# Re-extracts the finetuned feature set (40 episodes x 10 samples, horizon 5;
# lost in the October scratch purge) with extract_features.py, recovers the
# current pose (recover_current_pose.py), then runs the original probe
# (compare_targets.py; recorded: current pose -251%) and the fixed ones
# (probe_fixed.py) on the same data.
set -u
ulimit -t unlimited
DIR=/home/3295540/mimic-video/eval/bridge/experiment4_probing
PY=/home/3295540/mimic-video/model/.venv/bin/python3
export HF_HOME=/mnt/beegfsnew/scratch/3295540/hf_cache
export TOKENIZERS_PARALLELISM=false
export DISPLAY=""
LIB_DIR="/mnt/beegfsnew/scratch/3295540/local_libs"
mkdir -p "$LIB_DIR"; cd "$LIB_DIR"
if [ ! -f "usr/lib/x86_64-linux-gnu/libvulkan.so.1" ]; then
    wget -qO libvulkan.deb http://ftp.debian.org/debian/pool/main/v/vulkan-loader/libvulkan1_1.3.239.0-1_amd64.deb
    ar x libvulkan.deb; tar -xf data.tar.xz
fi
export LD_LIBRARY_PATH="$LIB_DIR/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
cd "$DIR"
"$PY" extract_features.py --variant finetuned --out features_finetuned.npz --n-episodes 40 --samples-per-episode 10 --horizon 5 || exit 1
"$PY" recover_current_pose.py --features features_finetuned.npz --out current_pose.npz || exit 1
echo; echo "############ original probe ############"
"$PY" compare_targets.py --features features_finetuned.npz --current-pose current_pose.npz
echo; echo "############ fixed probes ############"
"$PY" probe_fixed.py --features features_finetuned.npz --current-pose current_pose.npz --json-out probe_fixed_40x10.json
echo "PROBE_FIX_EXIT=$?"
