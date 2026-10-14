#!/bin/bash
# Uni-Sign on PUCP-132 with the 2,000-epoch protocol of the paper's LSA64 / PUCP-DGI305 runs (run_unisign_dgi30.sh), so the
# paper's checkpoint rule (minimum 80-epoch moving average of dev loss, read from log.txt) applies as written (Viviana, 2026-09-30).
# Identical to run_unisign_combined132.sh except --epochs 2000 and the output directory. ~5.3 min/epoch on one A100 -> ~7.4 days.
cd "$(dirname "$0")/../unisign"; E=/data/mauricio/conda/.conda/envs/Uni-Sign/bin; export PATH=$E:$PATH
export POCKETSIGN_UNISIGN_DATA=/home/va0906/SignBer/Pocket-sign/Data/unisign_combined132
$E/python -m deepspeed.launcher.runner --include localhost:${1:-0} --master_port 2959${1:-0} fine_tuning.py --batch-size 8 --gradient-accumulation-steps 1 \
  --epochs 2000 --opt AdamW --lr 3e-4 --dataset WLASL --task ISLR \
  --finetune /data/mauricio/UniSign/csl_stage1_weight.pth --output_dir ../Results/unisign_combined132_2000ep
