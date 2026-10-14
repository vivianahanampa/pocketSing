#!/bin/bash
# usage: bash scripts/unisign_eval.sh <data_dir> <checkpoint.pth> <out_dir> [gpu]   (writes test_tmp_pres.txt / test_tmp_refs.txt in out_dir)
cd "$(dirname "$0")/../unisign"; E=/data/mauricio/conda/.conda/envs/Uni-Sign/bin; export PATH=$E:$PATH; mkdir -p "$3"
POCKETSIGN_UNISIGN_DATA="$1" $E/python -m deepspeed.launcher.runner --include localhost:${4:-0} --master_port 2957${4:-0} fine_tuning.py \
  --batch-size 8 --dataset WLASL --task ISLR --finetune "$2" --eval --output_dir "$3"
