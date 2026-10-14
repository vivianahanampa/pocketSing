#!/bin/bash
# Uni-Sign seeds for Table 3 (Viviana, 2026-10-11: "3 seeds x 2 corpora"): the paper's recipe (pose only, CSL stage-1 init, AdamW
# lr 3e-4, batch 8, cosine over a 2,000-epoch schedule) stopped after epoch 200, saving the paper-rule checkpoint (rule_checkpoint.pth)
# for per-clip predictions / McNemar. Seed 42 is Uni-Sign's default, i.e. the seed of the paper's original runs.
# usage: bash scripts/run_unisign_seed.sh <lsa64|pucp132> <seed> <gpu>
set -e; C=$1; S=$2; G=$3
case $C in lsa64) D=unisign_lsa64;; pucp132) D=unisign_combined132;; *) echo "corpus?"; exit 1;; esac
cd "$(dirname "$0")/../unisign"; E=/data/mauricio/conda/.conda/envs/Uni-Sign/bin; export PATH=$E:$PATH
OUT=../Results/unisign_seeds/${C}_s${S}; mkdir -p $OUT
POCKETSIGN_UNISIGN_DATA=/home/va0906/SignBer/Pocket-sign/Data/$D POCKETSIGN_STOP_EPOCH=200 \
$E/python -m deepspeed.launcher.runner --include localhost:$G --master_port 296$G$((S % 10)) fine_tuning.py --batch-size 8 \
  --gradient-accumulation-steps 1 --epochs 2000 --opt AdamW --lr 3e-4 --dataset WLASL --task ISLR --seed $S \
  --finetune /data/mauricio/UniSign/csl_stage1_weight.pth --output_dir $OUT
