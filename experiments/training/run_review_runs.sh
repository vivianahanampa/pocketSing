#!/bin/bash
# Reviewer-requested runs (Viviana, 2026-10-12: "queue all 14"). Each copies the command of the run it repeats; only the seed
# (or, for no-gate, the model) changes. Logs: final-code/Results/rev_logs/. GPU 0 is left to the running Uni-Sign seed-42 job.
#   WLASL100 PocketSign seeds 380/381      = v2_wlasl100_bucket (run_v2_full.sh) + --seed
#   WLASL100 baselines x seeds 380/381     = b_wlasl100_<model> (run_wlasl_baselines.sh) + --seed
#   No-gate PocketSign (cls_only_pos)      = v2_wlasl100_bucket / fo_p132_pocket_s379 with --model_name=cls_only_pos (seed 379)
#   Uni-Sign, published 20-epoch recipe    = run_unisign_seed.sh with --epochs 20 and no stop epoch (seed 42, Uni-Sign's default);
#                                            Uni-Sign's own code saves best_checkpoint.pth (best validation accuracy)
set -u
FC=/home/va0906/SignBer/final-code; PS=/home/va0906/SignBer/Pocket-sign
PY=/data/va0906/envs/signert_env/bin/python; SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split
LOG=$FC/Results/rev_logs; mkdir -p $LOG
note() { echo "[$(date '+%F %T')] $*" >> $LOG/launcher.log; }
W="--training_set_path=$SPLIT/WLASL100_96-Train.hdf5 --validation_set_path=$SPLIT/WLASL100_96-Val.hdf5 --testing_set_path=$SPLIT/WLASL100_96-Test.hdf5 --num_classes=100"
POCKET="--use_wandb=0 --draw_points=0 --resume=0 --epochs=6000 --early_stopping_patience=800 --hidden_dim=192 --num_heads=4 --num_layers_1=3 --dim_feedforward_encoder=64 --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 --use_mixup=1 --is_right_dominant=1 --bucket_by_length=1"
BASE="--use_wandb=0 --draw_points=0 --resume=0 --epochs=6000 --early_stopping_patience=800 --hidden_dim=192 --num_heads=4 --num_layers_1=3 --num_layers_2=3 --dim_feedforward_encoder=64 --dim_feedforward_decoder=64 --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 --use_mixup=1 --is_right_dominant=1"

fc() { # name gpu model seed flags  -- run in final-code (where the WLASL100 paper runs were trained)
  local n=$1 g=$2 m=$3 s=$4; shift 4; note "start $n gpu=$g"
  (cd $FC && WANDB_API_KEY="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY train.py --experiment_name=$n --model_name=$m $W --seed=$s "$@" > $LOG/$n.log 2>&1); note "DONE $n (exit $?)"; }
uni() { # corpus gpu
  local c=$1 g=$2 d; case $c in lsa64) d=unisign_lsa64;; pucp132) d=unisign_combined132;; esac; note "start unisign20_${c}_s42 gpu=$g"
  (cd $PS/unisign && E=/data/mauricio/conda/.conda/envs/Uni-Sign/bin && PATH=$E:$PATH && OUT=../Results/unisign_20ep/${c}_s42 && mkdir -p $OUT && \
   POCKETSIGN_UNISIGN_DATA=$PS/Data/$d $E/python -m deepspeed.launcher.runner --include localhost:$g --master_port 2971$g fine_tuning.py \
     --batch-size 8 --gradient-accumulation-steps 1 --epochs 20 --opt AdamW --lr 3e-4 --dataset WLASL --task ISLR --seed 42 \
     --finetune /data/mauricio/UniSign/csl_stage1_weight.pth --output_dir $OUT > $LOG/unisign20_${c}_s42.log 2>&1); note "DONE unisign20_${c}_s42 (exit $?)"; }

# GPU 1
uni lsa64 1 &
fc v2_wlasl100_bucket_s380 1 signert 380 $POCKET &
fc v2_wlasl100_bucket_nogate 1 cls_only_pos 379 $POCKET &
fc b_wlasl100_spoter_s380 1 spoter 380 $BASE &
fc b_wlasl100_silt_s380 1 silt 380 $BASE &
# GPU 2
uni pucp132 2 &
fc v2_wlasl100_bucket_s381 2 signert 381 $POCKET &
(note "start fo_p132_nogate_s379 gpu=2"; cd $PS && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/train_paper_recipe.sh fo_p132_nogate_s379 2 \
   Data/combined132_uni96 combined132-96 132 1 --seed=379 --model_name=cls_only_pos > $LOG/fo_p132_nogate_s379.launch 2>&1; note "DONE fo_p132_nogate_s379") &
fc b_wlasl100_spoter_s381 2 spoter 381 $BASE &
fc b_wlasl100_silt_s381 2 silt 381 $BASE &
# GPUs 3-5 (each already holds one fill-baseline run)
fc b_wlasl100_gcn_bert_s380 3 gcn_bert 380 $BASE &
fc b_wlasl100_gcn_bert_s381 3 gcn_bert 381 $BASE &
fc b_wlasl100_pose_tgcn_s380 4 pose_tgcn 380 $BASE &
fc b_wlasl100_pose_tgcn_s381 5 pose_tgcn 381 $BASE &
wait; note "REVIEW RUNS DONE"
