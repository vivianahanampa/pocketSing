#!/bin/bash
# LSA64 Pose-TGCN* s379 moved off the GPU0 queue of run_fill_baselines.sh to idle GPU 1 (Viviana, 2026-10-12: "yes").
# Identical settings to run_fill_baselines.sh; the queued copy was removed by killing that queue's subshell (s380 keeps running).
set -u; PY=/data/va0906/envs/signert_env/bin/python; SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split; LOG=Results/fill_logs
COMMON="--use_wandb=0 --draw_points=0 --resume=0 --epochs=6000 --early_stopping_patience=800 --hidden_dim=192 --num_heads=4 --num_layers_1=3 --num_layers_2=3 --dim_feedforward_encoder=64 --dim_feedforward_decoder=64 --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 --use_mixup=1 --is_right_dominant=1"
N=fo_lsa64_base_pose_tgcn_s379
echo "[$(date '+%F %T')] start $N gpu=1 (moved from GPU0 queue)" >> $LOG/launcher.log
WANDB_API_KEY="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY train.py --experiment_name=$N --model_name=pose_tgcn --training_set_path=$SPLIT/LSA64_96-Train.hdf5 --validation_set_path=$SPLIT/LSA64_96-Val.hdf5 \
  --testing_set_path=$SPLIT/LSA64_96-Test.hdf5 --num_classes=64 --seed=379 $COMMON > $LOG/$N.log 2>&1
echo "[$(date '+%F %T')] DONE $N (exit $?)" >> $LOG/launcher.log
