#!/bin/bash
# ASL-Citizen100 spoter s379 (Viviana, 2026-10-15: "rerun silt and spoter on asl-citizen too"; checks Cristian's W&B rows).
# Identical settings to run_fill_baselines.sh (same recipe as the other spoter rows).
set -u; PY=/data/va0906/envs/signert_env/bin/python; SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split; LOG=Results/fill_logs
COMMON="--use_wandb=0 --draw_points=0 --resume=0 --epochs=6000 --early_stopping_patience=800 --hidden_dim=192 --num_heads=4 --num_layers_1=3 --num_layers_2=3 --dim_feedforward_encoder=64 --dim_feedforward_decoder=64 --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 --use_mixup=1 --is_right_dominant=1"
N=b_aslcit100_spoter_s379
echo "[$(date '+%F %T')] start $N gpu=0" >> $LOG/launcher.log
WANDB_API_KEY="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY train.py --experiment_name=$N --model_name=spoter --training_set_path=$SPLIT/ASLCitizen100_96-Train.hdf5 --validation_set_path=$SPLIT/ASLCitizen100_96-Val.hdf5 \
  --testing_set_path=$SPLIT/ASLCitizen100_96-Test.hdf5 --num_classes=100 --seed=379 $COMMON > $LOG/$N.log 2>&1
echo "[$(date '+%F %T')] DONE $N (exit $?)" >> $LOG/launcher.log
