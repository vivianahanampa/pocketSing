#!/bin/bash
# How much is the augmentation worth? PUCP-DGI305, signert, fixed padding code,
# seed 379, everything else identical to run_table6_ablation.sh.
# Reference condition = pf_pucp_fixed (full augmentation), already running.
set -u
PYTHON=/data/va0906/envs/signert_env/bin/python
SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split
LOGDIR=Results/padfix_logs
mkdir -p "$LOGDIR"
run() {
  local name=$1 gpu=$2; shift 2
  WANDB_API_KEY="" CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" train.py \
    --experiment_name="$name" --model_name=signert --use_wandb=0 --draw_points=0 --resume=0 \
    --training_set_path="$SPLIT/DGI_PUCP30_96-Train.hdf5" \
    --validation_set_path="$SPLIT/DGI_PUCP30_96-Val.hdf5" \
    --testing_set_path="$SPLIT/DGI_PUCP30_96-Test.hdf5" \
    --num_classes=30 --epochs=2000 --early_stopping_patience=800 \
    --hidden_dim=192 --num_heads=4 --num_layers_1=3 --dim_feedforward_encoder=64 \
    --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --seed=379 \
    --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 \
    --use_mixup=1 --is_right_dominant=0 "$@" > "$LOGDIR/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] finished $name"
}
run pf_aug_none     0 --train_augmentation=0 --use_mixup=0 &
run pf_aug_nomixup  0 --use_mixup=0 &
run pf_aug_nodrop   4 --use_region_drop=0 &
run pf_aug_spatial  5 --n_temporal_aug=0 &
run pf_aug_temporal 5 --n_spatial_aug=0 &
wait
echo "AUG ABLATION DONE"
