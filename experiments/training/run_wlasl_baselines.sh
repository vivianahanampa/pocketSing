#!/bin/bash
# Retrain WLASL100's pretraining-free baselines on OUR 96-keypoint front end,
# converting Table 3's least-controlled block into a controlled one.
#
# Identical treatment for all five: same splits, same HRNet-96 input, same
# augmentation, same schedule, seed 379, early stopping decides.
# No bucketing: gcn_bert/pose_tgcn use the fixed 50-frame collate path where it
# is a no-op, so leaving it off keeps every row treated the same.
# is_right_dominant=1 -> flip disabled, as the paper does for WLASL.
#
# b_signert is the in-harness reference for these four (NOT the paper's 83.72,
# which came from a different codebase).
set -u
PYTHON=/data/va0906/envs/signert_env/bin/python
SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split
LOGDIR=Results/wlasl_baseline_logs
mkdir -p "$LOGDIR"

run() {
  local model=$1 gpu=$2
  local name="b_wlasl100_${model}"
  echo "[$(date +%H:%M:%S)] start $name on gpu $gpu"
  WANDB_API_KEY="" CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PYTHON" train.py \
    --experiment_name="$name" --model_name="$model" --use_wandb=0 --draw_points=0 --resume=0 \
    --training_set_path="$SPLIT/WLASL100_96-Train.hdf5" \
    --validation_set_path="$SPLIT/WLASL100_96-Val.hdf5" \
    --testing_set_path="$SPLIT/WLASL100_96-Test.hdf5" \
    --num_classes=100 --epochs=6000 --early_stopping_patience=800 \
    --hidden_dim=192 --num_heads=4 --num_layers_1=3 --num_layers_2=3 \
    --dim_feedforward_encoder=64 --dim_feedforward_decoder=64 \
    --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --seed=379 \
    --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 \
    --use_mixup=1 --is_right_dominant=1 > "$LOGDIR/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE $name (exit $?)"
}

run spoter    0 &
run silt      1 &
run gcn_bert  2 &
run pose_tgcn 3 &
run signert   4 &
wait
echo "WLASL100 BASELINES DONE"
