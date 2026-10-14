#!/bin/bash
# Table 6 (tab:ablation_systematic) extended to PUCP-DGI305 and LSA64.
#
# Reproduces the same progressive ablation already reported for WLASL100 and
# MSASL100: 6 variants x 2 datasets = 12 runs.
#
#   Mean-pooling branch          CLS branch (SignERT)
#     encoder_only                 cls_only
#     encoder_only_pos             cls_only_pos
#     encoder_only_pos_attmap      signert
#
# Hyperparameters follow sec/4_results.tex "Experimental Setup": the light
# configuration used for the small datasets (3 layers, 4 heads, 64-dim FFN,
# 192 hidden), TSx3-Mixup augmentation, 2000 epochs, seed 379.
#
# is_right_dominant=0 here: the paper disables horizontal flip only for WLASL
# ("we did not apply spatial flip augmentation ... as most samples are
# right-hand dominant"), so PUCP-DGI305 and LSA64 keep flip enabled.
#
# Usage:  ./run_table6_ablation.sh [gpu_list] [dataset_filter]
#   e.g.  ./run_table6_ablation.sh "1 2 3 5"
#         ./run_table6_ablation.sh "1 2 3" pucp
#
# RESUME=0 forces the runs to start from scratch instead of picking up an
# existing checkpoint.

set -u

PYTHON=/data/va0906/envs/signert_env/bin/python
SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split
LOGDIR=Results/table6_logs
GPUS=${1:-"1 2 3 5"}
DS_FILTER=${2:-""}
RESUME=${RESUME:-1}

mkdir -p "$LOGDIR"

MODELS=(encoder_only encoder_only_pos encoder_only_pos_attmap cls_only cls_only_pos signert)

# dataset_key|hdf5_prefix|num_classes
DATASETS=(
  "pucp|DGI_PUCP30_96|30"
  "lsa64|LSA64_96|64"
)

# Build the full job list
JOBS=()
for ds in "${DATASETS[@]}"; do
  IFS='|' read -r key prefix ncls <<< "$ds"
  if [ -n "$DS_FILTER" ] && [ "$key" != "$DS_FILTER" ]; then continue; fi
  for m in "${MODELS[@]}"; do
    JOBS+=("$key|$prefix|$ncls|$m")
  done
done

run_job() {
  local job=$1 gpu=$2
  IFS='|' read -r key prefix ncls model <<< "$job"
  local name="t6_${key}_${model}"

  echo "[$(date +%H:%M:%S)] GPU $gpu  ->  $name"

  WANDB_API_KEY="" CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" train.py \
    --experiment_name="$name" \
    --model_name="$model" \
    --use_wandb=0 \
    --draw_points=0 \
    --resume="$RESUME" \
    --training_set_path="$SPLIT/${prefix}-Train.hdf5" \
    --validation_set_path="$SPLIT/${prefix}-Val.hdf5" \
    --testing_set_path="$SPLIT/${prefix}-Test.hdf5" \
    --num_classes="$ncls" \
    --epochs=2000 \
    --early_stopping_patience=800 \
    --hidden_dim=192 \
    --num_heads=4 \
    --num_layers_1=3 \
    --dim_feedforward_encoder=64 \
    --lr=0.001 \
    --weight_decay=0.001 \
    --label_smoothing=0.2 \
    --batch_size=64 \
    --seed=379 \
    --optimizer=adamw \
    --train_augmentation=1 \
    --n_spatial_aug=3 \
    --n_temporal_aug=3 \
    --use_mixup=1 \
    --is_right_dominant=0 \
    > "$LOGDIR/${name}.log" 2>&1

  echo "[$(date +%H:%M:%S)] done ($?) $name"
}

# Simple GPU-slot scheduler: keep one job per GPU in flight.
read -ra GPU_ARR <<< "$GPUS"
NSLOTS=${#GPU_ARR[@]}
declare -A SLOT_PID

idx=0
while [ $idx -lt ${#JOBS[@]} ] || [ ${#SLOT_PID[@]} -gt 0 ]; do
  # fill free slots
  for gpu in "${GPU_ARR[@]}"; do
    if [ $idx -ge ${#JOBS[@]} ]; then break; fi
    if [ -z "${SLOT_PID[$gpu]:-}" ]; then
      run_job "${JOBS[$idx]}" "$gpu" &
      SLOT_PID[$gpu]=$!
      idx=$((idx + 1))
    fi
  done
  # reap finished slots
  sleep 10
  for gpu in "${GPU_ARR[@]}"; do
    pid=${SLOT_PID[$gpu]:-}
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null
      unset 'SLOT_PID[$gpu]'
    fi
  done
done

echo "All 12 Table 6 runs finished."
