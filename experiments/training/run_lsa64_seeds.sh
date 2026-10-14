#!/usr/bin/env bash
# Three extra seeds of the paper's LSA64 recipe. Identical to v2_lsa64_bucket in
# run_v2_full.sh (the run behind Table 4's 99.69); only --seed differs.
# All three on GPU 0 in parallel, as agreed on 2026-09-13.
set -u
cd /home/va0906/SignBer/final-code
PYTHON=/data/va0906/envs/signert_env/bin/python
SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split
LOGDIR=Results/lsa64_seed_logs
mkdir -p "$LOGDIR"
run() {  # name seed
  local name=$1
  local seed=$2
  echo "[$(date +%H:%M:%S)] start $name (gpu 0, seed $seed)"
  WANDB_API_KEY="" CUDA_VISIBLE_DEVICES=0 "$PYTHON" train.py \
    --experiment_name="$name" --model_name=signert --use_wandb=0 --draw_points=0 --resume=0 \
    --training_set_path="$SPLIT/LSA64_96-Train.hdf5" \
    --validation_set_path="$SPLIT/LSA64_96-Val.hdf5" \
    --testing_set_path="$SPLIT/LSA64_96-Test.hdf5" \
    --num_classes=64 --epochs=6000 --early_stopping_patience=800 \
    --hidden_dim=192 --num_heads=4 --num_layers_1=3 --dim_feedforward_encoder=64 \
    --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --seed="$seed" \
    --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 \
    --use_mixup=1 --is_right_dominant=0 --bucket_by_length=1 > "$LOGDIR/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE  $name (exit $?)"
}
run ls64_s380 380 &
run ls64_s381 381 &
run ls64_s382 382 &
wait
echo "LSA64 SEEDS ALL DONE"
