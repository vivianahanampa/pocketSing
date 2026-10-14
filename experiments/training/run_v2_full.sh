#!/bin/bash
# v2: converge properly (early stopping decides, not the epoch cap) and take the
# best configuration to every corpus.
#
#   --epochs=6000  + patience 800  -> the run ends when it stops improving
#   fixed padding (masked_mean, now default) + --bucket_by_length=1
#   0.61M architecture EVERYWHERE: 3 layers, 4 heads, FFN 64, hidden 192
#     (so the MSASL100 / ASL-Citizen100 rows come out at the size the paper claims)
#   is_right_dominant kept per-corpus exactly as the paper had it.
set -u
PYTHON=/data/va0906/envs/signert_env/bin/python
SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split
LOGDIR=Results/v2_logs
mkdir -p "$LOGDIR"

run() {  # name gpu prefix nclasses is_right_dominant extra...
  local name=$1 gpu=$2 prefix=$3 ncls=$4 ird=$5; shift 5
  echo "[$(date +%H:%M:%S)] start $name  (gpu $gpu, $prefix, $ncls cls, ird=$ird) $*"
  WANDB_API_KEY="" CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" train.py \
    --experiment_name="$name" --model_name=signert --use_wandb=0 --draw_points=0 --resume=0 \
    --training_set_path="$SPLIT/${prefix}-Train.hdf5" \
    --validation_set_path="$SPLIT/${prefix}-Val.hdf5" \
    --testing_set_path="$SPLIT/${prefix}-Test.hdf5" \
    --num_classes="$ncls" --epochs=6000 --early_stopping_patience=800 \
    --hidden_dim=192 --num_heads=4 --num_layers_1=3 --dim_feedforward_encoder=64 \
    --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --seed=379 \
    --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 \
    --use_mixup=1 --is_right_dominant="$ird" "$@" > "$LOGDIR/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE  $name (exit $?)"
}

# --- best config on all five corpora (biggest corpus gets its own GPU first) ---
run v2_msasl100_bucket   0 MSASL100_96      100 1 --bucket_by_length=1 &
run v2_lsa64_bucket      1 LSA64_96          64 0 --bucket_by_length=1 &
run v2_aslcit100_bucket  2 ASLCitizen100_96 100 1 --bucket_by_length=1 &
run v2_wlasl100_bucket   3 WLASL100_96      100 1 --bucket_by_length=1 &
run v2_pucp_bucket       5 DGI_PUCP30_96     30 0 --bucket_by_length=1 &

# --- padding comparison, now run to convergence (cheap, share one GPU) ---
( run v2_pucp_legacy 4 DGI_PUCP30_96 30 0 --legacy_pad_pooling=1
  run v2_pucp_fixed  4 DGI_PUCP30_96 30 0 ) &

wait
echo "V2 ALL DONE"
