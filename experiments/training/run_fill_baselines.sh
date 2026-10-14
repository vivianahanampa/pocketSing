#!/bin/bash
# Fill the missing * baselines of Table 4 (Viviana, 2026-10-11: "All 8 runs"): SPOTER*/SiLT*/GCN-BERT*/Pose-TGCN* on MSASL100 with
# the WLASL100 baseline recipe (run_wlasl_baselines.sh), and Pose-TGCN* on PUCP-132 (seeds 379-381) and LSA64 (379) with the
# flip-off baseline recipe (Pocket-sign/scripts/jobs_flipoff.txt). Logs: Results/fill_logs/. usage: bash run_fill_baselines.sh
set -u; PY=/data/va0906/envs/signert_env/bin/python; SPLIT=/data/cristian/paper_2025/SL_ConnectingPoints/split
P132=/home/va0906/SignBer/Pocket-sign/Data/combined132_uni96; LOG=Results/fill_logs; mkdir -p $LOG
COMMON="--use_wandb=0 --draw_points=0 --resume=0 --epochs=6000 --early_stopping_patience=800 --hidden_dim=192 --num_heads=4 --num_layers_1=3 --num_layers_2=3 --dim_feedforward_encoder=64 --dim_feedforward_decoder=64 --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 --use_mixup=1 --is_right_dominant=1"
run() { # name model gpu train val test classes seed
  echo "[$(date '+%F %T')] start $1 gpu=$3" >> $LOG/launcher.log
  WANDB_API_KEY="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=$3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY train.py --experiment_name=$1 --model_name=$2 --training_set_path=$4 --validation_set_path=$5 --testing_set_path=$6 \
    --num_classes=$7 --seed=$8 $COMMON > $LOG/$1.log 2>&1
  echo "[$(date '+%F %T')] DONE $1 (exit $?)" >> $LOG/launcher.log; }
M="$SPLIT/MSASL100_96-Train.hdf5 $SPLIT/MSASL100_96-Val.hdf5 $SPLIT/MSASL100_96-Test.hdf5 100 379"
run b_msasl100_spoter spoter 1 $M & run b_msasl100_silt silt 2 $M & run b_msasl100_gcn_bert gcn_bert 3 $M & run b_msasl100_pose_tgcn pose_tgcn 4 $M &
(run fo_p132_base_pose_tgcn_s379 pose_tgcn 5 $P132/combined132-96-Train.hdf5 $P132/combined132-96-Val.hdf5 $P132/combined132-96-Test.hdf5 132 379;
 run fo_p132_base_pose_tgcn_s381 pose_tgcn 5 $P132/combined132-96-Train.hdf5 $P132/combined132-96-Val.hdf5 $P132/combined132-96-Test.hdf5 132 381) &
(run fo_p132_base_pose_tgcn_s380 pose_tgcn 0 $P132/combined132-96-Train.hdf5 $P132/combined132-96-Val.hdf5 $P132/combined132-96-Test.hdf5 132 380;
 run fo_lsa64_base_pose_tgcn_s379 pose_tgcn 0 $SPLIT/LSA64_96-Train.hdf5 $SPLIT/LSA64_96-Val.hdf5 $SPLIT/LSA64_96-Test.hdf5 64 379) &
wait; echo "[$(date '+%F %T')] FILL BASELINES DONE" >> $LOG/launcher.log
