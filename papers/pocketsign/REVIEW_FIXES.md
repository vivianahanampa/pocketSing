# Version 5: fixes for the mock review (started 2026-09-27 21:00)

## Runs in progress (final-code/run_queue.sh, jobs_v5.txt, logs Results/v5_logs/)
- PocketSign PUCP-30 seeds 380/381 (Table 4 recipe) -> mean +- std with 379.
- Baselines SPOTER/SiLT/GCN-BERT seeds 380/381 on PUCP-30 and LSA64; baselines on WLASL100 and MSASL100 (seed 379, same harness).
- Table 6 gate sweeps seeds 380/381 on PUCP-30 and LSA64 (2,000 epochs).
- Gate controls (2,000 epochs) on PUCP-30, LSA64, WLASL100: shared-vector gate (--gate_mode=static, 527,646 params) and
  parameter-matched no-gate (cls_only_pos, FFN 128, 601,374 params vs 601,566 for PocketSign at 30 classes).
- Augmentation ablation seeds 380/381 on PUCP-30 (none / no mixup / spatial only / temporal only).
- jobs_v5b.txt (run after): baseline learning-rate sweep on PUCP-30 (3e-4, 3e-3).

## Numbers already available
- Paired tests, same test clips, PocketSign vs Uni-Sign's saved checkpoint (best validation accuracy):
  LSA64: 99.69 vs 96.56, +3.12 [+1.2, +5.3], 11 vs 1 discordant clips, McNemar p = 0.006.
  PUCP-30: 72.90 vs 81.31, -8.41 [-16.8, -0.9], 5 vs 14 discordant, p = 0.064. (Under the shared rule Uni-Sign is 74.77; that epoch's checkpoint is not saved.)
- Handedness AUC, raw-input baselines (per-sign mean over test clips, ASL-LEX labels from idea_1/figures/asllex_*.csv):
  WLASL100 (86 signs): left-hand coordinate variance 0.47, left-hand motion 0.40, left/(left+right) motion share 0.46, left-hand detection rate 0.76; gate 0.89.
  ASL-Citizen100 (35 labelled): variance 0.40, motion 0.78, share 0.71, detection rate 0.99; gate 0.91.
- LSA64 split: signers 001-008 train, 009 validation, 010 test.
- PUCP-30: 8-31 training clips per sign (2-7 test), 3-69 frames per clip (mean 15). Other corpora: mean/max frames WLASL100 64/203, MSASL100 92/232, ASL-Citizen100 85/505, LSA64 90/201. No temporal subsampling; clips enter at full length (minimum 5 frames).
- 96 keypoints: body = nose, eyes, ears, shoulders, elbows, wrists, chest midpoint (12); hands 21+21 (COCO-WholeBody order);
  face 42 = 68-point layout indices 17-26 (eyebrows), 36-47 (eyes), 48-67 (mouth).
- 615,076 params x 4 bytes = 2.46 MB (2.35 MiB).
- Related work to add (verified): Jiang et al. 2021 SAM-SLR / SL-GCN (CVPRW, arXiv 2103.08833); Song et al. 2017 STA-LSTM (AAAI, ojs.aaai.org/index.php/AAAI/article/view/11212); Shi et al. 2019 2s-AGCN (CVPR, arXiv 1805.07694).

## Facts still needed from Viviana
- PUCP-DGI305: how the 30-sign isolated set was built (why 30 of 305, how many signers, is the split signer-independent, is it public / what will be released).
- Browser test: which browser, memory limit, whether fp16/quantised export was tried.
- Where the WebAssembly latency was measured (server or laptop).
