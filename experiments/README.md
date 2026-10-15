# Experiments: the scripts behind each number in the paper

These are the **exact scripts that produced the paper's results**, copied unchanged for provenance.
They contain paths on the lab server (`/data/...`, `/home/...`) and lab-specific GPU queues, so they will not run
elsewhere as they are. To train on your machine, use `scripts/train_pocketsign.sh` and `scripts/train_baseline.sh`,
which use the same settings.

Run names in the scripts match the folders in `Results/checkpoints/` on the lab server.

| Paper result | Script(s) | Run names |
|---|---|---|
| Table 4, PocketSign on WLASL100, MSASL100, ASL-Citizen100 | `training/run_v2_full.sh`; WLASL100 seeds 380/381 in `training/run_review_runs.sh` | `v2_wlasl100_bucket`, `v2_wlasl100_bucket_s380/_s381`, `v2_msasl100_bucket`, `v2_aslcit100_bucket` |
| Table 4, PocketSign on PUCP-132 (3 seeds) and LSA64 (4 seeds) | `training/train_paper_recipe.sh`, queued by `training/run_queue_flipoff.sh` + `training/jobs_flipoff.txt` | `fo_p132_pocket_s379-381`, `fo_lsa64_pocket_s379-382` |
| Table 4, retrained baselines (rows with *); `jobs_p132*.txt` are earlier PUCP-132 runs | `training/run_wlasl_baselines.sh`, `training/run_fill_baselines.sh`, `training/run_review_runs.sh`, `training/run_aslcit100_pose_tgcn_gpu0.sh`, `training/run_lsa64_pose_tgcn_gpu1.sh`, PUCP-132 seeds in `training/jobs_flipoff.txt` | `b_wlasl100_<model>[_s380/_s381]`, `b_msasl100_<model>`, `b_aslcit100_pose_tgcn_s379`, `fo_p132_base_<model>_s379-381`, `fo_lsa64_base_<model>_s379`. The ASL-Citizen100 SPOTER\*, SiLT\* and GCN-BERT\* rows are earlier lab runs in the W&B project `sign-language-processing/improvingISLR` (runs `mvytxjkz`, `4iyiw777`, `ra9hhf6w`; same recipe, seed 379) |
| ASL-Citizen100 checks (in progress, not yet in the paper): GCN-BERT\*, SiLT\*, SPOTER\* rerun in our pipeline; PocketSign and GCN-BERT\* with flip on (`--is_right_dominant=0`) | `training/run_aslcit100_gcn_bert_gpu0.sh`, `training/run_aslcit100_silt.sh`, `training/run_aslcit100_spoter.sh`, `training/run_aslcit100_flip_gpu0.sh` | `b_aslcit100_gcn_bert_s379`, `b_aslcit100_silt_s379`, `b_aslcit100_spoter_s379`, `v2_aslcit100_bucket_flip`, `b_aslcit100_gcn_bert_flip_s379` |
| Table 4 summaries (mean +- std) | `training/collect_review_runs.py` | |
| Table 3, Uni-Sign fine-tuned on LSA64 and PUCP-132 | `unisign/run_unisign_combined132_2000ep.sh`, `unisign/run_unisign_seed.sh` (with the patch), `unisign/unisign_eval.sh` | |
| Table 3, paired tests (McNemar, bootstrap CI) | `unisign/dump_pocketsign_preds.py`, `unisign/paired_unisign.py`, `unisign/table3_stats.py` | |
| Table 5, server GPU/CPU timings and MMACs | `latency/measure_latency.py`, `latency/bench.py`, `latency/retime_v7.py` (also exports the ONNX models), `latency/retime_unisign_v7.py`, `latency/compute_flops.py` | |
| Table 5, browser (WebAssembly) timings | `latency/wasm/` (ONNX Runtime Web; `npm install`, then open the HTML pages); Uni-Sign ONNX export in `latency/unisign_onnx/` | |
| Table 5, laptop and desktop timings | `latency/laptop/time_laptop.py` (see its README); bundle built by `latency/make_laptop_bench.py` | |
| Table 6, gate ablation; augmentation ablation | `training/run_table6_ablation.sh`, `training/collect_table6.py`, `training/run_aug_ablation.sh` | |
| Section 5.4.1, controls: shared-vector gate and gate parameters moved to the feed-forward layers | `training/run_queue.sh` + `training/jobs_v5.txt` | `v5_ctl_wlasl100_staticgate`, `v5_ctl_wlasl100_nogate_ffn128` |
| Section 5.4.1, no-gate in the Table 4 configuration | `training/run_review_runs.sh` (`--model_name=cls_only_pos`) | `v2_wlasl100_bucket_nogate`, `fo_p132_nogate_s379` |
| Section 5.4.2, handedness AUC against ASL-LEX | `handedness/asllex_check.py`, `handedness/asllex_citizen100.py`, `handedness/probe_handedness.py` (needs the ASL-LEX 2.0 sign data CSV, downloaded separately) | |
| PUCP-132 corpus: RTMPose keypoints and HDF5 / Uni-Sign formats | `pucp132_data/` | |
| Figures | `figures/` | |

## Training environment

Python 3.9, PyTorch 2.2.1 (CUDA 12.1), h5py 3.11.0, numpy 1.26.4 (`requirements.txt`), one NVIDIA A100 per run.
Uni-Sign ran in its own environment from its repository's `requirements.txt`.
