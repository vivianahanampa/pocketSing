# PocketSign, version 7: PUCP-132 + LSA64 only (2026-09-29)

Base: `simbig26_MMM_signERT-5/paper_final` (latest build, 2026-09-28). Build: `pdflatex; bibtex; pdflatex; pdflatex` (12 pages).
All ASL corpora (WLASL100, MSASL100, ASL-Citizen100) and PUCP-DGI305-30 were removed; the Peruvian corpus is now PUCP-132.

## What changed
- Abstract, introduction, contributions, conclusions and limitations rewritten for two corpora.
- New related-work paragraph on Peruvian/Argentinian recognition; new Section 4 describing both corpora (Table 2 per source).
- Table 3 (Uni-Sign transfer) and Table 4 (accuracy) on PUCP-132 and LSA64; Table 4 adds the lab's deployed SignERT dictionary model.
- New analysis "Where PUCP-132 is hard": per-source (Iconic 87.50 vs PUCP-DGI305 50.00) and per-signer (signer 5 = 17%).
- Gate figure redrawn on PUCP-132 (`figures/gate_values_pucp132.png`, script `figures/make_v7_gate_figures.py`).
- Removed: WLASL100 accuracy-vs-size figure, CANDY/PAINT skeleton figure and the ASL-LEX handedness AUC (all ASL);
  the PUCP-132 skeleton was also drawn (`figures/skeleton_pucp132.png`) but not used: the resting left hand's low-confidence
  keypoints scatter outside the body and make the panel misleading.
- Parameters: 621,252 for 132 signs (0.62M, 2.49 MB); 608,128 for LSA64. Latency numbers unchanged (100-sign head).

## Numbers and sources
| Place | Value | Source |
|---|---|---|
| PocketSign PUCP-132 | 81.91 / 89.04, per-class 80.98 (ep 5,495 of 5,959) | `Pocket-sign/Results/checkpoints/combined132_pocketsign_96`; copy in `paper_132_signal/pucp_132/` |
| Uni-Sign PUCP-132 | 80.64 (min val loss, ep 14), per-class 77.26; best-val-acc/last 81.38 (ep 19) | `paper_132_signal/pucp_132/unisign_pose_log.txt` (20-epoch fine-tune) |
| PocketSign-133 PUCP-132 | 80.11 | `final-code/Results/checkpoints/combined132_pocketsign_133` |
| SignERT dictionary model | 82.13 / 88.51, per-class 81.74 | W&B `sign-language-processing/improvingISLR` run `signert_132G_33` (h9b3jk0e) |
| Per-source / per-signer | Iconic 87.50, DGI 50.00; signer 5 17%, others 95-100%; 89.64 without signer 5 | `paper_132_signal/pucp_132/cross_corpus/` |
| Gate region weights | right hand 0.38, body 0.27, left hand 0.20, face 0.14; std across signs 0.071/0.012/0.086/0.014 | measured with the PUCP-132 checkpoint on the 940 test clips |
| LSA64 (all) | unchanged from version 5 | see `simbig26_MMM_signERT-5/paper_final/README.md` |

## Still training (red `[..]` in the PDF; macros at the top of `pocketsign.tex`)
From the queue `Pocket-sign/scripts/jobs_p132.txt` (results in `final-code/Results/checkpoints/p132_*`), expected tonight:
`\PSpoterT/F, \PSiltT/F, \PGcnT/F, \PLead` (Table 4), `\PSeedRange, \PSeedMean` (Table 3, appendix), `\PTmp.. \PTclsD` (Table 5),
`\PAug*` (appendix), `\PKpMean` (face removal). Three `% TODO(fill ...)` comments mark the sentences to finish with them.

## Decisions for Viviana / the PI (marked `% TODO` in the source)
1. Signers 5, 13, 20, 25 of the Iconic recording: their videos do not show the labelled sign. PUCP-132 keeps them (signer 5 =
   100 of 940 test clips, every model fails there). Keep as is (current text) or correct/remove them and rerun everything.
2. Confirm the description of the Iconic recording (purpose, conditions) and add its citation.
3. Handedness annotation of the 132 signs by LSP linguists would restore the quantitative gate test (AUC) for Peruvian.
4. Uni-Sign on PUCP-132 used its 20-epoch recipe (LSA64: 2,000 epochs). A 2,000-epoch run on PUCP-132 would take ~5-6 days.
