# PocketSign, version 7: PUCP-132 replaces PUCP-DGI305 (2026-09-29)

Base text: `simbig26_MMM_signERT-5/paper_final/pocketsign.tex`, edited sentence by sentence (40 edits, every one listed in `scripts/v7_edits_from_v5.py`); wording and structure otherwise unchanged. Build: `pdflatex; bibtex; pdflatex; pdflatex` (12 pages).

Decisions (Viviana, 2026-09-29):
- PUCP-132 and LSA64 are the corpora the paper defends; WLASL100, MSASL100, ASL-Citizen100, the WLASL figure and the whole gate
  section (ASL-LEX test, CANDY/PAINT figure) stay exactly as in version 5.
- PUCP-132 replaces PUCP-DGI305 everywhere, including the ablations.
- Short description of PUCP-132 (not detailed); no per-source results; the Iconic signers 5/13/20/25 issue is not mentioned.
- The lab's dictionary model (SignERT-132) is not in the paper.
- Uni-Sign on PUCP-132 uses its 20-epoch fine-tune (stated in the appendix).
- Peruvian vs Uni-Sign is described as in version 5: within seed variation, not a ranking (paired test p = 0.75).
- Only the Table 4 seeds (380/381) were added as runs; the gate row and the ablations are single-seed (379) on PUCP-132.
  Consequently the PUCP-DGI305 gate controls (shared-vector gate, parameter-matched no-gate) were removed; the WLASL100 ones stay.

## Final numbers used
| Place | Value | Source |
|---|---|---|
| Table 3, PUCP-132 | PocketSign 81.91 (per-class 80.98); Uni-Sign 80.64 (per-class 77.26); other rules 80.64-81.38 | `paper_132_signal/pucp_132/` |
| Table 2 | PUCP-132 4,048 / 939 / 940, 132 signs | `Pocket-sign/Data/combined132_uni96` |
| Appendix, paired test | 47 vs 43 clips, +0.43, bootstrap -1.6 to +2.3, McNemar p = 0.75 | `paper_132_signal/pucp_132/paired_test/paired_test.json` |
| Appendix, timing | 6,000-epoch budget 3.8 h on PUCP-132 | run `combined132_pocketsign_96` |

## Still training (red `[..]` in the PDF; all macros in one block at the top of `pocketsign.tex`)
| Macro(s) | Run(s) |
|---|---|
| `\PSpoterT/F \PSiltT/F \PGcnT/F \PPocketT/F \PLead \PLeadCount \PStability \PLeadHolds \PSeedsSix \PSeedSpan` | `p132_base_{spoter,silt,gcn_bert}` (+`_s380/_s381`), `combined132_pocketsign_96` + `p132_pocket6k_s380/s381` |
| `\PTmp .. \PTclsD \PGateCount \PGateNoHelp` | `p132_t6_{meanpool,meanpool_gate,cls,cls_gate}` |
| `\PAug*` | `p132_aug_*`, full recipe = `p132_t6_cls_gate` |
| `\PKpDrop \PKpMean \PSeedMean` | `p132_kp54_s379-381` vs `p132_seed_s379-381` |

`README_v7_draft1.md` and `pocketsign.tex.v7_draft1_rewrite.bak` are the first, rewritten draft (superseded).

## Uni-Sign notation (Viviana, 2026-09-29)
- `\UniCSL` = Uni-Sign\textsubscript{CSL}: pretrained on 1,985 h of Chinese (CSL-News), the only Uni-Sign pretraining whose weights are
  released (Hugging Face ZechengLi19/Uni-Sign: csl_stage1/2 + fine-tuned WLASL/CSL-Daily/How2Sign/OpenASL; no YouTube-ASL stage weights).
  Used for Table 3, Section 5.1, latency and the appendix (the model we fine-tuned).
- `\UniASL` = Uni-Sign\textsubscript{ASL}: its published WLASL100/MSASL100 rows in Table 4 and the text about them; pretrained on YouTube-ASL
  (Uni-Sign paper: "we utilize CSL-News and YouTube-ASL as pre-training datasets for CSL and ASL, respectively").
- Bold sentence in the Table 3 caption; Section 5.1 now says Uni-Sign is the only pretrained system in Table 1 whose code and weights allow
  retraining on a new corpus, and that only the Chinese-pretrained weights are released.
- Introduction corrected: the 92.2% on WLASL100 comes from ASL (YouTube-ASL) pretraining, not from the 1,985 h of Chinese.
- Generic mentions of the system (Table 1, related work, keypoint extractor, limitations, Figure 3 parameter counts) stay "Uni-Sign".
- Figure 3 (WLASL100 accuracy vs size) drawn at 0.53\textwidth instead of 0.6 so Table 4 and Figure 3 fit on one float page.

## Filled 2026-09-30 00:05 (all single runs, seed 379; no red placeholders left)
| Place | Value | Run |
|---|---|---|
| Table 4, PUCP-132 | GCN-BERT* 72.02/86.60, SPOTER* 72.77/84.57, SiLT* 74.79/85.32, PocketSign 81.91/89.04; lead 7.12 over SiLT* | p132_base_*, combined132_pocketsign_96 |
| Table 6, PUCP-132 | mean pooling 75.43 -> 81.60 (+6.17); CLS 80.00 -> 82.66 (+2.66); gate still helps in six of eight settings | p132_t6_* |
| Augmentation (Sec. 3.4, appendix) | full 82.66; none 73.72 (-8.94); no temporal 79.89 (-2.77); no spatial 78.09 (-4.57); no mixup 82.13; no region dropout 80.96 (-1.70) | p132_aug_*, p132_t6_cls_gate |
| Face removal | 54 keypoints 80.11 vs 82.23 with 96 (-2.12) | p132_kp54_s379, p132_seed_s379 |
Meaning change vs version 5: on PUCP-132 the loss without augmentation is driven more by the spatial transforms than by the
temporal ones (version 5, PUCP-DGI305: mostly temporal). Seeds 380/381 (Table 4 mean +- std) still running; not in the paper.

## Coherence pass (Viviana, 2026-09-30)
Applied: Sec. 5.1 no longer repeats "only Uni-Sign can be retrained" (kept v5 sentence, trimmed mine; dropped the later "Uni-Sign is not the
only pretrained model..." sentence); Sec. 3.4 states the 2,000-epoch budget before "the same ablation"; appendix sentence on horizontal
flipping (only PUCP-132 and LSA64); Table 6 caption and appendix say the gate sweeps and augmentation ablation use batches not grouped by
length (hence 82.66 vs 82.23); 621,252 parameters for PUCP-132; related work "the one we fine-tune in this paper".
Decided, runs in progress:
- Seeds: PUCP-132 Table 4 becomes mean +- std over seeds 379-381 and "within seed variation" is backed by PocketSign's seed spread.
- Uni-Sign on PUCP-132 retrained for 2,000 epochs (Pocket-sign/scripts/run_unisign_combined132_2000ep.sh, GPU 0, ~8 days, ends ~Oct 8)
  so the 80-epoch moving-average rule applies as written; Table 3's 80.64 (20-epoch run) is provisional until then.
- Flip off everywhere: every PUCP-132 and LSA64 result rerun with is_right_dominant=1 (the ASL corpora's setting: no flip + random
  non-dominant-hand drop), 37 runs in Pocket-sign/scripts/jobs_flipoff.txt (queue run_queue_flipoff.sh, logs final-code/Results/fo_logs).
  When they finish: replace all PUCP-132/LSA64 numbers, remove the flip clause in Sec. 3.1 and the appendix flip sentence.
  The flip-on PUCP-132 runs (p132_*) are kept but superseded.

## Flip-off results filled (2026-09-30 13:40; all numbers in results_v7_flipoff.json)
Every PUCP-132 and LSA64 number now comes from the fo_* runs (is_right_dominant=1 on every corpus); flip mentions removed.
| Place | Value |
|---|---|
| Table 3 | LSA64 PocketSign 98.75 vs Uni-Sign 97.50 (+1.25); PUCP-132 80.74 vs 80.64 (+0.10, Uni-Sign provisional until the 2,000-epoch run); per-class 98.75/97.50, 80.66/77.26 |
| Table 4, PUCP-132 (mean +- std, seeds 379-381) | GCN-BERT* 70.2+-1.2 / 84.6, SiLT* 74.3+-0.5 / 84.6, SPOTER* 75.0+-2.3 / 84.4, PocketSign 81.1+-0.3 / 86.9; lead 6.02, every PocketSign seed above every baseline seed |
| Table 4, LSA64 | SPOTER* 96.88/99.38, GCN-BERT* 97.50/100.00, PocketSign 98.75/100.00 (lead 1.25) |
| Seeds | PUCP-132 80.74, 81.17, 81.28; LSA64 98.75, 97.81, 98.75, 99.69 |
| Paired tests | LSA64 7 vs 0, +2.19, CI +0.6..+3.8, p = 0.016; PUCP-132 41 vs 48, -0.74, CI -2.8..+1.2, p = 0.53 |
| Table 6 | PUCP-132 75.53 -> 79.47 (+3.94), 80.53 -> 80.74 (+0.21); LSA64 98.75 -> 99.38 (+0.63), 100.00 -> 100.00 (+-0.00); gate helps in seven of eight |
| Augmentation (ref. 80.74) | none 73.72 (-7.02); no temporal 78.30 (-2.44); no spatial 79.47 (-1.27); no mixup 80.43; no region dropout 79.57 (-1.17); v5 sentence "driven mostly by the temporal transforms" restored |
| Face removal | 54 keypoints 78.79 vs 96 keypoints 80.60, three-seed means (-1.81) |
Sentences changed with Viviana's approval: gate "seven of eight" + "The one setting where it does not help is LSA64 with the CLS token";
LSA64 margin "is four clips, and PocketSign's lowest seed stays one clip above it"; stability "the most stable model ... 0.53 ... 4.47 and 2.34".
Region dropout description kept as "plus region dropout" (Viviana).

## Uni-Sign 2,000-epoch run: early stopping (Viviana, 2026-09-30)
Stopped by PocketSign's own rule (Appendix A): when the 80-epoch moving average of validation accuracy has not improved for 800 epochs.
Watcher: Pocket-sign/scripts/unisign_early_stop.py (detached; writes Results/unisign_combined132_2000ep/early_stop.json with the readout
under every checkpoint rule). At epoch 258 (2026-09-30 23:30): paper rule -> epoch 207, test top-1 83.09 (per-class 81.04); single-epoch
min dev loss -> 82.98; best dev accuracy -> 82.23; earliest possible stop epoch 1,054 (~3 days). Uni-Sign is now ABOVE PocketSign (80.74):
the Peruvian "level / within seed variation" sentences must be revisited with Viviana when the run stops.

## Harvy's v8 merged (2026-10-02)
Harvy's `../../simbig26_MMM_signERT-8.pdf` was edited from the Sep 29 draft (`pocketsign.tex.pre_fill2.bak`), so it had stale numbers.
His wording edits were applied to this tex on top of the current numbers (39 sentence-level replacements, `scripts/v7_merge_harvy_v8.py`;
backup `pocketsign.tex.pre_harvy_merge.bak` / `pocketsign.pdf.pre_harvy_merge.bak`). Where his sentence also changed a claim, the v7 claim was kept.
Not taken (Viviana): "cannot be loaded in the browser" (4 places), dropping the PUCP-132 paired test / "within seed variation",
"weight for each of the 96 keypoints" (gate has 192), his older main.bib. Taken: removal of the "A reader may object" intro paragraph.
Also not taken, open: LSA64 in Table 3/4 as the mean of four runs (in v7 the mean equals seed 379, 98.75).
Abstract trimmed to 199 words (merged text was 207; his v8 was 209). Still 12 pages, no undefined references.

## VISAPP revision TODO applied (2026-10-09)
Phases 0-4 of the revision TODO; every edit, mismatch and decision is in `CHANGES.md`. Still 12 pages, abstract 196 words,
42,937 characters excl. whitespace. New run: SiLT* on LSA64 (flip off) 99.38, so PocketSign now leads on two of five corpora.
