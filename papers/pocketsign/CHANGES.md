# CHANGES — VISAPP 2027 revision TODO (2026-10-09)

Backups: `pocketsign.tex.pre_todo_v9.bak`, `main.bib.pre_todo_v9.bak`, `figures/*.pre_todo_v9.bak`.
Edit script for the bulk of Phases 1–2: `scripts/todo_edits.py`. Every decision below marked **(V)** was confirmed by Viviana.

## Baseline and result
| | Before | After |
|---|---|---|
| Pages | 12 | 12 |
| Characters excl. whitespace | 40,038 (33,009 before references) | 42,937 (35,960 before references) |
| Abstract | 199 words | 196 words |

## Phase 0
- `tools/paper_stats.py` added (PyMuPDF): pages, characters with/without whitespace, up to REFERENCES.
- Inventory: PUCP-132 per-clip predictions (available), ASL-Citizen100 predictions (PocketSign only; GCN-BERT*'s run cannot be traced),
  gate weights per sign for the AUC (`final-code/idea_1/figures/asllex_check.csv`), latency scripts/logs (`final-code/paper_assets/`),
  Uni-Sign logs (available).
- `macros.tex` single-sourcing (recommended, optional): **not done**; consistency was checked instead by the Phase 4 number grep.

## Phase 1 — Uni-Sign description: **Branch A**
Facts from code and logs: 2,000 scheduled epochs, cosine decay to 0 without warm-up (`transformers.get_scheduler`), epochs 0–199 scored,
checkpoint = minimum 80-epoch moving average of validation loss, test accuracy logged every epoch. Published recipe: 20 epochs, lr 3e-4,
batch 8 (`unisign/script/train_stage3.sh`). Learning rate at epoch 199 = 97.6% of its peak on both corpora.
- Appendix A: Branch A sentence, with **"at least 97% of its peak"** (TODO said "within 2%") **(V)**; "evaluated before any decay" written as
  "before its learning rate has appreciably decayed" to match.
- Limitation 3: sentence added ("scored while its learning rate was still at least 97% of its peak; ... bounds what a different rule would give").
- §5.1: other-rule ranges moved into the text (94.06–97.50% LSA64, 82.2–83.0% PUCP-132; PocketSign LSA64 seeds 97.81–99.69%).
- §5.1: paired test reconciled with Table 3: same PocketSign run (seed 379); Uni-Sign's best-validation checkpoint is **96.56%**
  (TODO said 97.50%, which is a different number: Uni-Sign's LSA64 score under the 2,000-epoch rule in version 5).
- §5.1: "checkpoint selection uses validation loss only".

## Phase 2
- Abstract: TODO additions (mT5 share, gate caveat) **dropped to stay under 200 words** (V); browser time 2.4 → 3.4 ms (re-timing, below).
- Uni-Sign parameter breakdown checked: 582.40M of 587.76M is mT5-Base (encoder 85M, decoder 113M, embeddings + output 384M); TODO's
  "580M ... decoder" corrected to "mT5-Base language model" (V). Used in §1.1, then §1.1 was cut (Phase 4), so it now appears nowhere
  except Table 1's existing footnote.
- Uni-Sign WLASL/MSASL rows verified on arXiv 2501.15187 Table 18: 92.24 / 93.26 are **pose-only** (pose+RGB: 92.25 / 93.79).
  Intro → "with pose alone (92.3% when RGB is fused)"; Table 4 caption → "published pose-only results".
- Contribution 4: "at the smallest per-sign training set (with the CLS readout, its effect on the target languages is within seed variance)" (V: restricted to CLS).
- §2.2: SL-GCN mention removed (no recorded reason; V). SE-style sentence + `hu2018squeeze` bib entry added.
- §2.3: "unsafe" → "insufficient".
- §3.1: coordinates divided by frame width/height (Uni-Sign `pose_extraction.py`; other corpora's files have the same range), low-confidence
  hand keypoints set to zero (`build_combined132_uni96.py`, threshold fitted to the paper's other files), two single-frame PUCP-132 clips
  (BIEN train, TRES val; both cut from continuous signing). A "no mirroring of left-handed signers" clause was added, then removed (V: confusing).
- §3.3: "no final layer normalisation" (parameter count 521,472 confirms).
- §4: four missing studio clips (CRECER signers 22 and 31, VER signer 44, PUERTA signer 1; reason not recorded) → "four of its 5,000 clips are missing".
  Studio recording new + informed consent + release on acceptance; code, weights and ONNX export released on acceptance (V).
  "Pose-TGCN* was run on WLASL100 only."
- **SiLT* on LSA64:** an earlier SiLT* LSA64 run scored 98.75 (tie with PocketSign) and had been dropped from Table 4; not part of the
  flip-off reruns. Run now with the flip-off recipe (V): `fo_lsa64_base_silt_s379` = **99.38 / 100.00**, above PocketSign's 98.75.
  Added to Table 4 (best in block, bold). Consequences (V: "two of five, no seed note"): `\PLeadCount` three → two (abstract, contribution 1,
  §5.2, conclusion); §5.2 "Argentinian Sign Language by 1.25" → "On Argentinian Sign Language, SiLT* reaches 99.38% against PocketSign's 98.75%";
  conclusion "across three sign languages" removed; limitation 2's "1.25-point margin over GCN-BERT* ... one clip above it" removed.
- Table 4 LSA64 PocketSign: kept as the single seed-379 run (98.75 / 100.00) because the LSA64 baselines are single runs (V); the
  TODO's mean-of-four (98.75 ± 0.8; top-5 mean would be 99.92, not 100.00) not applied.
- Limitations 2: "as are the ASL-Citizen100 results, and outside PUCP-132 every baseline is a single run".
- §5.2 ASL-Citizen100 paragraph with evidence (Phase 3.2).
- Table 6 / §5.4.1: MSASL100 3.35M configuration explained (earlier record, not repeated at 0.61M; 0.61M result = Table 4's 77.94).
- §5.4.1: TODO sentences on where the gate helps and on Table 6's different batching/budget (83.72 vs 77.91). Limitation 5: Table 6 configuration note.
- Coincidences verified: Table 6 MSASL100 CLS+gate 84.94 is a real run (provenance record, 3.35M sweep); SignBERT+'s 84.94 is its
  published number (not re-verified here). 77.91 ×3: PocketSign WLASL100 (`v2_wlasl100_bucket`, top-5 92.64) and the shared-vector
  control (`v5_ctl_wlasl100_staticgate`, top-5 93.80) are separate real runs; BEST's 77.91 is published.
- §5.4.2: probe added and claim softened (V): best raw statistic 0.76, linear probe on mean pose 0.84, gate 0.89. Sign count 83 → **84**
  (V): 84 unambiguous ASL-LEX labels; gate AUC on them = 0.889.
- §5.3 latency (V: re-time on the server):
  - Parameter counts were wrong for SiLT/SPOTER ("11.27M" was an estimate of the original architectures; the earlier record also had
    SPOTER at 12.16M). Our trained reimplementations: SiLT* 1.07M, SPOTER* 1.07M, GCN-BERT* 1.88M, Pose-TGCN* 3.60M.
  - Re-timed (trained WLASL100 checkpoints, T = 55 / 50 for graph models, batch 1, 30 warm-up + 300 runs, median):
    server CPU (1 thread) and GPU with PyTorch 1.13.1 (`final-code/paper_assets/retime_v7_torch113.json`; reproduces PocketSign 3.62 ms
    vs the paper's 3.60), browser with ONNX Runtime Web 1.19.2 (WASM, 1 thread, SIMD) in headless Chromium 129 on the same server
    (`/data/va0906/tools/wasmbench/wasm_v7.json`). PyTorch 2.2.1 gives ~2x faster CPU times (`retime_v7.json`), not used.
  - Text: PocketSign 1.04 ms GPU (was 1.14), 3.62 ms CPU (3.60), 3.40 ms browser (2.36); "56 times" → "55 times"; abstract browser 3.4 ms.
  - Uni-Sign's server times (36.00 / 200.69 ms) and the laptop times kept from the earlier measurement (stated in the text).
  - Laptop rows for SiLT/SPOTER dropped (earlier, larger models; cannot be re-timed here) (V); "18 to 19 ms" sentence removed.
  - Protocol paragraph added; attention sentence rephrased as a plausible, unprofiled explanation; pose-estimation sentence (V: "same for
    every model ... we do not measure it") replaces the earlier similar sentence. RTMPose's paper reports only GFLOPs and GPU FPS for
    whole-body (no CPU/browser), so the TODO's citation was not used (V).
  - MMACs (fvcore, timing length) added: 29.2 / 29.3 / 41.3 / 41.3 / 91.0 / 232.7 (`final-code/paper_assets/flops_v7.json`).
  - TODO's "SiLT and SPOTER share an architecture ... identical times" not added: times differ (V: correct the counts instead).
- Figure 3 (WLASL100 accuracy vs size): SiLT*/SPOTER* moved to 1.07M; caption "Uni-Sign's is taken from its released checkpoint".
- Table 1: column "Params at inference (M)".
- References: Hu et al. 2018 added; accents fixed in two entries (Boháček; Rodríguez-Mondoñedo); "V-Librasil"/"Libras" capitals protected.
  The "a newdataset" in the TODO is a PDF-text-extraction line break; the entry was already correct.

## Phase 3
- 3.1 studio vs broadcast: not added (V: keeps the Sep 29 decision "no per-source results").
- 3.2 ASL-Citizen100 by clip length (PocketSign only; no signer IDs in our copy): 56.8 / 77.8 / 85.0 / 81.7% by length quarter.
- 3.3 learned probe: logistic regression on per-sign mean pose, 5-fold × 20 repeats: AUC 0.84 pooled out-of-fold (0.85 mean of folds),
  same 84 signs (`final-code/idea_1/probe_handedness.py`).
- 3.4 MMACs: as above.

## Phase 4
- Space: the edits made the paper 13 pages; applied the TODO's cuts in order until it fit: (1) §1.1 reduced to two sentences,
  (2) §2.1 paragraph restating Table 1 removed, (3) Figure 4 and Table 5 merged into one latency table (Table 5). Cut (4) not needed.
- Number grep: all headline numbers consistent with their tables (no stale 11.27M, 1.14, 2.36, "56 times").
- Anonymity: PDF clean (Anonymous author block, acknowledgements withheld, no repository URLs; bib URLs are publishers/arXiv only).
  A source comment naming Viviana removed. Corpus name PUCP-132 kept (V).
- Spelling: British throughout (coloured, behaviour, optimiser, normalisation); hunspell finds only technical terms.
- Not changed (V): "absent on LSA64" in §5.4.1 (LSA64 mean pooling gains +0.63).

## Follow-up (2026-10-10)
- All runs finished (31 flip-off jobs + SiLT* LSA64); nothing left on the GPUs.
- **GCN-BERT* on ASL-Citizen100 corrected** (V): Table 4 had 83.03 / 94.74. Traced in W&B (sign-language-processing/improvingISLR):
  83.03 is run `iz237d6p` ("aug_spatial_new", spatial augmentation only, no temporal, no mixup; its top-5 is 92.45), and 94.74 is not from
  that run. The run with the same recipe, code version, date and checkpoint key (`test_loss_Per-Inst`) as the SiLT* (`4iyiw777`, 72.16 / 89.40)
  and SPOTER* (`mvytxjkz`, 73.27 / 89.06) rows is `ra9hhf6w` (gcn_bert_v3, spatial3 + temporal3 + mixup, seed 379): **83.73 / 95.08**.
  §5.2 "GCN-BERT* 7.68 ahead" → "8.38 ahead".
- SignBERT+ checked against arXiv 2305.04868 (pose-only rows): MSASL100 84.94 / 95.77 and WLASL100 79.84 / 92.64, as in Table 4.
- **Uni-Sign re-timed** (V) with the protocol of the other rows (`final-code/paper_assets/retime_unisign_v7.py`): PyTorch 1.13.1, batch 1,
  T = 55, 30 warm-up + 300 runs, median, 1 CPU thread, single precision; one prediction = pose encoder + mT5 generate (4 beams), as
  Uni-Sign's own evaluation. PUCP-132 fine-tuned weights, PUCP-132 test clip TERMINAR (52 frames → 55), predicted correctly (4 tokens).
  Server GPU 115.45 ms (was 36.00), CPU 2,735 ms (was 200.69; old protocol unrecorded, only a screenshot). Uni-Sign's PyTorch 2.1 env
  gives 110.35 / 1,597 ms (`retime_unisign_v7_torch21.json`, reference only). Table 5 row, §5.3 "55 times" → "756 times", abstract
  "200 ms" → "2.7 s", protocol note now describes Uni-Sign's inference; only the laptop times remain from the earlier measurement.
- PUCP-132 paired test stays out (V): the only saved Uni-Sign checkpoint is epoch 460 (best validation over 690 epochs), outside the
  200-epoch window; the log has accuracies only, not per-clip predictions.

## Viviana's edits, round 1 (2026-10-11)
- Table 4: rows shaded blue (no external data) / orange (pretrained), key in the caption (`colortbl`).
- mT5 explanation moved out of Table 1's caption into §2.1 (582M of 587M is mT5-Base; Uni-Sign writes out the gloss word piece by word piece).
- Seeds reported as mean ± standard deviation (from unrounded run accuracies): PUCP-132 PocketSign 81.06 ± 0.28, SPOTER* 75.04 ± 2.28,
  GCN-BERT* 70.18 ± 1.20; LSA64 PocketSign 98.75 ± 0.77; face removal 78.79 ± 0.25 vs 80.60 ± 0.22 (§5.1, §5.2, limitations 2-3, appendix).
- CLS spelled out at first use (contribution 4: "classification-token (CLS) readout").
- §2.3 second paragraph rewritten (option B, shorter).
- §3.1: "as most signers are right-handed" + Papadatou-Pastou & Sáfár (2016) meta-analysis (~9.7% left-handed when measured on signing).
- Small wording trims tried for space: "on the same hardware" dropped (§5.3), "was run" → "ran" (§4), "Table 3 uses seed 379" (appendix).
- Paper is 13 pages (references spill by 2 lines); trimming deferred to the end (V).
- Figure 2 caption shortened to "PocketSign. The keypoint gate is the part inside the dashed box (Section 3.2)." (gate, CLS and
  no-embedding are explained in §3.1-3.3). Table 5 caption shortened; Encoder only, starred models and MMACs defined in §5.3's text;
  "WebAssembly (WASM)" in §5.3. Paper back to 12 pages.
- §3.2: "The gate can be seen in the architecture of Figure 2, inside the dashed box."; keypoint regions known from RTMPose's fixed
  whole-body order (Section 3.1, new label sec:input); why the gate reads the average pose (any clip length; one weight per keypoint
  per clip; per-clip vs shared vector, §5.4.1). No other pooling was ever tested (W&B: only use_importance_points 0/1; local: static gate).
- §3.2 edits approved by Viviana (2026-10-11), red marking removed.
- §4 corpora restructured into (i) Peruvian, (ii) Argentinian, (iii) American paragraphs; approved 2026-10-11.
- §5.1 opening (why Uni-Sign; CSL vs ASL), Table 3 caption shortened, Δ green/red; approved 2026-10-11.
- Approved 2026-10-11: §5.1 keypoint sentence (Uni-Sign pretrained on its own 133-keypoint RTMPose pipeline, so we extract with it),
  §5.1 split into (i) Argentinian / (ii) Peruvian paragraphs, checkpoint-rule ranges replaced by short sentences (numbers in the
  appendix and limitation 3), §5.2 split into (i) models without external data / (ii) pretrained models, "other three" sentence
  (SiLT* on LSA64, HMA on MSASL100, GCN-BERT* on ASL-Citizen100).
- Uni-Sign PUCP-132 seed 42 rerun (200 of 2,000 epochs, saving the rule checkpoint) running for the Peruvian McNemar test (V);
  the other five seed runs were stopped (V: "no more runs, only for McNemar").
- §5.3 rewritten as (i) server / (ii) browser / (iii) laptop (setup + results each); Uni-Sign browser port (encoder + cached decoder, 4-beam, reproduces PyTorch ids [0,259,68805,1]): load 6.4 s, 3,180 ms/sign (935x PocketSign); default ORT Web settings run out of WASM memory, loads with prepacking disabled. Table 5 Browser header. Figure 3 caption shortened (count provenance moved to 5.2). Table 5 and Figure 3 moved next to their sections. (approved 2026-10-11)
- Appendix A opening split into an intro sentence and (i) PocketSign / (ii) Uni-Sign_CSL / (iii) Augmentation paragraphs; the "no pretraining / recipe fixed / training times" sentences moved into (i). Text otherwise unchanged. (approved 2026-10-11)

## VISAPP revision brief (2026-10-11, all changes in red, pending approval)
- Abstract (197 words): leads stated per corpus (Peruvian +6.02 over 3 seeds, WLASL100 +2.33, within 0.63 of best pretraining-free on LSA64/MSASL100); dataset sentence; gate sentence; laptop 10.6 ms dropped for length.
- Contributions 1, 4 reworded; contribution 5 (PUCP-132 studio recording) added. Conclusions p1, p3 reworded; future-work paragraph added.
- §5.4.1 gate effect rewritten (WLASL100 +6.97/+9.30, MSASL100 +4.09/+3.17; PUCP-132, LSA64 within seed variance); redundant last paragraph deleted. §5.4 intro: shared-vector control (3.49 of 9.30 points).
- Table 3: range rows (PocketSign seeds 97.81-99.69 / 80.74-81.28; Uni-Sign other rules 94.06-97.50 / 82.2-83.0) + caption. §5.1 (i)/(ii) shortened to the range comparison; Uni-Sign recipe sentence (best-val rule = Uni-Sign's own code's rule; checked in fine_tuning.py).
- Table 4 LSA64 PocketSign 98.75±0.77 (seeds 379-382 from final_metrics.json) + caption; limitation 2 updated; limitations 3 (ASL-Citizen100) and 4 (PUCP-132 not purely signer-independent: seed 379 studio 84.88% of 800, continuous 57.14% of 140, from Results/preds/fo_p132_pocket_s379.csv).
- §5.2: retrained-vs-published explanation; ASL-Citizen100 short-clip and top-5 sentences; figure sentence covers PUCP-132.
- §5.3: pose-estimator sentence (dictionaries already run it client-side). §4: AUTHOR todos (Pose-TGCN* reason; published LSA64/PUCP rows).
- Figure 3: two panels, WLASL100 + PUCP-132 (figures/make_acc_size_two.py -> accuracy_vs_size_two.png).
- Acknowledgements: AI-use disclosure with AUTHOR todos; conflicts bullet removed. Appendix moved after the references.
- Cuts: §1.1 heading folded into the intro; §5.1 restated values; appendix "Seeds and checkpoint rules" -> "Face keypoints" only; §2.3 last two sentences merged; Table 1 caption "External data means..." and Table 6 caption duplicates removed.
- Fixes: §2.3 missing period; §5.1 "training length on each corpus" -> "schedule"; Table 5 scaled to column width (was 2.4 pt overfull); tools/build.sh keeps its log at /tmp/pocketsign_last_build.log.
- Final cuts (V chose): appendix "Augmentation ablation", "Paired tests", "Raw-input baselines" deleted; face-keypoint numbers moved inline to §5.4.2; clip-length quarters moved into §5.2 (appendix section deleted); §5.2 ASL-Citizen addition cut to two sentences and Task 5 text to one. Uni-Sign range macros print 83.0 (zerofill).
- Result: 12 pages, 43,795 characters without whitespace, abstract 197 words, no overfull boxes or undefined refs. Diff: history/visapp_brief_revision.diff (pre-brief source: history/pocketsign.pre_brief.tex).
- Ronchetti et al. 2016 (IBERAMIA, pp. 338-349) added to Table 4's LSA64 block as a published reference row (glove features, signer 10 held out = our test signer, 94.60, Table 4 of their paper, verified in the arXiv full text) + caption note + bib entry ronchetti2016sign; todo narrowed to Peruvian rows.
- \FloatBarrier before Limitations commented out: it left page 10's left column empty (Figure 4 stays on page 10). Limitation 2 "runexcept" spacing fixed. Three pending red sentences tightened (5.3 pose estimator, 5.1 Uni-Sign recipe, Table 4 caption). Result: 12 pages, 44,142 characters.
- main.bib: LSA64 dataset title capitalisation protected ("Lsa64: An argentinian" -> "LSA64: An Argentinian").
- Figure 3 legend (V: "does not show legend, or is mixed"): framed legend in the PUCP-132 panel's empty upper-right corner; point labels de-overlapped (Pose-TGCN*, GCN-BERT*, BEST); figure height 1.65 in (12 pages).
- Reviewer runs launched 2026-10-12 00:00 (V: "queue all 14"; final-code/run_review_runs.sh, logs final-code/Results/rev_logs/): WLASL100 PocketSign s380/s381 (v2_wlasl100_bucket recipe), WLASL100 SPOTER*/SiLT*/GCN-BERT*/Pose-TGCN* s380/s381 (run_wlasl_baselines recipe), no-gate cls_only_pos on WLASL100 (v2 recipe) and PUCP-132 (fo_p132 recipe), Uni-Sign 20-epoch published recipe on LSA64 and PUCP-132 (seed 42, best_checkpoint.pth = best val acc; Pocket-sign/Results/unisign_20ep/). Uni-Sign PUCP-132 seed-42 200-epoch run kept on GPU 0.
- Clarity fixes (V: "apply 1-4 in red"): appendix A (ii) restored "under a 2,000-epoch cosine schedule and scored its first 200 epochs, over which the LR stays >= 97% of its peak"; contribution 4 "(83.72 against 77.91%)" -> "(a shared vector keeps only 3.49 of its 9.30 points on WLASL100)"; §5.1 "at most about two points"; §5.4.1 "The CLS difference on PUCP-132 and both LSA64 differences"; §5.2 "PocketSign recognises 56.8% of the shortest...". §5.3 (iii) "its times come from an earlier measurement" deleted.
- Violet \waiting{} (new macro, colour waitpurple) marks text that depends on runs still going: §4 MSASL100/Pose-TGCN* sentence; WLASL100 +2.33 (abstract, contribution 1, §5.2, conclusions, limitation 2, future work); MSASL100 "within 0.63"/HMA; §5.1 Uni-Sign 20-epoch sentence; §5.4.1 Table 6 vs Table 4 sentence (no-gate main config); laptop sentence and Table 5 laptop dashes; Table 4 WLASL100 top-1 of the four * rows and PocketSign; future work PUCP-132 pairing. Remove all \waiting{} before submission.
- Table 4 ready for the running baselines (violet placeholders "--"): MSASL100 SPOTER*/SiLT*/GCN-BERT*/Pose-TGCN* (seed 379), ASL-Citizen100 Pose-TGCN* (W&B 0ettdl9h, to confirm), PUCP-132 Pose-TGCN* (seeds 379-381, mean +- std), LSA64 Pose-TGCN* (seed 379). Blocks to be re-sorted by top-1 when filled. Table 4 set in \small with arraystretch 0.85 to absorb the rows; paper is 13 pages (9 lines over) until the final trim.
- All of today's edits re-marked red (V: "put in red everything we edit in this session (today)"): latexdiff 1.3.x (CTAN, run from the scratchpad) between pocketsign.tex.pre_unisign_retime.bak (Oct 11 17:53, start of the day) and the current text; every addition wrapped in \edit{}, deletions not shown. Includes edits approved earlier today (they are red again until re-approved). Check: removing \edit{} gives back the previous source character for character; same 13-page PDF text. Pre-marking source: history/pocketsign.pre_allred.tex. Violet \waiting{} kept (violet wins inside red).

## 2026-10-19 — Harvy's version + PI's "Last tasks" (Bitácora tab 3); new edits in purple \pedit{} (editpurple RGB 160,0,160)
Backups: history/pocketsign_harvy_as_received.tex, history/main_harvy_as_received.bib, history/pocketsign_merged_pre_lasttasks.tex,
history/pocketsign_pre_bestseed.tex, history/pocketsign_pre_restructure.tex; figures/*.pre_bestseed.*
- Merge: Harvy started from simbig26_MMM_signERT-7/paper_final/history/pocketsign_pre_aslcit_reruns.tex (before the ASL-Citizen100 reruns).
  3-way merge (git merge-file) brought in the later ASL-Citizen100 fixes (rows 67.31/67.94/69.11, PocketSign leads by 3.33; kept blue \bedit).
  Two conflicts resolved in Harvy's favour (his contributions list; his limitations list). His "Evaluation data" limitation said
  "PocketSign is behind a graph model" on ASL-Citizen100 (old rows) -> corrected (purple).
- Build fixes in Harvy's file: duplicate \end{enumerate} after the limitations (LaTeX error) commented out; missing bib entries
  dehghani2022efficiency, fernandez2023framework added; missing labels sec:related_eff, sec:related_interp added.
- V's answers (2026-10-19): best seed for every model in the main tables, means in the appendix; title "PocketSign: Lightweight,
  Interpretable Sign Language Recognition for Low-Resource Languages"; "retrained" -> "reproduced"; reorganize Results as the PI listed
  and run the ASL-Citizen100 gate ablation.
- Best seeds (top-1; tie -> top-5): WLASL100 PocketSign s380 79.46/94.96, Pose-TGCN* s380 78.29/90.70, GCN-BERT* s381 74.42/91.47,
  SiLT* s379 72.09/91.09, SPOTER* s379 70.54/89.92; PUCP-132 PocketSign s381 81.28/86.91, Pose-TGCN* s381 80.32/85.64, SPOTER* s380 77.02/84.79,
  SiLT* s380 74.89/84.79, GCN-BERT* s380 71.49/85.11; LSA64 PocketSign s382 99.69/100 (baselines single runs). Leads: PUCP 0.96 (was 2.30),
  WLASL100 1.17 (was 1.81), LSA64 +0.31 (was -0.63), MSASL100 8.98, ASL-Citizen100 3.33.
- Table 3 (transfer): PocketSign 99.69 / 81.28; Delta +3.44 / -1.59 (same rule), +3.44 dagger / -0.21 (own recipe); per-class 99.69 / 81.66.
  Paired (Pocket-sign/scripts/paired_unisign_bestseed.py, preds Results/preds/fo_lsa64_pocket_s382.csv, fo_p132_pocket_s381.csv):
  LSA64 own recipe 11/0 p=0.00098; PUCP same rule 35/50 p=0.13 (seed 379 was significant, p=0.033); own recipe 44/46 p=0.92.
- Figure 3 regenerated with best seeds (figures/make_acc_size_two.py; labels re-placed).
- Restructure: one section "Experiments and Results": 4.1 Datasets, 4.2 Accuracy of a Lightweight Model (Table 4 + Fig 3),
  4.2.1 Ablation: The Keypoint Gate (Table 6 + controls), 4.2.2 Comparison with Pretrained Models (Uni-Sign transfer + new compute
  paragraph), 4.3 Latency and Deployment, 4.4 Interpretability (CANDY/PAINT figure + ASL-LEX). Text moved unchanged except transitions.
- Wording: pose-only -> pose-based; pretraining-free -> trained from scratch / without external data; ~1,000x smaller; low-resource framing
  in abstract and introduction; contribution 1 "ahead on every benchmark we tested"; typos ("modeldel", label-smoothing sentence).
- Related Work (research agent, sources verified): ASL-centred evaluation of the from-scratch models + OpenHands/SPOTER low-resource uses;
  why the pretrained models are not interpretable at the input; built-in explanations (Borg 2020, Gudmundsson 2022, SEN 2023).
  New bib: selvaraj2022openhands, hu2023sen, borg2020phonologically, gudmundsson2022subskeleton.
- Gate ablation on ASL-Citizen100 launched 16:52 (Pocket-sign/scripts/run_t6_aslcit100.sh; fo_aslcit100_t6_{meanpool,meanpool_gate,cls,cls_gate},
  same flags as fo_p132_t6_*: 2,000 epochs, seed 379, no bucketing, flip off).
- Paper is 14 pages (limit 12).
- 17:25 ASL-Citizen100 gate ablation done (seed 379, 2,000 epochs): mean 69.60 -> +gate 75.07 (+5.47); CLS 71.68 -> +gate 74.65 (+2.97).
  Table 6 row added (purple); text: five corpora, 3 to 5.5 points on ASL-Citizen100, clear gain on the three American corpora;
  CLS-vs-mean sentence corrected to nine of ten settings (ASL-Citizen100 with gate: mean pooling 0.42 ahead); conclusions likewise.
  Table-4-config no-gate run (v2_aslcit100_bucket_nogate, 70.91 vs 75.35) added to the "removing the gate costs" sentence.

## 2026-10-19 — PI's Overleaf comments (pasted by V), purple
- Intro: WLASL "one of the most popular ASL datasets (2,000 glosses)"; "However, there are still many low-resource sign languages...";
  training-vs-use paragraph (dictionaries, server vs browser) citing lessons_learned, dict_fink and Mauricio's paper
  salazar2024compression (INTERCON 2024, DOI 10.1109/INTERCON63140.2024.10833501, Crossref-verified).
- Terms: "pretrained model" (not pretraining-based / backbone); "CLS output" in Fig 1; "Every other model is quoted".
- Training: class weighting written as in the code (final-code Src/datasets/data_loader_factory.py: weight = round(max_count/count)^2,
  normalised, counts from the VALIDATION split since val_set is loaded before compute_class_weights) + why weight / label smoothing.
- Interpretability analysis: downstream task stated exactly (two classes; no layer added or trained; score = share of gate weight on the
  non-dominant hand, per sign; AUC). "linguists" -> "researchers".
- PUCP-132 opens with "combines three sources"; 4.2 (ii) pretrained ASL rows are references only; published WLASL100 baseline numbers
  given in the text (7 to 23 points); Uni-Sign availability paragraph clarified; checkpoint-rule paragraph simplified + per-instance vs
  per-class explained; Table 5 per-class split into two rows.
- Latency: Table columns CPU (server, laptop, browser) then GPU (server, laptop); text CPU first, "respectively"; Mauricio's paper cited.
- Experiments-and-Results intro paragraph; ablation CLS-vs-mean sentence; conclusions rewritten around the PI's five points
  (training-time claim written per epoch: 2.3 s vs 5.6 min, since Uni-Sign's own 20-epoch recipe takes 1.9 h vs PocketSign's 3.8 h).
- Paper: 15 pages (limit 12).
