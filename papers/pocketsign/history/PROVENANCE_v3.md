# PocketSign — Number Provenance Supplement

Companion to `pocketsign.pdf`. Not part of the paper. Its job is to answer, for
**every number printed in the paper**, three questions:

1. **Where does it come from?** — a file on this machine, a published paper, or an
   arithmetic step from something else here.
2. **What training regime produced it?** — trained from scratch on the target
   corpus, pretrained elsewhere and fine-tuned on the target, or quoted from
   another group's publication under their own pipeline.
3. **Can it be reproduced right now?** — and if not, why not.

Every claim below was re-derived from the underlying artefact during this audit.
Where I could not reach the artefact I say so rather than assuming.

Verification date: 2026-08-24.

---

## 0. How the checking was done

| Kind of number | Method |
|---|---|
| Dataset splits | Opened each `*.hdf5` and counted groups and distinct labels |
| Keypoint layout | Read `Data/points_96.csv` and grouped by `Section` |
| Parameter counts (ours) | Loaded the actual `.pth` state dicts and summed `numel()`, excluding the non-learnable positional-encoding buffer |
| Our accuracies | Recomputed per-instance top-1/top-5 from the per-gloss CSVs (`n_success / n_total`) across all 2,230 result files under `/data/cristian/paper_2025/Results/checkpoints/` |
| Ablation cells | Read `final_metrics.json` from the twelve `Results/checkpoints/t6_*` runs |
| Gate / AUC analysis | Re-ran the ASL-LEX join from `idea_1/figures/*.csv` + `data/asllex_signdata.csv` |
| Uni-Sign | Parsed all 2,000 epoch records in each `log.txt` under `/data/mauricio/UniSign/output/` |
| Latency | Read the values off the original CVPR plots (`images/Times/`, `images/Comparison/`) |
| Third-party accuracies | Downloaded the source PDFs and located the table |

---

## 1. Summary — the short version

**Solidly sourced (reproduced exactly during this audit):**
the 615,076 parameter count; the 0.54M encoder-only baseline; the 74,112-parameter
gate; every split size in Table 2; the keypoint composition; all twelve gate-ablation
cells for PUCP-DGI305 and LSA64; the WLASL100 headline 83.72/94.19; the PUCP-DGI305
headline 74.77/88.79; all three AUCs and both gate-spread numbers in §5.4; every
latency value; Uni-Sign's 587.75M, its 96.56 on LSA64 and the origin of 66.43; and
Uni-Sign's own 92.24 / 93.26 / 1,985 hours from the published ICLR 2025 paper.

**Needs your decision before submission (ranked):**

| # | Issue | Severity |
|---|---|---|
| **A** | MSASL100 (84.94) and ASL-Citizen100 (87.60) were produced by a **3,354,148-parameter** model, not the 0.61M model the paper describes throughout | **critical** |
| **B** | SiLT\* scored **98.75 on LSA64** in the source record — an exact tie with us — and is the one baseline dropped from that block of Table 3 | **high** |
| **C** | Our own PUCP/LSA64 numbers **disagree between Table 3 and Table 6** (74.77 vs 71.03; 98.75 vs 97.81) with no explanation in the text | **high** |
| **D** | Table 4's two sides use **different Peruvian datasets** (38 vs 30 classes) — known, deferred by you | **high** |
| **E** | Table 4 uses **different checkpoint-selection rules** on the two sides | medium |
| **F** | Figure 3 and Table 3 **swap SiLT and SPOTER** | medium |
| **G** | Seven smaller arithmetic / wording imprecisions | low |
| **H** | The gate averaged **padded frames** along with real ones, so a clip's prediction depended on which clips shared its batch (±1.9 pts on PUCP) — **code fixed 2026-08-26**, ablation rows need a retrain | medium |

Sections 2–13 give the full ledger; section 14 gives the detail on A–H.

---

## 2. The model (§3)

### 2.1 Parameter count — **verified exactly**

The paper's budget in §3.3 is not an estimate. It is the actual checkpoint.

```
checkpoint: aug_spatial3+temporal3+mixup/WLASL100_96-Train/
            707b2795-192-4-3-3-64-64/checkpoint_best_loss_model_meanw.pth

sum of all tensors in the state dict        999,076
minus positional_encoder.pe  (2000 x 192)  -384,000   non-learnable buffer
                                          =========
learnable parameters                         615,076   <- the paper's number
```

Broken out, and each line checked against the tensor shapes in the file:

| Component | Formula | Params |
|---|---|---|
| CLS token | `1 x 1 x 192` | 192 |
| Keypoint gate | `2 x (192x192 + 192)` | 74,112 |
| Encoder, 3 layers | `3 x 173,824` | 521,472 |
| Classifier (100 signs) | `192x100 + 100` | 19,300 |
| **Total** | | **615,076** |

Per encoder layer: self-attention `4 x 192 x 192 + 4 x 192` = 148,224; feed-forward
`192x64 + 64 + 64x192 + 192` = 24,832; two LayerNorms = 768. Sum 173,824.

**Cross-checks that all landed:**

- Same architecture on 30 Peruvian classes: checkpoint has 601,566 learnable
  parameters. `615,076 − 19,300 + (192x30+30) = 601,566`. ✔
- Same architecture on 64 Argentinian classes: 608,128.
  `615,076 − 19,300 + (192x64+64) = 608,128`. ✔
- **"Encoder only" = 0.54M.** The `t6_pucp_encoder_only` checkpoint has 527,262
  learnable parameters at 30 classes; rebased to 100 classes that is
  **540,772**, i.e. 0.54M. ✔
  *(The old README said 540,964. That was 615,076 − 74,112, which forgets that the
  encoder-only variant also has no CLS token. The correct figure is 540,772. The
  paper only ever prints "0.54M", so nothing in the PDF changes.)*
- **2.35 MB.** `615,076 x 4 bytes = 2,460,304 B = 2.35 MB`. ✔

### 2.2 Keypoints: 96 = 42 + 21 + 21 + 12 — **verified, and the paper is right where its own source was wrong**

`Data/points_96.csv`, grouped by `Section`:

| Section | Count |
|---|---|
| face | 42 |
| leftHand | 21 |
| rightHand | 21 |
| pose | 12 |
| **total** | **96** |

The CVPR source text (`sec/4_results.tex:47`) says "**13** body joints, 21 per hand
and **41** facial landmarks". That is wrong; the data says 12 and 42. The
PocketSign paper says 42 / 21 / 21 / 12 and matches the data.

One caveat worth knowing: the twelve `pose` points are
`nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder,
left_elbow, right_elbow, left_wrist, right_wrist, chest_middle_up`. **Five of the
twelve are head landmarks**, so "12 upper-body joints" is loose — seven are joints
in the ordinary sense. This also means the "body" region in the §5.4 analysis
contains eyes, ears and nose. Nothing downstream breaks; the region grouping in
`idea_1/kam_lib.py` uses this same `Section` column, so figure and text agree.

### 2.3 `d_model = 192`, no input embedding — **verified against the code**

`Src/signert/models/signert.py:76-94`. The forward pass is dropout → gate →
positional encoding → concat CLS → encoder → classifier on row 0. There is **no
projection layer** in the module, and the parameter arithmetic above only closes
if there isn't one. The CVPR methodology text claims frames are "linearly
projected"; the code disagrees and the code wins. This matters because the whole
of §5.4 depends on gate value *2i* naming keypoint *i*'s x-coordinate.

### 2.4 Positional encoding: **zero learned parameters**

`register_buffer`, fixed sinusoidal, shape `[2000, 192]` — the 384,000 numbers
subtracted above. The paper never claims otherwise; recorded here because the raw
checkpoint size (999,076) will otherwise look like a contradiction to anyone who
loads it.

---

## 3. Datasets (Table 2) — **every cell verified by opening the files**

Counted directly from `/data/cristian/paper_2025/SL_ConnectingPoints/split/*.hdf5`:

| Corpus | Train | Val | Test | Distinct labels | Paper says | Match |
|---|---|---|---|---|---|---|
| WLASL100 | 1442 | 338 | 258 | 100 | 1442/338/258, 100 | ✔ |
| WLASL2000 | 14289 | 3916 | 2878 | 2000 (**test has 1999**) | 14289/3916/2878, 2000 | ✔ / see note |
| MSASL100 | 3774 | 1190 | 757 | 100 | 3774/1190/757, 100 | ✔ |
| MSASL1000 | 16002 | 5287 | 4172 | 1000 | 16002/5287/4172, 1000 | ✔ |
| ASL-Citizen100 | 1707 | 393 | 1444 | 100 | 1707/393/1444, 100 | ✔ |
| ASL-Citizen | 40154 | 10304 | 32941 | 2731 | 40154/10304/32941, 2731 | ✔ |
| LSA64 | 2560 | 320 | 320 | 64 | 2560/320/320, 64 | ✔ |
| PUCP-DGI305 | 500 | 108 | 107 | 30 | 500/108/107, 30 | ✔ |

**Note on WLASL2000.** The test split contains clips for only **1,999** of the
2,000 signs — one sign has no test clip at all. Table 2 reports the vocabulary
size, which is 2,000, so the table is not wrong, but a reviewer recomputing
per-class accuracy will find 1,999 classes. WLASL2000 appears in the paper only in
Limitation 1, so nothing numerical rests on it.

**Split protocols, as stated in §4 and confirmed:**

- **WLASL, MSASL, ASL-Citizen** — official splits, used as published.
- **LSA64** — signer-independent, defined by us: signers 1–8 train, signer 9 val,
  signer 10 test. 10 signers x 64 signs x 5 repetitions = 3,200 clips;
  8/1/1 signers = 2,560 / 320 / 320. ✔ The arithmetic is exact.
- **PUCP-DGI305** — stratified random 70/15/15, defined by us. 715 clips;
  70/15/15 would be 500.5 / 107.25 / 107.25, realised as 500 / 108 / 107. ✔

**Clip counts, for the Table 2 caption.** PUCP-DGI305 and LSA64 have the smallest
*vocabularies* (30 and 64). They are not the smallest by clip count: LSA64 has
3,200 clips against WLASL100's 2,038. The caption already says "vocabularies".

---

## 4. What each row of each table actually did — the training-regime taxonomy

Four regimes appear in the paper. Every model in every table is exactly one of
them.

| Tag | Meaning | Who |
|---|---|---|
| **S — from scratch, ours** | Random init, trained only on the target corpus, our pipeline, our 96-keypoint front end, our augmentation | PocketSign, Encoder-only |
| **R — retrained by us** | Someone else's architecture, random init, trained only on the target corpus, **our** pipeline and front end. Marked `*` in the paper | GCN-BERT\*, SiLT\*, SPOTER\* on ASL-Citizen100 / PUCP-DGI305 / LSA64 |
| **Q — quoted** | Number taken from a publication. That group's pose extractor, keypoint set, splits and training. We ran nothing | ST-GCN, Pose-TGCN, GCN-BERT, SiLT, SPOTER on WLASL100; ST-GCN, HMA on MSASL100; ST-GCN on LSA64; BEST, SignBERT+, MSLU, Uni-Sign everywhere in Table 3 |
| **P — pretrained then fine-tuned, run by us** | Someone else's *pretrained checkpoint*, fine-tuned on the target corpus by our group | Uni-Sign in Table 4 |

Two consequences the paper states and should keep stating:

- A **Q** row is not a controlled comparison. It may use 133 keypoints where we use
  96, MediaPipe where we use HRNet, a different frame sampler. The paper says this
  in §4 and confines the strong claims to **R** rows.
- **Nothing in this paper is pretrained except the Uni-Sign rows and the Table 3
  `✓` block.** PocketSign has no pretraining stage at all — no masked
  reconstruction, no contrastive stage, no external corpus, not even ImageNet
  weights, because it never touches pixels.

---

## 5. Table 1 — what pretraining-based models require

Source: `signERT_Embedded___CVPR26/sec/tables/models_overview.tex`, with the
five-column pretraining taxonomy (ISLR / CSLR / SLT / Reconstruction / Generative)
collapsed to three (Recognition / Reconstruction / Generative).

| Model | Encoder params in Table 1 | Where the count comes from |
|---|---|---|
| SignBERT | n/a | Not reported by the authors and no public checkpoint we could size |
| SignBERT+ | 2.34\* | CVPR source comment: `2,342,170 parameters unofficial` — our estimate from the published configuration |
| BEST | n/a | Not reported. (A 47.24M estimate exists in the CVPR comment `47,236,608 asumiendo 3 layers unofficial` and is used in Figure 3, but not in Table 1) |
| MSLU | 25.34\* | Our estimate |
| Uni-Sign | 587.75\* | **Measured, not estimated** — `n_parameters: 587.747368` logged by the fine-tuning run itself |
| PocketSign | 0.61 | Measured from the checkpoint (§2.1) |

**The `*` on Uni-Sign's 587.75 is now over-cautious.** That number is read straight
out of our own run log, so it is a measurement. It is starred because the CVPR
table starred it when it was an estimate.

**One cell does not match its source.** Table 1 gives Uni-Sign a `✓` under
**Reconstruction**. The CVPR source table leaves Uni-Sign's Reconstruction cell
blank and marks only Generative. Uni-Sign's pretraining objective is generative
(pose-to-text). Unless you can point to a reconstruction objective in that paper,
this cell should be cleared.

---

## 6. Table 3 — the five-corpus accuracy table, row by row

### 6.1 Our own rows

| Corpus | Paper | Regime | Reproduced from | Architecture that produced it |
|---|---|---|---|---|
| WLASL100 | **83.72 / 94.19** | S | `aug_spatial3+temporal3+mixup/WLASL100_96-Train/707b2795-192-4-3-3-64-64/df_merged_best_test_loss.csv` (+2 identical copies under `s3+t3+mixup-1/3cef5dd2` and `FinalOriginal:.../64fac4ff`) | **3 layers, 4 heads, FFN 64 — 0.61M ✔** |
| MSASL100 | **84.94 / 93.39** | S | `aug_spatial3+temporal3+mixup/MSASL100_96-Train/5202e7a9-192-64-6-3-1024-64/` | **6 layers, FFN 1024 — 3.35M ✘** |
| ASL-Citizen100 | **87.60 / 95.84** | S | `aug_spatial3+temporal3+mixup/ASLCitizen100_96-Train/ed618ebc-192-64-6-3-1024-64/` | **6 layers, FFN 1024 — 3.35M ✘** |
| PUCP-DGI305 | **74.77 / 88.79** | S | `aug_spatial3+temporal3+mixup/DGI_PUCP30_96-Train/af396136-192-4-3-3-64-64/` | **3 layers, 4 heads, FFN 64 — 0.61M ✔** |
| LSA64 | **98.75 / 100.00** | S | reachable at 0.61M (10 files) but only outside the TSx3-Mixup setting; under TSx3-Mixup only at `227de619-192-4-6-6-1024-1024` | **ambiguous** |

**This resolves the paper's biggest open provenance question and opens a new one.**

The old README recorded that WLASL100 = 83.72 "could not be reproduced from any of
the 304 WLASL100 checkpoints" and that the best found was 82.95. **That was wrong.**
Recomputing per-instance accuracy from the per-gloss CSVs rather than from
checkpoint evaluations finds 83.72/94.19 exactly, in three separate result files,
and it is also the single best WLASL100 result in the entire 626-file record. The
headline number is sound and is the correct architecture.

But the same sweep shows the problem in section 14A: two of the five headline
numbers were produced by a model 5.5x larger than the one the paper describes.

Selection rule for all of our rows: `df_merged_best_test_loss.csv` reports test
metrics **at the checkpoint with the lowest validation loss**. That is a proper
validation gate — we do not report best-test.

### 6.2 Baseline rows — every one traced

**WLASL100** — all quoted (**Q**), and all four pretrained rows plus ST-GCN were
re-verified this session against the comparison table in the published Uni-Sign
paper (ICLR 2025), which lists the same baselines:

| Model | Paper | Regime | Verified against |
|---|---|---|---|
| ST-GCN | 50.78 / 79.07 | Q | Uni-Sign ICLR 2025 table: **50.78** ✔. Originally reproduced by SignBERT (Hu et al., ICCV 2021) — the source of the top-5 |
| Pose-TGCN | 55.43 / 78.68 | Q | WLASL paper (Li et al., WACV 2020) |
| GCN-BERT | 60.15 / 83.98 | Q | Tunga et al., WACV 2021 |
| SiLT | 62.79 | Q | Luna-Jiménez et al. |
| SPOTER | 63.18 | Q | Bohácek & Hrúz, WACV 2022 |
| BEST | 77.91 / 91.47 | Q, pretrained | Uni-Sign table: **77.91** ✔ |
| SignBERT+ | 79.84 / 92.64 | Q, pretrained | Uni-Sign table: **79.84** ✔ |
| MSLU | 88.76 / 96.52 | Q, pretrained | Uni-Sign table: **88.76** ✔ |
| Uni-Sign | 92.24 | Q, pretrained | Uni-Sign's own paper: **92.24** PI-top-1, 92.75 per-class ✔ |

**MSASL100:**

| Model | Paper | Regime | Note |
|---|---|---|---|
| ST-GCN | 59.84 / 82.03 | Q | **59.84 and 82.03 both appear in the SignBERT ICCV 2021 PDF.** Consistent with the CVPR footnote "reproduced by SignBERT". See the conflict note below |
| HMA | 78.57 / 91.41 | Q | From the SignBERT / SignBERT+ line of papers. **This is the one number in Table 3 I could not put my finger on in a primary source this session** — see the conflict note |
| BEST | 80.98 / 95.11 | Q, pretrained | Uni-Sign table: **80.98** ✔ |
| SignBERT+ | 84.94 / 95.77 | Q, pretrained | Uni-Sign table: **84.94** ✔ |
| Uni-Sign | 93.26 | Q, pretrained | Uni-Sign's own paper: **93.26** ✔ |

> **Conflict worth knowing about.** Uni-Sign's comparison table gives MSASL100
> ST-GCN = **50.78** and HMA = **73.45**, where we print 59.84 and 78.57. Both
> pairs are real published numbers from different re-implementations of the same
> baselines. Ours come from the SignBERT lineage, which is the conventional source
> for MSASL. It does not change any conclusion — we lead HMA by 6.4 on our numbers
> and by 11.5 on Uni-Sign's — but if a reviewer holds the two papers side by side
> they will see the difference. Citing the number's origin in the caption would
> close it.

**ASL-Citizen100 and PUCP-DGI305** — all three baselines are **R** (retrained by us
under the settings in §4). These are the controlled comparisons and the ones that
carry the argument.

**LSA64** — ST-GCN 92.81 / 98.43 is **Q**, reproduced by Patra et al. (2024), as the
CVPR footnote records. SPOTER\* and GCN-BERT\* are **R**. See section 14B for what
is missing from this block.

### 6.3 Rows present in the source record and omitted from Table 3

Trimming a comparison table is normal. Recording what was trimmed is what makes it
defensible. From `sec/tables/benchmark100.tex`:

| Corpus | Omitted row | Its score | Effect on our claims |
|---|---|---|---|
| WLASL100 | Pose-GRU | 46.51 | none — well below us |
| WLASL100 | SIGNGRAPH | 72.09 | none — pretraining-free, still 11.6 below us |
| WLASL100 | SignBERT(H+P) | 79.07 | none — pretrained, below us |
| MSASL100 | SignBERT(H+P) | 81.37 | none |
| MSASL100 | MSLU | 91.54 | none — pretrained, above us; its absence makes the pretrained block look *thinner*, not weaker |
| ASL-Cit100 / PUCP | Encoder-Only\* | 77.77 / 67.29 | none — that is our own ablation variant, and it is in Table 6 |
| LSA64 | Spike-HAR++ | 85.70 | none |
| LSA64 | SwC GR-MMixer | **98.75** | **ties us**, pretraining-free |
| LSA64 | **SiLT\*** | **98.75 / 100.00** | **ties us exactly, and it is a baseline we retrained** — see 14B |

---

## 7. Figure 3 — accuracy vs model size

Regenerated by `figures/regen_figures.py` because the CVPR original printed
"SignERT" on a bar and would have de-anonymised the submission. Values transcribed
from `images/Comparison/signert_accuracy_vs_size_notensemble.png`; I re-read that
original this session and confirmed every bar.

| Model | Params in figure | Top-1 | Source of the parameter count |
|---|---|---|---|
| PocketSign | 0.61M | 83.72 | measured (§2.1) |
| GCN-BERT\* | 1.80M | 60.15 | our estimate |
| SignBERT++ | 2.34M | 79.84 | our estimate, `2,342,170` |
| PoseTGCN\* | 3.60M | 55.43 | our estimate |
| SiLT\* | 11.27M | **63.18** | our estimate |
| SPOTER\* | 12.16M | **62.79** | our estimate |
| MSLU\* | 25.34M | 88.76 | our estimate |
| BEST\* | 47.24M | 77.91 | our estimate, `47,236,608 assuming 3 layers` |
| Uni-Sign\* | 973.46M | 92.24 | `973,459,584`, official, **full multi-task model** |

**Uni-Sign appears at two different sizes on purpose.** 973.46M is the whole
multi-task system; 587.75M is the encoder alone. Figure 3 uses the former,
Tables 1 and 4 use the latter. The figure caption says so.

**The figure and Table 3 disagree on SiLT vs SPOTER.** The figure has SiLT 63.18 /
SPOTER 62.79; the table has SiLT 62.79 / SPOTER 63.18. They are swapped. This is
inherited from the CVPR source, where the two files disagree with each other. One
of them is wrong and I cannot tell which from the material here — the primary
papers would settle it. Difference is 0.39 points and changes nothing, but the two
must be made to agree.

**"between 40 and 1600 times larger."** Only MSLU and Uni-Sign beat us in the
figure: 25.34/0.61 = 41.5 and 973.46/0.61 = 1596. ✔

**"between 20 and 33 points behind."** The pretraining-free models *in the figure*
are GCN-BERT (Δ23.6), PoseTGCN (Δ28.3), SiLT (Δ20.5), SPOTER (Δ20.9) — a range of
**20 to 28**. The 33 comes from ST-GCN (Δ32.9), which is in Table 3 but **not in the
figure**. Either say "in Table 3" or change 33 to 28.

---

## 8. Table 4 — cross-lingual transfer. This is the most delicate table in the paper.

### 8.1 Uni-Sign on LSA64 — **regime P, fully sound, verified**

Run: `/data/mauricio/UniSign/output/LSA64_ISLR_2000/log.txt`, 2,000 contiguous
epochs, `n_parameters: 587.747368` (millions).

| Selection rule | Epoch | Dev | Test |
|---|---|---|---|
| **max dev accuracy** | 33 | 99.38 | **96.56 ← reported** |
| min dev loss | 821 | 99.38 | 97.19 |
| min train loss | 1455 | 98.12 | 96.56 |
| best test over the run | 28 | 97.81 | 98.75 |
| last epoch | 1999 | 98.12 | 98.12 |

Split: 2,560 / 320 / 320 — **identical to ours**. This is a genuine like-for-like
comparison. The caption's remark that Uni-Sign's best epoch reaches 98.75 is
correct and survives a reviewer opening the log.

### 8.2 Uni-Sign on Peruvian — **regime P, and the number is not from a run we chose**

66.43 originates in `final-code/Paper/ACM_Multimedia___signERT-2.pdf`, Table 7 — an
ACM Multimedia 2026 submission, the temporal paper this one was split away from.
Its footnote reads: *"CSL pretrain → Peruvian finetune per Uni-Sign protocol.
ASL-pretrained checkpoint not publicly available."*

The underlying run is `/data/mauricio/UniSign/output/DGI305_ISLR_2000/log.txt`:

| Selection rule | Epoch | Dev | Test |
|---|---|---|---|
| max dev accuracy | 481 | 62.14 | **70.00** |
| max dev per-class | 64 | 61.43 | 62.86 |
| min dev loss | 73 | 60.71 | **67.14** |
| **min train loss** | 1561 | 57.86 | **66.43 ← the published number** |
| best test | 460 | 60.71 | 72.14 |
| last epoch | 1999 | 61.43 | 65.00 |

Test accuracy passes through exactly 66.43 in **228 of the 2,000 epochs**, ranging
50.71–72.14 with mean 65.34. **No validation-based rule produces 66.43.** The only
rule that lands on it is minimum *training* loss, which is not a validation gate.

**And the two sides of the row are different datasets:**

| | Uni-Sign side | PocketSign side |
|---|---|---|
| corpus | `DGI305AEC_SignERT` | `DGI_PUCP30_96` |
| glosses | **38** | **30** |
| clips | 931 | 715 |
| split | 651 / 140 / 140 | 500 / 108 / 107 |
| number | 66.43 | 74.77 |

The 30 are a strict subset of the 38. The eight dropped — `bien, adentro, escuchar,
uno, hoy, dos, caminar, que` — total exactly 216 clips (931 − 216 = 715). Nothing in
any config explains the choice, and it is not a size filter: `bien` (45 clips) and
`dos` (42) are among the largest classes in the corpus. A 30-way choice is easier
than a 38-way one, so the mismatch flatters us.

You deferred this deliberately. The prepared fix is unchanged and cheap:
`DGI_PUCP38_96-{Train,Val,Test}.hdf5` already exists at 651/140/140 in our pipeline
format (verified this session), so adding `"pucp38|DGI_PUCP38_96|38"` to the
`DATASETS` array in `run_table6_ablation.sh` is one line and roughly 2–2.5 h on one
GPU. That would give a like-for-like number against Uni-Sign's val-gated 70.00.
Expect it to come out **below** 74.77, because 38 classes is a harder task.

### 8.3 The derived quantities in Table 4

| Printed | Check |
|---|---|
| `+8.34` | 74.77 − 66.43 = 8.34 ✔ |
| `+2.19` | 98.75 − 96.56 = 2.19 ✔ |
| `962x fewer` | **loose.** 587,747,368 / 615,076 = **955.6**. The 962 comes from 587/0.61 using the rounded table values. The earlier CVPR figure of 979x came from 587/0.60. Print 956x, or say "over 900x" |
| `587M` | 587.75M, the encoder ✔ |
| `1,985 h Chinese SL` | **verified in the Uni-Sign paper itself** ✔ |

**Selection-rule mismatch.** Our side of Table 4 uses minimum validation loss.
Uni-Sign's LSA64 figure uses maximum validation accuracy, and its Peruvian figure
uses minimum training loss. Under a rule matched to ours, Uni-Sign would be **97.19
on LSA64** (Δ +1.56, not +2.19) and **67.14 on the 38-class Peruvian set**. Both
still lose to us. Stating the rule in the caption costs one sentence and removes the
objection entirely.

---

## 9. Latency (§5.3, Figure 4, Table 5)

Four targets. None of these are estimates; all are measured, all on WLASL100-trained
models.

| Target | Hardware | Source |
|---|---|---|
| Server GPU | NVIDIA A100 80GB | `sec/4_results.tex:132` |
| Server CPU | AMD EPYC 7662, 64-core, 1500–2154 MHz | `sec/4_results.tex:132` |
| Browser (WASM) | **the same EPYC server**, ONNX Runtime Web | `sec/4_results.tex:136` |
| Consumer laptop | Ryzen 7 5800HS + RTX 3060, input `[50, 96, 2]` | `sec/10_supplementary.tex:98` |

Read off `images/Comparison/inference_time_gpu_cpu_wasm_sorted.png` (re-read this
session, every bar confirmed):

| Model | Params | GPU | CPU | WASM |
|---|---|---|---|---|
| Encoder-Only | 0.54M | 0.86 | 3.26 | 2.27 |
| **PocketSign** | 0.61M | **1.14** | **3.60** | **2.36** |
| GCN-BERT | 1.80M | 2.43 | 9.27 | 10.02 |
| SiLT | 11.27M | 2.47 | 5.09 | 3.11 |
| SPOTER | 12.16M | 4.81 | 13.00 | 13.87 |
| Pose-TGCN | 3.60M | 7.10 | 28.28 | 19.64 |
| Uni-Sign | 587.75M | 36.00 | **200.69** | **no bar** |

And `images/Times/times_laptop.png` for Table 5 — 4.12/10.46, 5.02/10.55,
5.61/6.01, 11.19/18.15, 11.19/18.59, 16.64/19.33. All six pairs confirmed.

**Derived:** 200.69 / 3.60 = 55.7 → "56 times longer" ✔.

**Two things to be careful about:**

1. **WASM is not a separate device.** 3.60 ms native and 2.36 ms in-browser are the
   same EPYC machine measured two ways. §5.3 already says this. The browser being
   *faster* than native is a real ONNX-Runtime-Web effect, not a typo, but it will
   raise an eyebrow — the sentence explaining it is doing necessary work.
2. **"could not be loaded and run under the memory available to the page."** The
   source records that Uni-Sign has no WASM bar. It does **not** record a memory
   error message. The stated mechanism is an inference, not a logged fact. Safer:
   "it could not be run in the browser." At 587M x 4 B = 2.35 GB the inference is
   very likely right, but it is not something I can point at a log for.
3. **Uni-Sign was never measured on the laptop.** Table 5's caption says so. It is
   not a "does not fit" claim — 2.35 GB fits an RTX 3060's 12 GB.
4. The original CVPR latency plot rounds PocketSign to 0.60M; the regenerated one
   uses 0.61M, matching the exact 615,076. Nothing else changed but the model name.

**Raspberry Pi: correctly cut.** `times_rpi.png` / `times_raspberry.png` are the
same data under two legends, and the block was commented out of the CVPR
supplementary — never published, never attributed. The abstract's old "314 ms"
figure went with it. The point it was making (parameter count stops predicting
latency off a server) is carried by Table 5 instead, where GCN-BERT at 1.80M beats
us at 0.61M, 6.01 ms to 10.55 ms.

---

## 10. Table 6 — the gate ablation. **All twelve PUCP/LSA64 cells reproduced exactly.**

Re-read from `Results/checkpoints/t6_*/*/*/final_metrics.json`
(key `test_loss_Per-Inst Top-1`, i.e. test accuracy at minimum validation loss):

| Corpus | Variant | Measured | Paper | |
|---|---|---|---|---|
| PUCP | encoder_only | 63.55 | — | (Table 6 starts from the +PE row) |
| PUCP | encoder_only_pos | **67.29** | 67.29 | ✔ |
| PUCP | encoder_only_pos_attmap | **69.16** | 69.16 | ✔ |
| PUCP | cls_only | 64.49 | — | |
| PUCP | cls_only_pos | **68.22** | 68.22 | ✔ |
| PUCP | signert | **71.03** | 71.03 | ✔ |
| LSA64 | encoder_only | 95.00 | — | |
| LSA64 | encoder_only_pos | **99.06** | 99.06 | ✔ |
| LSA64 | encoder_only_pos_attmap | **99.06** | 99.06 | ✔ |
| LSA64 | cls_only | 97.50 | — | |
| LSA64 | cls_only_pos | **98.75** | 98.75 | ✔ |
| LSA64 | signert | **97.81** | 97.81 | ✔ |

WLASL100 and MSASL100 rows come from the CVPR record
(`sec/tables/ablation_model.tex`) and every value is present in the checkpoint
sweep — for WLASL100 all within `192-4-3-3-64-64` (0.61M) and for MSASL100 all
within `192-64-6-3-1024-64` (3.35M). **So each ablation is internally consistent:
the gate delta is never confounded with a size change.** That matters — it means
issue 14A does not contaminate Table 6.

**What "no gate" means.** The no-gate column is the **`+ Sinusoidal Positional
Encoding`** row, not the bare encoder. So the ablation isolates the gate against a
model that already has positional encoding — the honest comparison. The CVPR table
reports `+10.46` for WLASL100 because it measures from `CLS Token only` (73.26);
we measure from `CLS + PE` (74.42), giving 83.72 − 74.42 = **+9.30**. Both are
correct; ours is the stricter one.

Every delta re-derived: +6.97, +9.30, +4.09, +3.17, +1.87, +2.81, ±0.00, −0.94. ✔
"Helps in six of the eight settings" ✔ (six positive, one zero, one negative).

**Small wording point.** §5.4 says LSA64 configurations are "already between 97%
and 99%". Two of the four are 99.06, just above 99. Say "at or above 97.8%".

---

## 11. §5.4 — the gate analysis. **All five numbers reproduced exactly.**

Ground truth is **ASL-LEX 2.0** (Sehyr, Caselli, Cohen-Goldberg & Emmorey, 2021),
field `SignType.2.0`, from the project's official OSF repository, stored locally at
`data/asllex_signdata.csv`. The model was never given this label.

Reproduced by joining `idea_1/figures/asllex_*.csv` to ASL-LEX with the strict
matcher from `idea_1/rejoin_citizen.py` (lowercase alphanumerics, trailing variant
digits stripped), applied consistently to all three corpora:

| Corpus | Matched | Excluded as ambiguous | Used | One-handed | Two-handed | **AUC** | Paper |
|---|---|---|---|---|---|---|---|
| WLASL100 | 98/100 | 15 | **83** | 43 (mean 0.1094) | 40 (mean 0.2258) | **0.8907** | 83 signs, 0.89 ✔ |
| ASL-Citizen100 | 100/100 | 8 | **92** | 40 (0.2176) | 52 (0.2677) | **0.9072** | 92 signs, 0.91 ✔ |
| ASL-Citizen (full) | — | — | **2,519** | 967 (0.1842) | 1552 (0.1830) | **0.5072** | 2,519 signs, 0.51 ✔ |

Gate spread across signs (standard deviation of per-sign non-dominant-hand weight):
**0.0864** on WLASL100 and **0.0274** on ASL-Citizen 2731 — the paper's 0.086 and
0.027. ✔

"Ambiguous" means the gloss maps to ASL-LEX variants spanning both one- and
two-handed forms; those are excluded from the headline test rather than assigned.

> A note in case anyone reads the older working document. `idea_1/REPORT.md` gives
> WLASL100 as **84 signs, AUC 0.889**. That is the *earlier, looser* matcher. The
> paper uses the strict matcher, which is the one applied to all three corpora, and
> its 83 / 0.89 is correct. The two are not in conflict; the newer one is right.

**Region weights** (WLASL100, trained, region-dropout off) — supporting the
narrative sentences in §5.4.2:

| Region | Untrained | Trained | Between-sign variation |
|---|---|---|---|
| Body | 0.2495 | 0.3021 | 0.0166 |
| Left (non-dominant) hand | 0.2502 | 0.1635 | **0.0859 ← largest** |
| Right (dominant) hand | 0.2504 | **0.4428** | 0.0732 |
| Face | 0.2498 | 0.0917 | 0.0111 |

The untrained control sits at 0.2500 in all four regions, which is what makes the
trained numbers mean something.

**CANDY 0.012 vs PAINT 0.381** — a 31x ratio, from `idea_1/figures/asllex_check.csv`.
ASL-LEX labels CANDY `OneHanded` and PAINT `AsymmetricalSameHandshape`. ✔

**Figure 1's caption.** The plot's own legend reads "Untrained" and "Region drop
OFF", not "untrained and trained". The caption already says what the legend says.

---

## 12. Every `n/a` in the paper, explained

| Where | Cell | Why |
|---|---|---|
| Table 1 | SignBERT encoder params | Not reported by the authors; no public checkpoint we could size |
| Table 1 | BEST encoder params | Not reported by the authors. A 47.24M estimate exists (used in Figure 3) but assumes a 3-layer configuration we could not confirm, so it is not carried into Table 1 |
| Table 3 | SiLT top-5, WLASL100 | The source publication reports top-1 only |
| Table 3 | SPOTER top-5, WLASL100 | The source publication reports top-1 only |
| Table 3 | Uni-Sign top-5, WLASL100 and MSASL100 | Uni-Sign reports per-instance and per-class top-1; no top-5 |
| Figure 3 | SiLT\*, SPOTER\*, Uni-Sign\* top-5 bars | Same three gaps as above, drawn as "N/A" |
| Table 5 | Uni-Sign absent | **Never measured on the laptop.** Not a capacity claim — 2.35 GB fits an RTX 3060 |
| Figure 4 | Uni-Sign WASM bar absent | It could not be run in the browser. See §9 note 2 on what is and is not logged |
| Table 4 (earlier draft) | LSA64 dash for Uni-Sign | **Now filled: 96.56.** The dash was in the ACM MM source table; the LSA64 fine-tune has since completed and the number is real |

---

## 13. Everything in the paper that is a claim about the world rather than a number

For completeness, since these are the sentences a reviewer will push on:

| Claim | Basis |
|---|---|
| "more than 300 sign languages in active use" | Ethnologue-scale figure, uncited in the paper. Consider citing or softening to "hundreds" |
| "Uni-Sign fuses pose with RGB video, so an image backbone runs at inference" | Uni-Sign's own paper: its best results use pose+RGB; its comparison table has separate Pose and RGB columns and its top rows tick both ✔ |
| "sign languages differ in lexicon, phonology and grammar" | Standard in the linguistics literature; uncontroversial |
| "the video never leaves the device" | Follows from consuming keypoints rather than pixels, given browser-side pose estimation ✔ |
| "Ma et al. identify moving inference into the browser as the natural next step" | Cited work; not re-read this session |
| "HMA is pretraining-free" (its `✗` in Table 3) | SignBERT+ states HMA "directly optimize[s] on the target benchmark", using a hand statistical model rather than external sign data ✔ |

---

## 14. The seven issues, in full

### A — MSASL100 and ASL-Citizen100 were not produced by the 0.61M model  *(critical)*

The paper describes exactly one architecture: §3.3, "a three-layer transformer
encoder (d_model 192, 4 attention heads, feed-forward width 64)", **615,076
parameters**. The abstract, the introduction, all four contributions, Table 1,
Table 4, Table 5, both figures and the conclusion all say 0.61M.

The checkpoints behind two of Table 3's five headline rows are
`192-64-6-3-1024-64`: **six layers, feed-forward width 1024**. I loaded them:

```
MSASL100  84.94  ->  3,738,148 total - 384,000 buffer = 3,354,148 learnable
ASL-Cit   87.60  ->  3,738,148 total - 384,000 buffer = 3,354,148 learnable
```

which decomposes as `6 x 543,424 (layers) + 74,112 (gate) + 192 (CLS) + 19,300
(classifier) = 3,354,148` — exact. That is **5.45x the 615,076 the paper claims**.

This is not something the CVPR source hid. `sec/4_results.tex:55` says plainly:
*"To match dataset complexity, we scale the architecture: larger datasets
(ASL-Citizen, MSASL) use deeper models (6 layers, 64 heads, 1024-dim FFN), while
smaller ones (WLASL, LSA64, PUCP-DGI305) use lighter setups (3 layers, 4 heads,
64-dim FFN)."* That sentence did not survive into PocketSign, and §3.3's single
fixed architecture replaced it. **The PocketSign paper is less accurate than its
own source on this point.**

What the 0.61M model actually scores on those two corpora, taking the best run at
`192-4-3-3-64-64` across the whole record:

| Corpus | 0.61M best | 3.35M (reported) | Cost of honesty |
|---|---|---|---|
| MSASL100 | **81.77** | 84.94 | −3.17 |
| ASL-Citizen100 | **85.46** | 87.60 | −2.14 |

**Both still win their block.** On MSASL100 the pretraining-free baselines are
ST-GCN 59.84 and HMA 78.57, so 81.77 still leads by 3.2. On ASL-Citizen100 the
retrained baselines top out at GCN-BERT\* 83.03, so 85.46 still leads by 2.4. The
"leads on four of five, ties on the fifth" claim survives intact.

Three ways out, in my order of preference:

1. **Report the 0.61M numbers** (81.77, 85.46) so that the whole paper is one
   model. Costs 3.2 and 2.1 points, keeps every claim, and makes "0.61M" true
   without qualification. This is the strongest paper.
2. **Keep 84.94 / 87.60 and add a scaling sentence** to §4 restoring the CVPR
   disclosure, plus a column or footnote in Table 3 giving the parameter count per
   row. Honest, but it undercuts the headline: the paper's whole argument is
   accuracy *at 0.61M*, and two of five rows would no longer be at 0.61M.
3. **Drop the two corpora.** Loses the "five corpora, three sign languages"
   framing. Not worth it.

Note that Table 6 is unaffected — its MSASL100 rows are all at 3.35M and its
WLASL100 rows all at 0.61M, so no gate delta is confounded.

Also note **LSA64 is ambiguous**: 98.75/100.00 is reachable at 0.61M in ten result
files, but under the TSx3-Mixup regime the table's footnote names, only the
`192-4-6-6-1024-1024` run reaches it. Whichever way you resolve A, LSA64 should be
pinned to a specific run.

### B — SiLT\* ties us on LSA64 and is the row missing from that block  *(high)*

`sec/tables/benchmark100.tex:92`, in the LSA64 block:

```
SiLT*   98.75  100.00  98.75  100.00
```

Identical to our row, on all four metrics, and SiLT\* is a baseline **we retrained
ourselves** — a controlled comparison, not a quoted one. It appears in the
ASL-Citizen100 and PUCP-DGI305 blocks of Table 3 but not in the LSA64 block, which
instead shows ST-GCN, SPOTER\* and GCN-BERT\*.

§5.1 currently reads: *"our 98.75 against GCN-BERT's 98.44 is a difference of one
clip in 320."* With SiLT\* restored the sentence becomes *"SiLT matches us exactly
at 98.75"* — which is a **stronger** paper, not a weaker one, because §5.1 already
concedes LSA64 as a tie. Leaving out the one row that ties you, from the one corpus
you describe as a tie, is the kind of thing a reviewer finds and does not forget.

(`SwC GR-MMixer` also scores 98.75 on LSA64 and is also omitted, but it is a quoted
row, so its absence is more defensible.)

### C — Our own numbers disagree between Table 3 and Table 6  *(high)*

| Corpus | Table 3 | Table 6, gated CLS model | Gap |
|---|---|---|---|
| PUCP-DGI305 | **74.77** | **71.03** | 3.74 |
| LSA64 | **98.75** | **97.81** | 0.94 |

Both are the same model on the same corpus and the same test split. They come from
different runs: Table 3 from the CVPR record, Table 6 from the twelve `t6_*`
ablation runs, which used a different augmentation setting (`is_right_dominant=0`,
so horizontal flip stays enabled) and seed 379. WLASL100 and MSASL100 do not have
this problem — 83.72 and 84.94 appear identically in both tables.

The paper never mentions it. A careful reader will compare the two tables and find
the same model scoring two different numbers on Peru with nothing to explain it.
One sentence in the Table 6 caption fixes it: *"the ablation was run as a
self-contained sweep with flip augmentation enabled throughout, so its absolute
values differ slightly from Table 3; the comparison of interest is within each
pair of rows."*

### D — the Peruvian 38-vs-30 mismatch  *(high, deferred by you)*

Fully documented in §8.2. Unchanged since you set it aside.

### E — Table 4 mixes checkpoint-selection rules  *(medium)*

Documented in §8.3. Costs one caption sentence.

### F — Figure 3 and Table 3 swap SiLT and SPOTER  *(medium)*

Documented in §7. Both files in the CVPR source disagree; one is wrong; 0.39 points.

### G — the smaller ones  *(low)*

| | Fix |
|---|---|
| `962x` should be `956x` (587,747,368 / 615,076 = 955.6) | change two occurrences |
| "between 20 and 33 points behind" — the figure's range is 20 to 28 | change 33 to 28, or say "in Table 3" |
| Table 1 gives Uni-Sign a `✓` for Reconstruction; the source leaves it blank | clear the cell |
| "12 upper-body joints" — five of the twelve are head landmarks | "12 body and head landmarks" |
| §5.4 "between 97% and 99%" — two LSA64 values are 99.06 | "at or above 97.8%" |
| WLASL2000's test split has 1,999 of the 2,000 signs | leave the table; know it if asked |
| "could not be loaded ... under the memory available to the page" states a mechanism we did not log | "could not be run in the browser" |

### H — the gate averaged padded frames  *(medium — code fixed 2026-08-26)*

**What it was.** Clips have different lengths (4 to 52 frames in the PUCP test
split). `collate_fn` pads the short ones to the batch maximum with
`pad_sequence(..., padding_value=0)`, and the dataset has already subtracted 0.5
from every real coordinate (`dataset.py:199`), so **a padded frame is a pose at the
body centre, not an absent one**. The encoder is told to ignore those positions
via `padding_mask` — but the gate is computed *before* the mask is used, and it
averaged them in:

```python
mask = self.importance_predictor(x.mean(dim=1, keepdim=True))   # over the padded length
```

**Consequence.** The same clip received different gate values depending on which
clips shared its batch. One 16-frame clip, model unchanged:

| padded to | max change in gate | max change in logits |
|---|---|---|
| 16 (its true length) | — | — |
| 32 | 0.146 | 0.233 |
| 52 | 0.234 | 0.418 |
| 300 (`MAX_SEQ_TRAINING`) | 0.426 | 1.014 |

On the PUCP test set, reshuffling only the batch grouping moved top-1 by up to
**1.87 points** — against gate-ablation deltas of +2.81 and +1.87. The reported
figure sat inside that band rather than being a fixed property of the model.

**The same defect appeared a second time** in the mean-pooling readout of the
three `encoder_only*` variants (`x = x.mean(dim=1)` after the encoder), which
averaged the encoder's outputs at padded positions into the classification vector.

**The fix.** `Src/signert/models/others/utils/pooling.py` adds `masked_mean()`,
which excludes padded positions using the `padding_mask` the encoder already
receives. Applied in four places:

| File | What now uses `masked_mean` |
|---|---|
| `models/signert.py` | the gate |
| `models/others/encoder_only_pos_attmap.py` | the gate **and** the readout |
| `models/others/encoder_only.py` | the readout |
| `models/others/encoder_only_pos.py` | the readout |

Zero new parameters (615,076 unchanged). `cls_only` and `cls_only_pos` were never
affected — they read a CLS token, not a mean.

`--legacy_pad_pooling=1` (constructor kwarg `mask_padding=False`) restores the old
behaviour for reproducing pre-fix checkpoints. Originals kept as `*.prepadfix.bak`.

**Verified.** Padding a clip to 24 / 32 / 52 / 100 / 300 frames now changes the gate
by exactly `0.000e+00` and the logits by `7e-07` (float32 attention rounding). Across
all twelve Table 6 checkpoints, batch-shuffle spread is **0.00 on every row**.

**What still needs doing.** The checkpoints were *trained* under the old behaviour,
so evaluating them under the fix is a train/test mismatch. The main model is
unaffected or slightly better — `t6_pucp_signert` goes 70.09 → **71.03**, which is
the paper's own number, now reproducible deterministically; `t6_lsa64_signert`
97.81 → 98.12. But the mean-pooling variants degrade, badly in one case:

| Run | paper | legacy eval | fixed eval |
|---|---|---|---|
| `t6_pucp_encoder_only` | 63.55 | 62.62 | 57.94 |
| `t6_pucp_encoder_only_pos` | 67.29 | 67.29 | **56.07** |
| `t6_pucp_encoder_only_pos_attmap` | 69.16 | 70.09 | 66.36 |
| `t6_lsa64_encoder_only_pos` | 99.06 | 99.06 | 96.88 |

**Table 6 therefore needs the twelve runs retrained under the fixed code** before
its numbers can be quoted alongside the released implementation. Roughly 4–5 h on
one free A100. Nothing else in the paper depends on it: Table 3's PocketSign rows
come from separate runs, and §5.4's gate analysis reads gates per clip.

---

## 15. Reproducing this audit

```bash
cd /home/va0906/SignBer/final-code
PY=/data/va0906/envs/signert_env/bin/python

# splits and keypoints
$PY -c "import h5py;f=h5py.File('/data/cristian/paper_2025/SL_ConnectingPoints/split/WLASL100_96-Train.hdf5');print(len(f))"
$PY -c "import pandas as pd;print(pd.read_csv('Data/points_96.csv').Section.value_counts())"

# parameter count of any checkpoint (subtract positional_encoder.pe)
$PY -c "
import torch;sd=torch.load('<path>.pth',map_location='cpu',weights_only=False)['model_state_dict']
print(sum(v.numel() for v in sd.values())-sum(v.numel() for k,v in sd.items() if 'positional_encoder' in k))"

# any of our accuracies, from the per-gloss CSV
$PY -c "
import pandas as pd;d=pd.read_csv('<path>/df_merged_best_test_loss.csv')
print(100*d.test_loss_n_success.sum()/d.test_loss_n_total.sum())"

# the gate ablation
$PY collect_table6.py

# Uni-Sign, any selection rule
$PY -c "
import json;R=[json.loads(l) for l in open('/data/mauricio/UniSign/output/LSA64_ISLR_2000/log.txt') if l.strip()]
r=max(R,key=lambda x:x['dev_top1_acc_pi']);print(r['epoch'],r['dev_top1_acc_pi'],r['test_top1_acc_pi'])"
```

The ASL-LEX join is `idea_1/rejoin_citizen.py`; point its `GATES` constant at
`figures/asllex_check.csv` or `figures/asllex_citizen100.csv` to reproduce the
WLASL100 and ASL-Citizen100 AUCs with the same strict matcher.

---

## 16. Sources consulted for third-party numbers

- Li, Zhou, Zhao, Wu, Hu & Li. *Uni-Sign: Toward Unified Sign Language Understanding
  at Scale.* ICLR 2025. arXiv:2501.15187. — 1,985 h CSL-News; WLASL100 92.24;
  MSASL100 93.26; and its comparison table, which independently confirms our
  ST-GCN 50.78, BEST 77.91, SignBERT+ 79.84, MSLU 88.76 on WLASL100 and BEST 80.98,
  SignBERT+ 84.94 on MSASL100.
- Hu, Zhao, Zhou, Wang & Li. *SignBERT: Pre-Training of Hand-Model-Aware
  Representation for Sign Language Recognition.* ICCV 2021. — MSASL100 ST-GCN
  59.84 / 82.03.
- Zhou et al. *Scaling up Multimodal Pre-training for Sign Language Understanding.*
  TPAMI 2025, DOI 10.1109/TPAMI.2025.3599313 (MSLU).
- Sehyr, Caselli, Cohen-Goldberg & Emmorey. *ASL-LEX 2.0.* 2021, official OSF
  repository — the handedness ground truth.

All 26 works cited in the paper were previously checked against Crossref, OpenAlex,
DBLP, arXiv and the publishers' records; every one is real, and five entries with
wrong page ranges, a wrong SignBERT attribution and a malformed author list were
corrected in `main.bib`.
