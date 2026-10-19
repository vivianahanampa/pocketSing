p = "pocketsign.tex"; s = open(p).read()
E = []
def r(a, b): E.append((a, b))
# ---- preamble: Uni-Sign values on PUCP-132 + pending macros ----
r("""% ---- Uni-Sign on the 30-gloss PUCP-DGI305 partition (Table 3, Section 5.1) ----
% Final values of the 2,000-epoch fine-tune (Pocket-sign/Results/unisign_dgi30/log.txt):
% checkpoint rule of the paper (min 80-epoch moving average of validation loss) = epoch 97.
\\newcommand{\\UniThirty}{74.77}      % test top-1 at that checkpoint
\\newcommand{\\UniThirtyPC}{77.09}    % per-class top-1 at that checkpoint
\\newcommand{\\UniThirtyLo}{66.36}    % lowest of the other three rules (single-epoch minimum)
\\newcommand{\\UniThirtyHi}{83.18}    % highest of the other three rules (last epoch)""",
"""% ---- VERSION 7: Uni-Sign on PUCP-132 (Table 3, Section 5.1); macro names kept from version 5 ----
% 20-epoch fine-tune (paper_132_signal/pucp_132/unisign_pose_log.txt): the 80-epoch window covers the whole run,
% so the rule is the single-epoch minimum of validation loss = epoch 14.
\\newcommand{\\UniThirty}{80.64}      % test top-1 at that checkpoint
\\newcommand{\\UniThirtyPC}{77.26}    % per-class top-1 at that checkpoint
\\newcommand{\\UniThirtyLo}{80.64}    % lowest of the three rules (single-epoch minimum)
\\newcommand{\\UniThirtyHi}{81.38}    % highest of the three rules (best validation accuracy = last epoch, epoch 19)""")
r("\\newcommand{\\UniThirtySpread}{\\pgfmathprintnumber[fixed,precision=0]{\\UniThirtySpreadRaw}}",
  "\\newcommand{\\UniThirtySpread}{\\pgfmathprintnumber[fixed,precision=2]{\\UniThirtySpreadRaw}}")
r("\\pgfmathsetmacro{\\DeltaThirtyRaw}{72.90-\\UniThirty}", "\\pgfmathsetmacro{\\DeltaThirtyRaw}{81.91-\\UniThirty}")
r("\\newcommand{\\cmark}{\\ding{51}}", """% ---- VERSION 7: PUCP-132 values still training (red in the PDF). Runs: final-code/Results/checkpoints/p132_*,
% Pocket-sign/Results/checkpoints/p132_pocket6k_s*; job lists Pocket-sign/scripts/jobs_p132*.txt ----
\\newcommand{\\pend}[1]{\\textcolor{red}{\\textbf{[#1]}}}
\\newcommand{\\PSpoterT}{\\pend{??}}\\newcommand{\\PSpoterF}{\\pend{??}}  % Table 4, mean +- std over seeds 379-381, and top-5 mean
\\newcommand{\\PSiltT}{\\pend{??}}\\newcommand{\\PSiltF}{\\pend{??}}
\\newcommand{\\PGcnT}{\\pend{??}}\\newcommand{\\PGcnF}{\\pend{??}}
\\newcommand{\\PPocketT}{\\pend{??}}\\newcommand{\\PPocketF}{\\pend{??}}
\\newcommand{\\PLead}{\\pend{lead}}              % PocketSign minus best baseline, three-seed means
\\newcommand{\\PLeadCount}{\\pend{three}}        % corpora on which PocketSign leads (of five)
\\newcommand{\\PStability}{\\pend{seed-stability sentence for PUCP-132}}
\\newcommand{\\PSeedsSix}{\\pend{s380, s381}}    % PocketSign 6,000-epoch seeds 380/381
\\newcommand{\\PSeedSpan}{\\pend{span}}          % range of the three PocketSign seeds
\\newcommand{\\PLeadHolds}{\\pend{holds / does not hold over three seeds for every model}}
\\newcommand{\\PTmp}{\\pend{??}}\\newcommand{\\PTmpg}{\\pend{??}}\\newcommand{\\PTmpD}{\\pend{??}}   % Table 6, seed 379
\\newcommand{\\PTcls}{\\pend{??}}\\newcommand{\\PTclsg}{\\pend{??}}\\newcommand{\\PTclsD}{\\pend{??}}
\\newcommand{\\PGateCount}{\\pend{six}}           % settings (of eight) where the gate helps
\\newcommand{\\PGateNoHelp}{\\pend{The two settings where it does not help are both on LSA64 ($\\pm0.00$ and $-0.94$), where every configuration is already between 97.8\\% and 99.1\\%.}}
\\newcommand{\\PKpDrop}{\\pend{??}}\\newcommand{\\PKpMean}{\\pend{??}}\\newcommand{\\PSeedMean}{\\pend{??}}   % face removal, three seeds each
\\newcommand{\\PAugFull}{\\pend{??}}\\newcommand{\\PAugNone}{\\pend{??}}\\newcommand{\\PAugNoneCost}{\\pend{??}}
\\newcommand{\\PAugNoTempCost}{\\pend{??}}\\newcommand{\\PAugNoSpatCost}{\\pend{??}}\\newcommand{\\PAugMix}{\\pend{??}}\\newcommand{\\PAugDrop}{\\pend{??}}
\\newcommand{\\PAugDriver}{\\pend{driven mostly by the temporal / spatial transforms}}
\\newcommand{\\cmark}{\\ding{51}}""")
# ---- abstract ----
r("it is 2.19 points ahead on Argentinian and within seed variation on Peruvian, two clips apart under one checkpoint rule for both. Against pretraining-free baselines, retrained in the same pipeline on four of five corpora, it leads on three, on Peruvian by 10.90 points over three seeds.",
  "it is 2.19 points ahead on Argentinian and within seed variation on Peruvian, 1.27 points apart under one checkpoint rule for both. Against pretraining-free baselines, retrained in the same pipeline on four of five corpora, it leads on \\PLeadCount, on Peruvian by \\PLead{} points over three seeds.")
r("The gate helps in six of eight configurations, by up to 9.3 points,", "The gate helps in \\PGateCount{} of eight configurations, by up to 9.3 points,")
# ---- contributions ----
r("three of five corpora, each lead measured in one shared pipeline, including Peruvian Sign Language by 10.90 points over three seeds",
  "\\PLeadCount{} of five corpora, each lead measured in one shared pipeline, including Peruvian Sign Language by \\PLead{} points over three seeds")
r("within seed variation on Peruvian, two clips apart on the same 107 test clips, under one checkpoint rule for both",
  "within seed variation on Peruvian, 1.27 points apart on the same 940 test clips, under one checkpoint rule for both")
r("read off after training. It helps in six of the eight configurations we", "read off after training. It helps in \\PGateCount{} of the eight configurations we")
# ---- method / training ----
r("Clips enter at full length ($T$ from 3 to 505 frames).", "Clips enter at full length ($T$ from 1 to 683 frames).")
r("Removing augmentation entirely costs 12.15 accuracy points on PUCP-DGI305, driven mostly by the temporal transforms rather than the spatial ones. Region dropout helps on average, by 2.8 points over three seeds, although in that 2{,}000-epoch ablation the seeds with region dropout span 7.5 points, so a single run can point the other way.",
  "Removing augmentation entirely costs \\PAugNoneCost{} accuracy points on PUCP-132, \\PAugDriver. Region dropout changes the result by \\PAugDrop{} in the same 2{,}000-epoch ablation.")
# ---- datasets ----
r("\\caption{Corpora used in this work. PUCP-DGI305 and LSA64 have the smallest\nvocabularies and cover the two low-resource sign languages this paper targets.}",
  "\\caption{Corpora used in this work. LSA64 and PUCP-132 cover the two low-resource sign languages this paper targets.}")
r("PUCP-DGI305     &   500 &   108 &   107 &   30 & Peruvian \\\\", "PUCP-132        &  4048 &   939 &   940 &  132 & Peruvian \\\\")
r("MSASL100, ASL-Citizen100, LSA64 and PUCP-DGI305. Table~\\ref{tab:datasets} gives their splits.", "MSASL100, ASL-Citizen100, LSA64 and PUCP-132. Table~\\ref{tab:datasets} gives their splits.")
r("LSA64~\\cite{ronchetti2023lsa64} is Argentinian;\nPUCP-DGI305 is Peruvian: 715 isolated-sign clips of 30 glosses, cut from annotated videos of the PUCP-305 corpus~\\cite{pucp305} and of the Aprendo en Casa interpretation corpus~\\cite{bejarano2022perusil}.",
  "LSA64~\\cite{ronchetti2023lsa64} is Argentinian: 3{,}200 clips of 64 signs, each performed five times by each of ten signers wearing coloured gloves;\nPUCP-132 is Peruvian: 5{,}927 isolated-sign clips of 132 glosses, joining a studio recording of 100 signs, each performed once by each of 50 signers, with 931 clips of 38 glosses cut from annotated videos of the PUCP-305 corpus~\\cite{pucp305} and of the Aprendo en Casa interpretation corpus~\\cite{bejarano2022perusil}; the six glosses the two share form one class each.")
r("For PUCP-DGI305 we use a stratified 70/15/15 split; it is signer-dependent, since its few signers appear in every partition, which makes it easier than a signer-independent split.",
  "For PUCP-132 the studio clips are split by signer, 34 signers for training, 8 for validation and 8 for test, and the PUCP-305 and Aprendo en Casa clips by a stratified 70/15/15 split; the latter is signer-dependent, since their few signers appear in every partition.")
r("controlled on WLASL100, ASL-Citizen100, PUCP-DGI305 and LSA64,", "controlled on WLASL100, ASL-Citizen100, PUCP-132 and LSA64,")
# ---- Table 3 + text ----
r(" & & \\textbf{LSA64} & \\textbf{PUCP-DGI305} \\\\\n\\textbf{Method} & \\textbf{Params} & 64 signs, 320 & 30 signs, 107 \\\\",
  " & & \\textbf{LSA64} & \\textbf{PUCP-132} \\\\\n\\textbf{Method} & \\textbf{Params} & 64 signs, 320 & 132 signs, 940 \\\\")
r("\\textbf{PocketSign (ours)} & \\textbf{0.61M} & \\textbf{99.69} & 72.90 \\\\", "\\textbf{PocketSign (ours)} & \\textbf{0.61M} & \\textbf{99.69} & \\textbf{81.91} \\\\")
r("Per-class, Pocket / Uni & & 99.69 / 97.50 & 79.49 / \\UniThirtyPC{} \\\\", "Per-class, Pocket / Uni & & 99.69 / 97.50 & 80.98 / \\UniThirtyPC{} \\\\")
r("\\emph{(ii)} On Peruvian Sign Language the comparison is on the 107 test clips of PUCP-DGI305, the same split as Table~\\ref{tab:benchmarks}: Uni-Sign reaches \\UniThirty\\% against our 72.90\\%, two clips apart. Uni-Sign's own score moves by more than that gap with the checkpoint rule, and against its best-validation checkpoint the paired gap is nine clips ($p = 0.06$, Appendix~\\ref{sec:appendix-training}), so on this corpus the honest reading is within seed variation, not a ranking.",
  "\\emph{(ii)} On Peruvian Sign Language the comparison is on the 940 test clips of PUCP-132, the same split as Table~\\ref{tab:benchmarks}: Uni-Sign reaches \\UniThirty\\% against our 81.91\\%, 12 clips apart. Against its best-validation checkpoint the paired gap is four clips ($p = 0.75$, Appendix~\\ref{sec:appendix-training}), so on this corpus the honest reading is within seed variation, not a ranking.")
r("counts every sign the same instead of every clip, and there PocketSign is\nslightly ahead: Uni-Sign gets more clips right, PocketSign more signs.",
  "counts every sign the same instead of every clip, and there the gap is\nlarger, 80.98 against \\UniThirtyPC\\%.")
# ---- Table 4 ----
r("on PUCP-DGI305 these rows and PocketSign are the mean $\\pm$ standard deviation over three seeds.", "on PUCP-132 these rows and PocketSign are the mean $\\pm$ standard deviation over three seeds.")
r("""\\multicolumn{4}{c}{\\textit{PUCP-DGI305 (Peruvian, 30 signs)}} \\\\
\\midrule
GCN-BERT$^{*}$~\\cite{tunga2021pose} & \\xmark & 33.3{\\scriptsize$\\pm$11.2} & 59.5 \\\\
SPOTER$^{*}$~\\cite{bohavcek2022sign} & \\xmark & 50.8{\\scriptsize$\\pm$16.6} & 69.2 \\\\
SiLT$^{*}$~\\cite{luna2023interpreting} & \\xmark & 61.1{\\scriptsize$\\pm$3.3} & 77.3 \\\\
\\textbf{PocketSign (ours)} & \\xmark & \\textbf{72.0}{\\scriptsize$\\pm$0.9} & \\textbf{86.6} \\\\""",
"""\\multicolumn{4}{c}{\\textit{PUCP-132 (Peruvian, 132 signs)}} \\\\
\\midrule
GCN-BERT$^{*}$~\\cite{tunga2021pose} & \\xmark & \\PGcnT & \\PGcnF \\\\
SPOTER$^{*}$~\\cite{bohavcek2022sign} & \\xmark & \\PSpoterT & \\PSpoterF \\\\
SiLT$^{*}$~\\cite{luna2023interpreting} & \\xmark & \\PSiltT & \\PSiltF \\\\
\\textbf{PocketSign (ours)} & \\xmark & \\PPocketT & \\PPocketF \\\\""")
r("PocketSign leads on three of the five corpora: Peruvian Sign Language by 10.90 points over three seeds, WLASL100 by 2.33 and Argentinian Sign Language by 1.25. On Peruvian it is also the only stable model: its seeds lie within two points, while SPOTER$^{*}$ and GCN-BERT$^{*}$ swing by 31 and 21.",
  "PocketSign leads on \\PLeadCount{} of the five corpora: Peruvian Sign Language by \\PLead{} points over three seeds, WLASL100 by 2.33 and Argentinian Sign Language by 1.25. \\PStability")
# ---- Table 6 + gate text ----
r("(seed 379 except where marked $^{\\dagger}$; 2{,}000-epoch budget for PUCP-DGI305 and LSA64), so absolute values differ from that table. $^{\\dagger}$Mean of three seeds; the gate improves every seed under both readouts.",
  "(seed 379; 2{,}000-epoch budget for PUCP-132 and LSA64), so absolute values differ from that table.")
r("PUCP-DGI305$^{\\dagger}$ & 66.98 & 71.03 & $+4.05$ & 65.73 & \\textbf{70.72} & $\\mathbf{+4.99}$ \\\\", "PUCP-132 & \\PTmp & \\PTmpg & \\PTmpD & \\PTcls & \\PTclsg & \\PTclsD \\\\")
r("It helps in six of the eight settings, by as much as $+9.30$ points on WLASL100 with the CLS token and $+6.97$ under mean pooling. The two settings where it does not help are both on LSA64 ($\\pm0.00$ and $-0.94$), where every configuration is already between 97.8\\% and 99.1\\%.",
  "It helps in \\PGateCount{} of the eight settings, by as much as $+9.30$ points on WLASL100 with the CLS token and $+6.97$ under mean pooling. \\PGateNoHelp")
r("removes most of the benefit: 68.22\\% on PUCP-DGI305, exactly the no-gate score at the same seed (71.03\\% with the per-clip gate), and 77.91\\% on WLASL100 against 74.42\\% without a gate and 83.72\\% with the per-clip gate. Giving the gate's 74{,}112 parameters to the feed-forward layers instead reaches 75.19\\% on WLASL100, 8.5 points below the gate; on PUCP-DGI305 it matches the gate on average (71.03 against 70.72\\% over three seeds) with six times the seed spread (3.24 against 0.54). The gain comes from computing the weighting per clip; on the smallest corpus it is mainly stability.",
  "removes most of the benefit: 77.91\\% on WLASL100 against 74.42\\% without a gate and 83.72\\% with the per-clip gate. Giving the gate's 74{,}112 parameters to the feed-forward layers instead reaches 75.19\\% on WLASL100, 8.5 points below the gate. The gain comes from computing the weighting per clip.")
r("trained without the 42 face keypoints, the model loses 9.3 points on PUCP-DGI305.)", "trained without the 42 face keypoints, the model loses \\PKpDrop{} points on PUCP-132.)")
# ---- limitations / conclusions ----
r("\\item \\textbf{The low-resource test sets are small.} PUCP-DGI305 has 107 test\n      clips and LSA64 320, so margins there are read over seeds: PocketSign's\n      three PUCP-DGI305 seeds span 71.03--72.90 and its four LSA64 seeds\n      98.12--99.69. The 10.90-point Peruvian lead holds over three seeds for\n      every model;",
  "\\item \\textbf{The low-resource test sets are small.} PUCP-132 has 940 test\n      clips and LSA64 320, so margins there are read over seeds: PocketSign's\n      three PUCP-132 seeds span \\PSeedSpan{} and its four LSA64 seeds\n      98.12--99.69. The \\PLead-point Peruvian lead \\PLeadHolds;")
r("\\item \\textbf{The transfer comparison uses one pretrained system and a small Peruvian test set.} Uni-Sign is the largest and most recent; another pretraining corpus might transfer better into these languages. On PUCP-DGI305 the two are within seed variation",
  "\\item \\textbf{The transfer comparison uses one pretrained system.} Uni-Sign is the largest and most recent; another pretraining corpus might transfer better into these languages. On PUCP-132 the two are within seed variation")
r("It leads every pretraining-free pose model we compare against on three of five corpora, across three sign languages, including Peruvian Sign Language by 10.90 points over three seeds.",
  "It leads every pretraining-free pose model we compare against on \\PLeadCount{} of five corpora, across three sign languages, including Peruvian Sign Language by \\PLead{} points over three seeds.")
r("It helps in six of the eight configurations we tried, by up to 9.3 accuracy points,", "It helps in \\PGateCount{} of the eight configurations we tried, by up to 9.3 accuracy points,")
# ---- appendix ----
r("$3\\times10^{-4}$, batch size 8) for 2{,}000 epochs on each target, and scored\nunder the same checkpoint rule from its per-epoch log.",
  "$3\\times10^{-4}$, batch size 8) for 2{,}000 epochs on LSA64 and for its published 20 epochs on PUCP-132, and scored\nunder the same checkpoint rule from its per-epoch log; for the 20-epoch run the averaging window covers the whole run, so there we take the single-epoch minimum of validation loss.")
r("A 6{,}000-epoch budget takes 2.4\\,h on PUCP-DGI305, 2.7\\,h on LSA64,", "A 6{,}000-epoch budget takes 3.8\\,h on PUCP-132, 2.7\\,h on LSA64,")
r("99.69\\% on LSA64 and 71.96 and 71.03\\% on PUCP-DGI305 (72.90\\% in\nTable~\\ref{tab:transfer}).", "99.69\\% on LSA64 and \\PSeedsSix{} on PUCP-132 (81.91\\% in\nTable~\\ref{tab:transfer}).")
r("\\UniThirtyLoT{} to \\UniThirtyHiT\\% on PUCP-DGI305, a \\UniThirtySpread-point range on 107 test clips. The face-keypoint figure of Section~\\ref{sec:gate_results} is 65.11\\% for PocketSign on the 54 body and hand keypoints against a 74.45\\% three-seed mean with all 96 (2{,}000-epoch budget).",
  "\\UniThirtyLoT{} to \\UniThirtyHiT\\% on PUCP-132, a \\UniThirtySpread-point range on 940 test clips. The face-keypoint figure of Section~\\ref{sec:gate_results} is \\PKpMean{} for PocketSign on the 54 body and hand keypoints against a \\PSeedMean{} three-seed mean with all 96 (2{,}000-epoch budget).")
r("on PUCP-DGI305 it wins 5 and loses 14, $-8.41$ points, interval $-16.8$ to $-0.9$, $p = 0.064$", "on PUCP-132 it wins 47 and loses 43, $+0.43$ points, interval $-1.6$ to $+2.3$, $p = 0.75$")
r("On PUCP-DGI305 at a 2{,}000-epoch budget, where the full recipe reaches 71.96\\% in the reference run (seed 379), removing all augmentation costs 12.15 points (59.81\\%), removing the temporal transforms 8.41 and the spatial transforms 3.74; removing mixup changes the result by less than one point (72.90\\%). Region dropout is the one place where a single run misleads: without it one run reached 74.77\\%, but over three seeds the runs average 74.45\\% with region dropout (70.09, 75.70, 77.57) against 71.65\\% without it (71.03, 71.03, 72.90), and that three-seed result is the one we rely on.",
  "On PUCP-132 at a 2{,}000-epoch budget, where the full recipe reaches \\PAugFull{} in the reference run (seed 379), removing all augmentation costs \\PAugNoneCost{} points (\\PAugNone), removing the temporal transforms \\PAugNoTempCost{} and the spatial transforms \\PAugNoSpatCost; removing mixup changes the result by \\PAugMix{} and removing region dropout by \\PAugDrop.")
bad = []
for a, b in E:
    c = s.count(a)
    if c != 1: bad.append((c, a[:90])); continue
    s = s.replace(a, b)
if bad:
    for c, a in bad: print("MATCHES", c, "::", a)
else:
    open(p, "w").write(s); print("applied", len(E), "edits")
