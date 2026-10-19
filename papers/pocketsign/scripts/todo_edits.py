"""VISAPP revision TODO (2026-10-09): Phase 1 and Phase 2 text edits, with Viviana's answers. Each replacement must match once."""
p = "pocketsign.tex"; s = open(p).read(); E = []
def r(a, b): E.append((a, b))
# ---------- abstract ----------
r("We compare it with a 587M-parameter system pretrained on 1{,}985 hours of Chinese Sign Language",
  "We compare it with a 587M-parameter system (582M of it the mT5-Base language model it runs at inference) pretrained on 1{,}985 hours of Chinese Sign Language")
r("10.6\\,ms on a laptop CPU, and 2.4\\,ms in a browser. The gate helps in \\PGateCount{} of eight configurations, by up to 9.3 points, and",
  "10.6\\,ms on a laptop CPU, and 3.4\\,ms in a browser. The gate helps in \\PGateCount{} of eight configurations, by up to 9.3 points where clips per sign are fewest and, with the CLS readout PocketSign uses, within seed variance on the two target languages, and")
# ---------- Table 1 ----------
r("& \\textbf{External} & \\multicolumn{3}{c}{\\textbf{Pretraining objective}} & \\textbf{Encoder} \\\\", "& \\textbf{External} & \\multicolumn{3}{c}{\\textbf{Pretraining objective}} & \\textbf{Params at} \\\\")
r("\\textbf{Model} & \\textbf{data} & Recog. & Reconstr. & Generative & \\textbf{params (M)} \\\\", "\\textbf{Model} & \\textbf{data} & Recog. & Reconstr. & Generative & \\textbf{inference (M)} \\\\")
# ---------- introduction ----------
r("reaches 92.2\\% top-1 accuracy by fusing pose with RGB video, after generative", "reaches 92.2\\% top-1 accuracy with pose alone (92.3\\% when RGB is fused), after generative")
r("and into Peruvian it is ahead by only 2.13 points, at 956 times the size.", "and into Peruvian it is ahead by only 2.13 points, at 956 times the size (almost all of it the mT5-Base language model; Table~\\ref{tab:pretrained}).")
r("tried, by up to 9.3 accuracy points, and the weighting it learns tracks a", "tried, by up to 9.3 accuracy points at the smallest per-sign training set (with the CLS readout, its effect on the target languages is within seed variance), and the weighting it learns tracks a")
# ---------- related work ----------
r(" SL-GCN, the skeleton stream of SAM-SLR~\\cite{jiang2021samslr}, is the strongest pretraining-free pose model on the larger WLASL vocabularies.", "")
r("Our gate differs because it acts on the raw coordinates before any layer, so each weight still belongs to a keypoint.",
  "Our gate differs because it acts on the raw coordinates before any layer, so each weight still belongs to a keypoint. It is a squeeze-and-excitation-style feature weighting~\\cite{hu2018squeeze} applied to the raw input coordinates and conditioned on the clip's mean pose.")
r("Reporting one indicator is unsafe,", "Reporting one indicator is insufficient,")
# ---------- method ----------
r("Each coordinate is normalised to $[0,1]$. A clip is therefore a tensor $[T, 96, 2]$, flattened to $[T, 192]$. Clips enter at full length ($T$ from 1 to 683 frames).",
  "Each coordinate is divided by the frame width or height, so it lies in $[0,1]$ inside the frame, and hand keypoints the estimator reports with low confidence are set to zero. A clip is therefore a tensor $[T, 96, 2]$, flattened to $[T, 192]$. Clips enter at full length ($T$ from 1 to 683 frames; two PUCP-132 clips cut from continuous signing have a single frame).")
r("RTMPose labels the two hands left and right; we take the right hand as the dominant hand.", "RTMPose labels the two hands left and right; we take the right hand as the dominant hand and do not mirror left-handed signers.")
r("feed-forward width 64, pre-norm, dropout 0.3), and the token's output row is", "feed-forward width 64, pre-norm, dropout 0.3, no final layer normalisation), and the token's output row is")
# ---------- experimental setup ----------
r("joining a studio recording of 100 signs, each performed once by each of 50 signers, with 931 clips",
  "joining a studio recording of 100 signs, each performed once by each of 50 signers (four of its 5{,}000 clips are missing), with 931 clips")
r("the latter is signer-dependent, since their few signers appear in every partition.",
  "the latter is signer-dependent, since their few signers appear in every partition. The studio recording is new; all its signers gave informed consent, and it will be released on acceptance, together with the code, the weights and the ONNX export.")
r("publication and uses that paper's own pose extractor and keypoint set. The pretraining-free comparisons are controlled on WLASL100, ASL-Citizen100, PUCP-132 and LSA64, and against published numbers on MSASL100.",
  "publication and uses that paper's own pose extractor and keypoint set. The pretraining-free comparisons are controlled on WLASL100, ASL-Citizen100, PUCP-132 and LSA64, and against published numbers on MSASL100. Pose-TGCN$^{*}$ was run on WLASL100 only.")
# ---------- Section 5.1 ----------
r("\\UniCSL{} from its per-epoch log; we fixed that rule before running any comparison",
  "\\UniCSL{} from its per-epoch log, where checkpoint selection uses validation loss only; we fixed that rule before running any comparison")
r("training clips, \\UniCSL{} reaches 96.25\\% against our 98.75\\% on the identical\npartition. We trained PocketSign several times and it is never below \\UniCSL{}; paired on the same 320 clips against \\UniCSL's saved best-validation checkpoint, our seed-379 run is 2.19 points ahead (McNemar $p = 0.016$, Appendix~\\ref{sec:appendix-training}).",
  "training clips, \\UniCSL{} reaches 96.25\\% against our 98.75\\% on the identical\npartition. Under \\UniCSL's three other checkpoint rules it scores 94.06--97.50\\% on LSA64 and 82.2--83.0\\% on PUCP-132; PocketSign's four LSA64 seeds span 97.81--99.69\\%, so it is never below \\UniCSL{}. Paired on the same 320 clips against \\UniCSL's best-validation checkpoint (96.56\\%), the seed-379 run of Table~\\ref{tab:transfer} is 2.19 points ahead (7 clips, McNemar $p = 0.016$, Appendix~\\ref{sec:appendix-training}).")
# ---------- Table 4 caption ----------
r("\\UniASL{}: published pose-and-RGB results, pretrained on ASL;", "\\UniASL{}: published pose-only results, pretrained on ASL;")
# ---------- Section 5.2: ASL-Citizen100 ----------
r("On the other two it is not the strongest: HMA is 0.63 points ahead on MSASL100 and GCN-BERT$^{*}$ 7.68 ahead \non ASL-Citizen100.",
  "On the other two it is not the strongest: HMA is 0.63 points ahead on MSASL100 and GCN-BERT$^{*}$ 7.68 ahead \non ASL-Citizen100. ASL-Citizen100 has the largest and most signer-diverse test set of the five (1{,}444 community-recorded clips), and it is the one corpus where PocketSign's top-5 is lowest. Its errors concentrate in short clips: on the quarter of test clips with at most 55 frames it scores 56.8\\%, against 77.8 to 85.0\\% on the other three quarters (Appendix~\\ref{sec:appendix-training}).")
# ---------- Figure 3 caption ----------
r("PocketSign's and Uni-Sign's counts are measured;", "PocketSign's count is measured and Uni-Sign's is taken from its released checkpoint;")
# ---------- Section 5.3 ----------
r("Pose estimation is not included as every model here consumes the same keypoints, so it adds the same cost to each and leaves the differences between recognisers unchanged.",
  "A deployed system also runs the pose estimator before the recogniser; its cost is the same for every model compared here, so it does not change their ranking, and we do not measure it.")
r("consumer laptop (NVIDIA RTX 3060 and AMD Ryzen 7 5800HS).",
  "consumer laptop (NVIDIA RTX 3060 and AMD Ryzen 7 5800HS). Each server and browser time is the median of 300 runs after 30 warm-up runs, for one clip (batch size 1) of 55 frames (50 for the graph models, their fixed input length), with the trained models of Table~\\ref{tab:benchmarks}: server times with PyTorch 1.13.1, on one CPU thread or on the GPU with synchronisation, and browser times with ONNX Runtime Web 1.19.2 (WebAssembly, one thread, SIMD) in Chromium 129 on the same server. \\UniCSL's server times and the laptop times come from an earlier measurement on the same hardware.")
r("PocketSign predicts a sign in 1.14\\,ms on the GPU, 3.60\\,ms on the CPU and 2.36\\,ms in the browser. \\UniCSL{} takes 200.69\\,ms on the server CPU, 56 times longer,",
  "PocketSign predicts a sign in 1.04\\,ms on the GPU, 3.62\\,ms on the CPU and 3.40\\,ms in the browser. \\UniCSL{} takes 200.69\\,ms on the server CPU, 55 times longer,")
r("GPU, AMD Ryzen 7 5800HS CPU), ordered by parameter count. Encoder only is PocketSign with the gate removed.",
  "GPU, AMD Ryzen 7 5800HS CPU), ordered by parameter count. Encoder only is PocketSign with the gate removed. MMACs: millions of multiply-accumulates per clip at the timing length.")
r("\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n\\textbf{Model} & \\textbf{Params} & \\textbf{RTX 3060} & \\textbf{Ryzen 7} \\\\\n\\midrule\nEncoder only                        & 0.54M  & 4.12  & 10.46 \\\\\n\\textbf{PocketSign (ours)}            & \\textbf{0.61M} & \\textbf{5.02} & \\textbf{10.55} \\\\\nGCN-BERT~\\cite{tunga2021pose}       & 1.88M  & 5.61  & \\textbf{6.01} \\\\\nPose-TGCN~\\cite{li2020word}         & 3.60M  & 16.64 & 19.33 \\\\\nSiLT~\\cite{luna2023interpreting}    & 11.27M & 11.19 & 18.15 \\\\\nSPOTER~\\cite{bohavcek2022sign}      & 11.27M & 11.19 & 18.59 \\\\",
  "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n\\textbf{Model} & \\textbf{Params} & \\textbf{MMACs} & \\textbf{RTX 3060} & \\textbf{Ryzen 7} \\\\\n\\midrule\nEncoder only                        & 0.54M  & 29.2 & 4.12  & 10.46 \\\\\n\\textbf{PocketSign (ours)}            & \\textbf{0.61M} & 29.3 & \\textbf{5.02} & \\textbf{10.55} \\\\\nGCN-BERT~\\cite{tunga2021pose}       & 1.88M  & 91.0 & 5.61  & \\textbf{6.01} \\\\\nPose-TGCN~\\cite{li2020word}         & 3.60M  & 232.7 & 16.64 & 19.33 \\\\")
r("PocketSign takes 10.55\\,ms on the laptop CPU, faster than the other pose-only transformers (18 to 19\\,ms). GCN-BERT is faster still, at 6.01\\,ms, despite\nbeing three times larger. Attention is memory-bandwidth bound, and a graph convolution maps better onto a processor with less bandwidth to spare.",
  "PocketSign takes 10.55\\,ms on the laptop CPU. GCN-BERT is faster, at 6.01\\,ms, despite\nbeing three times larger. One plausible explanation is that attention is memory-bandwidth bound while a graph convolution maps better onto a processor with less bandwidth to spare; we did not profile this.")
# ---------- Section 5.4 ----------
r("$^{\\ddagger}$The MSASL100 sweep used a 3.35M configuration of the same\narchitecture (6 layers, feed-forward width 1{,}024).}",
  "$^{\\ddagger}$The MSASL100 sweep used a 3.35M configuration of the same\narchitecture (6 layers, feed-forward width 1{,}024); the 0.61M model's MSASL100 result is the one in Table~\\ref{tab:benchmarks}.}")
r("by as much as $+9.30$ points on WLASL100 with the CLS token and $+6.97$ under mean pooling. \\PGateNoHelp",
  "by as much as $+9.30$ points on WLASL100 with the CLS token and $+6.97$ under mean pooling. \\PGateNoHelp{} The gain is largest at the smallest per-sign training set (WLASL100, about 14 clips per sign) and within seed variance on PUCP-132 and LSA64 under the CLS readout; on PUCP-132 the mean-pooling readout gains 3.94 points from the gate, which the CLS token largely absorbs. Because these sweeps use a different batching and budget, their absolute values differ from Table~\\ref{tab:benchmarks} (83.72 against 77.91\\% on WLASL100); only the within-row differences are interpreted. The MSASL100 sweep comes from an earlier set of runs at a 3.35M configuration of the same architecture and was not repeated at 0.61M; the 0.61M model's MSASL100 result is the one in Table~\\ref{tab:benchmarks} (77.94\\%).")
r("For the 83 WLASL100 signs with an unambiguous label,", "For the 84 WLASL100 signs with an unambiguous label,")
r("The model was never given this label, and the separation is not simply read off the input: of four raw statistics of the non-dominant hand we tried, the best, how often that hand is detected at all, reaches an AUC of 0.76 on the same signs (Appendix~\\ref{sec:appendix-training}).",
  "The model was never given this label. Of four raw statistics of the non-dominant hand we tried, the best, how often that hand is detected at all, reaches an AUC of 0.76 on the same signs, and a linear probe trained on the mean pose itself reaches 0.84 (Appendix~\\ref{sec:appendix-training}): the information is largely in the input, and the gate, never trained on the label, separates it slightly better (0.89).")
# ---------- limitations ----------
r("and PocketSign's lowest seed stays one clip above it, and the WLASL100 lead of 2.33 is a single run.",
  "and PocketSign's lowest seed stays one clip above it. The WLASL100 lead of 2.33 is a single run, as are the ASL-Citizen100 results, and outside PUCP-132 every baseline is a single run.")
r("On PUCP-132 Uni-Sign is 2.13 points ahead, outside PocketSign's seed range of 80.74--81.28\\% (Section~\\ref{sec:pretrain}).",
  "On PUCP-132 Uni-Sign is 2.13 points ahead, outside PocketSign's seed range of 80.74--81.28\\% (Section~\\ref{sec:pretrain}). \\UniCSL{} was scored while its learning rate was still at least 97\\% of its peak; its score under its other checkpoint rules (94.06--97.50\\% on LSA64, 82.2--83.0\\% on PUCP-132) bounds what a different rule would give.")
r("      device: a larger graph-convolutional model is faster on a laptop CPU.", "      device: a larger graph-convolutional model is faster on a laptop CPU. Latency excludes pose estimation.")
r("\\item \\textbf{The gate analysis is narrow.} It covers handedness only, and only\n      at small vocabularies.",
  "\\item \\textbf{The gate analysis is narrow.} It covers handedness only, and only\n      at small vocabularies. The gate ablation (Table~\\ref{tab:ablation}) was run in a different training configuration from Table~\\ref{tab:benchmarks} and was not repeated in the main configuration.")
# ---------- appendix ----------
r("$3\\times10^{-4}$, batch size 8) with a 2{,}000-epoch schedule on each target, of which we score the first 200 epochs under the same checkpoint rule, read from its per-epoch log.",
  "$3\\times10^{-4}$, batch size 8). Uni-Sign's published fine-tuning schedule is 20 epochs with cosine decay. To apply the same 80-epoch moving-average checkpoint rule to both models, we fine-tuned \\UniCSL{} with these settings under a 2{,}000-epoch cosine schedule and scored its first 200 epochs; over that window the learning rate stays at least 97\\% of its peak, so \\UniCSL{} is evaluated before its learning rate has appreciably decayed. Its test accuracy was read from the per-epoch log; checkpoint selection used validation loss only.")
r("four raw statistics of the non-dominant hand give 0.47 (coordinate variance), 0.40 (motion), 0.46 (share of both hands' motion) and 0.76 (detection rate), against 0.89 for the gate.",
  "four raw statistics of the non-dominant hand give 0.47 (coordinate variance), 0.40 (motion), 0.46 (share of both hands' motion) and 0.76 (detection rate), against 0.89 for the gate. A logistic-regression probe on each sign's mean pose (192 standardised coordinates, averaged over its test clips; 5-fold cross-validation, 20 repeats) reaches an out-of-fold AUC of 0.84 on the same 84 signs.\n\n\\subsection*{ASL-Citizen100 by clip length}\n\nSplitting PocketSign's 1{,}444 ASL-Citizen100 test clips into quarters by length gives 56.8\\% top-1 for 3 to 55 frames, 77.8\\% for 55 to 73, 85.0\\% for 73 to 89 and 81.7\\% for 89 to 234 (median length 73 frames; 75 in training). Signer identities are not in our copy of the corpus, so a per-signer breakdown was not possible.")
bad = [(s.count(a), a[:80]) for a, b in E if s.count(a) != 1]
if bad:
    for x in bad: print("MISMATCH", x)
else:
    for a, b in E: s = s.replace(a, b)
    open(p, "w").write(s); print("applied", len(E))
