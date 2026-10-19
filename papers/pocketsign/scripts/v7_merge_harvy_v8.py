import sys
P='/home/va0906/SignBer/simbig26_MMM_signERT-7/paper_final/pocketsign.tex'
s=open(P).read()
E=[]
def r(old,new):
    E.append((old,new))

# Abstract
r(r"""\abstract{Isolated sign language recognition has advanced mainly through larger models and more pretraining, a route that is closed to languages like Peruvian and Argentinian Sign Language: a few thousand clips at most, no pretrained backbone, and often no GPU at the point of use. We therefore present \textbf{PocketSign}, a \textbf{0.61M-parameter} pose-only transformer trained from scratch on the target language, whose only non-standard component is a \emph{keypoint gate}, a per-clip learned mask over the 96 keypoints. Against a 587M-parameter system pretrained on 1{,}985 hours of Chinese Sign Language and fine-tuned on each target, it is 1.25 points ahead on Argentinian and within seed variation on Peruvian, 0.10 points apart under one checkpoint rule for both. Against""",
  r"""\abstract{Isolated sign language recognition has advanced mainly through larger models and more pretraining. This approach is hard to apply to languages such as Peruvian and Argentinian Sign Language, which have a few thousand clips at most, no pretrained backbone, and often no GPU where the system would run. We present \textbf{PocketSign}, a \textbf{0.61M-parameter} pose-only transformer trained from scratch on the target language. Its only non-standard component is a \emph{keypoint gate}, which learns from each clip a weight for each of the 192 keypoint coordinates. We compare it with a 587M-parameter system pretrained on 1{,}985 hours of Chinese Sign Language and fine-tuned on each target, scoring both under the same checkpoint rule. PocketSign is 1.25 points ahead on Argentinian and level on Peruvian, 0.10 points apart. Against""")

# Intro para 1
r(r"""\noindent Sign language recognition has followed the trajectory of computer
vision at large: bigger backbones, heavier pretraining, better benchmark
numbers. The strongest current system on WLASL100, Uni-Sign~\cite{li2025uni},
reaches 92.2\% top-1 accuracy using an encoder of roughly 588M parameters
pretrained generatively on American Sign Language video from YouTube-ASL~\cite{uthus2023youtubeasl}; its Chinese version is pretrained on 1{,}985 hours. Reaching that number took a
corpus and a compute budget that exist for only a few of the world's more than
300 sign languages~\cite{un2023signlanguages}: video corpora of that scale have
been published""",
  r"""\noindent Sign language recognition has followed the same path as computer
vision, where larger backbones and more pretraining have led to higher
benchmark scores. The strongest current system on WLASL100, Uni-Sign~\cite{li2025uni},
reaches 92.2\% top-1 accuracy by fusing pose with RGB video, after generative
pretraining on American Sign Language video from YouTube-ASL~\cite{uthus2023youtubeasl}. Its pose-only configuration alone has 587M parameters. Reaching 92.2\% took a
corpus and a compute budget that exist for only a few of the world's more than
300 sign languages~\cite{un2023signlanguages}. Video corpora of that scale have
been published""")

# Intro para 2
r(r"""Peruvian Sign Language (LSP) or Argentinian Sign Language (LSA), the ingredients
that make the large-model recipe work are simply absent: there is no large
annotated corpus to pretrain on, no pretrained sign-video backbone for that
language to fine-tune, and frequently no GPU in the school, clinic or
public-service desk where the system would actually run. A method that needs all
three is not a viable option for those communities to adopt.""",
  r"""Peruvian Sign Language (LSP) or Argentinian Sign Language (LSA), the large-model
approach cannot be applied. There is no large annotated corpus to pretrain on,
no pretrained sign-video backbone for that language, and often no GPU in the
school, clinic or public office where the system would be used. A method that
needs all three cannot be adopted by those communities.""")

r(r"""This paper accepts that constraint instead of designing around it.
\textbf{PocketSign} is a pose-only transformer with 0.61M parameters, trained
from random initialisation on the target language alone, and we report what that
costs in accuracy and what it buys in size and speed.""",
  r"""This paper works within these constraints.
\textbf{PocketSign} is a pose-only transformer with 0.61M parameters, trained
from random initialisation on the target language alone. We report its
accuracy, size and speed.""")

# 1.1
r(r"""\noindent \textbf{First}, availability. There is no existing sign-language
backbone to fine-tune for most low-resource languages, so pretraining is an
ingredient that does not exist. \textbf{Second}, transfer does not close the
gap. Where large-scale pretraining is available, it comes from a different sign
language. Section~\ref{sec:pretrain} shows""",
  r"""\noindent \textbf{First}, for most low-resource languages there is no
pretrained sign-language backbone to fine-tune. \textbf{Second}, the pretrained
models that do exist come from other sign languages, and transfer does not
close the gap. Section~\ref{sec:pretrain} shows""")
r(r"""\textbf{Third}, the cost is not only at training time. Pretraining only removes a training-time cost, but every inference still runs on whatever hardware the deployment site owns, which Section~\ref{sec:latency} measures directly.""",
  r"""\textbf{Third}, a large model is costly at inference as well as at training time. Every prediction runs on the hardware available at the deployment site, which we measure in Section~\ref{sec:latency}.""")
# item 5: remove "A reader may object" paragraph
r(r"""A reader may object that pretraining still gives the best numbers on the large benchmarks, and it does: Section~\ref{sec:benchmarks} shows the largest pretrained system 14 to 15 points ahead on American Sign Language. That is exactly the point. Those systems were pretrained on the same language they are tested on. For Peruvian and Argentinian Sign Language no such corpus exists, the nearest substitute is pretrained on a different language, and Section~\ref{sec:pretrain} shows it buys no significant accuracy over training from scratch. What training from scratch buys instead is a model of 0.61M parameters that answers in milliseconds on a laptop CPU or inside a browser, where the pretrained system's 2.3\,GB of weights make it impractical. For the languages this paper is about, that is the model that can actually be used.


""", "")

# Contribution 2
r(r"""\item Evidence on the pretraining question for the two low-resource languages
      we target: against a 587M system pretrained on a different sign language
      and fine-tuned on each target, PocketSign is 1.25 points ahead on Argentinian and within seed variation on Peruvian, 0.10 points apart on the same 940 test clips, under one checkpoint rule for both""",
  r"""\item Evidence on the pretraining question for the two low-resource languages
      we target. We took a 587M-parameter system pretrained on Chinese Sign
      Language and fine-tuned it on each target. Under the same checkpoint rule for both models, PocketSign is 1.25 points ahead on Argentinian and level on Peruvian, where the 0.10-point gap on the same 940 test clips is within seed variation""")

# Related 2.1
r(r"""so an image backbone runs at inference as well; even its pose-only configuration, the one we fine-tune in this paper, has 587M parameters. In other words, using pose as input does not by itself make a model small.""",
  r"""so an image backbone runs at inference as well, and even its pose-only configuration, the one we fine-tune in Section~\ref{sec:pretrain}, has 587M parameters. Being pose-based is therefore not by itself what makes a model small.""")
r(r"""These systems are effective and general, and Table~\ref{tab:pretrained} is
not an argument against them. It shows what each one needs before it can be
trained: data from outside the target benchmark, which for all but a few sign
languages does not exist. The dependence is on the corpus, not merely on the
compute.""",
  r"""These systems are effective and general. Table~\ref{tab:pretrained} shows
that all of them depend on data from outside the target benchmark, and for most
sign languages that data does not exist.""")

# Related 2.2
r(r"""WLASL and remain the standard recurrent and graph baselines;
ST-GCN~\cite{yan2018spatial} is the skeleton-action backbone they build on;
GCN-BERT~\cite{tunga2021pose} couples a graph convolution with a transformer;
SPOTER~\cite{bohavcek2022sign} and SiLT~\cite{luna2023interpreting} are the pose-only transformer family this work belongs to; SL-GCN, the skeleton stream of SAM-SLR~\cite{jiang2021samslr}, is the strongest pretraining-free pose model on the larger WLASL vocabularies. Weighting joints inside the network has precedents in skeleton action recognition, the joint-selection gates of STA-LSTM~\cite{song2017stalstm} and the adaptive graphs of 2s-AGCN~\cite{shi2019agcn}; our gate differs in acting on the raw coordinates before any layer, where each weight still names a keypoint.""",
  r"""WLASL and remain the standard recurrent and graph baselines.
ST-GCN~\cite{yan2018spatial} is the skeleton-action backbone they build on, and
GCN-BERT~\cite{tunga2021pose} combines a graph convolution with a transformer.
SPOTER~\cite{bohavcek2022sign} and SiLT~\cite{luna2023interpreting} are pose-only transformers, the family this work belongs to. SL-GCN, the skeleton stream of SAM-SLR~\cite{jiang2021samslr}, is the strongest pretraining-free pose model on the larger WLASL vocabularies. In skeleton action recognition, STA-LSTM~\cite{song2017stalstm} and 2s-AGCN~\cite{shi2019agcn} also weight joints inside the network. Our gate differs because it acts on the raw coordinates before any layer, so each weight still belongs to a keypoint.""")
r(r"""Section~\ref{sec:gate}. SiLT also scales its input coordinates, but with a
single learned vector shared by every clip; our gate is computed from each
clip's own average pose, so the weighting can change from sign to sign, which
is what the analysis in Section~\ref{sec:gate_results} relies on.""",
  r"""Section~\ref{sec:gate}. SiLT also scales its input coordinates, but with a
single learned vector shared by all clips. Our gate is computed from each
clip's average pose, so the weighting changes from sign to sign. The analysis
in Section~\ref{sec:gate_results} relies on this.""")

# Related 2.3
r(r"""Deployed sign language dictionaries already run on
pose~\cite{dict_bohacek,dict_fink,lessons_learned}. In all three, the
keypoints are estimated in the user's browser and sent to a server, where the
recogniser runs. The natural next step is to run the recogniser in the browser
as well~\cite{edge_inf}. Because the model consumes keypoints rather than
pixels, the video would then never leave the device.""",
  r"""Pose-based recognisers already underpin deployed sign language
dictionaries~\cite{dict_bohacek,dict_fink,lessons_learned}, where keypoints are
typically estimated in the browser and sent to a server for recognition.
Running the recogniser in the browser as well would remove the
server~\cite{edge_inf}. Since the model uses keypoints rather than pixels, the
video would never leave the device.""")

# 3.1
r(r"""This means that every hidden dimension keeps a fixed and nameable correspondence to one coordinate of one keypoint. Dimension $2i$ is keypoint $i$'s horizontal position and $2i{+}1$ its vertical position, for the whole depth of the network.""",
  r"""At the point where the gate acts, every dimension therefore still names one coordinate of one keypoint. Dimension $2i$ is keypoint $i$'s horizontal position and $2i{+}1$ its vertical position. The encoder layers above mix these dimensions, as any transformer does, but the gate operates before them, so each of its weights can be read back onto the body (Section~\ref{sec:gate}).""")

# 3.2
r(r"""has to discover this from scratch inside its attention weights, where it is neither controllable nor observable.""",
  r"""has to learn this inside its attention weights, where it cannot be controlled or inspected.""")
r(r"""It should be noted that the gate is used and not merely observed. It is a multiplication on the forward path, so a coordinate whose weight is near zero is simply unavailable to every layer
above. This is the difference from an attention map. An attention map is drawn after training and shows where the attention went, but nothing guarantees the prediction actually depended on those parts. A gate weight of zero removes the keypoint from the input, so whatever the model does, it does without it. Additionally, because the model dimension is the raw coordinate list, each of the 192 gate values names a specific keypoint.""",
  r"""The gate is used, not merely observed. It is a multiplication on the forward path, so a coordinate whose weight is near zero is unavailable to every layer
above. This is what separates it from attention maps that are read off after training, where one is unsure if the network actually relied on what the map displays. Additionally, because the model dimension is the raw coordinate list, each gate weight belongs to a specific keypoint.""")
r(r"""Left: the distribution of the 192 gate
values before training""", r"""Left: the distribution of the gate
weights before training""")
r(r"""Before training, the weights sit in a narrow band around 0.5, which is to say the model has no opinion about which keypoints matter. After training, they separate towards 0 and 1: the model keeps some coordinates intact and suppresses others almost entirely. The right panel takes one sign and sorts its 96 keypoints by gate value, coloured by body region. The 0s and 1s of the left panel are not spread at random: for this sign the whole right hand sits at 1, the face and body in between, and the left hand at 0. The gate is choosing by body part.""",
  r"""Before training, the weights lie in a narrow band around 0.5, so no keypoint is preferred. After training, they move towards 0 and 1, keeping some coordinates and almost removing others. The right panel sorts one sign's 96 keypoints by gate weight and colours them by body region. For this sign the right hand is at 1, the face and body are in between, and the left hand is at 0. The gate selects by body part.""")

# 3.3.1
r(r"""The classification token, written CLS throughout, addresses this: a learned 192-dimensional vector, identical for every clip, is concatenated to the front of the sequence before the encoder runs. It carries no pose of its own, but it participates in attention like any other position, reading from all $T$ frames at every layer, so by the final layer its row holds whatever the model treats as relevant to naming the sign. That row alone goes to the classifier.""",
  r"""We therefore add a classification token (CLS), a learned 192-dimensional vector that is the same for every clip, to the front of the sequence. It contains no pose information, but it takes part in attention like any other position and reads from all $T$ frames at every layer. Only its output row is passed to the classifier.""")

# 5.1 opening
r(r"""\noindent Before arguing for a model trained from scratch, we have to ask the
obvious question. What if we just take the best pretrained model available and
fine-tune it on these languages? We did exactly that with
Uni-Sign~\cite{li2025uni}, the strongest and largest pretrained system
published so far, whose code and weights let us fine-tune it on our own
corpora; of the pretrained systems in Table~\ref{tab:pretrained}, it is the only one that allows this.""",
  r"""\noindent Before training a model from scratch, we test the simpler option of
fine-tuning the best available pretrained model on these languages. We use
Uni-Sign~\cite{li2025uni}, the strongest and largest pretrained system
published so far, and of the pretrained systems in Table~\ref{tab:pretrained}
the only one whose code and weights allow it to be retrained on a new corpus.""")
r(r"""We trained PocketSign several times and it is never below \UniCSL{}; paired on the same 320 clips against \UniCSL's saved best-validation checkpoint, it is 2.19 points ahead""",
  r"""We trained PocketSign several times and it is never below \UniCSL{}; paired on the same 320 clips against \UniCSL's saved best-validation checkpoint, our seed-379 run is 2.19 points ahead""")
r(r"""\UniCSL{} was run with its published recipe and no hyperparameter search on our side.""",
  r"""\UniCSL{} was fine-tuned with its published optimiser settings and no hyperparameter search on our side (Appendix~\ref{sec:appendix-training} gives its training length on each corpus).""")
r(r"""The other pretrained models can only be compared where their authors
tested them, on American Sign Language, and there they are all ahead of us or level with us, the largest by the most (Table~\ref{tab:benchmarks}).""",
  r"""The other pretrained models can only be compared where their authors
tested them, on American Sign Language, and there all of them match or exceed PocketSign, the largest by the widest margin (Table~\ref{tab:benchmarks}).""")
r(r"""Argentinian and Peruvian have no such corpus, and Table~\ref{tab:transfer}
shows what remains of the advantage once the pretraining comes from another
language: nothing on Peruvian and a deficit on Argentinian.

This answers the pretraining question for the two languages we target. Section~\ref{sec:benchmarks} asks the other question, whether PocketSign is a strong recogniser in general, against models that, like it, use no external data.""",
  r"""Argentinian and Peruvian have no such corpus, and Table~\ref{tab:transfer}
shows that when the pretraining comes from another language, this advantage
disappears on Peruvian and reverses on Argentinian. For the two languages we
target, cross-lingual pretraining therefore gives no accuracy advantage over
PocketSign. Section~\ref{sec:benchmarks} compares PocketSign with models that, like it, use no external data.""")

# 5.2
r(r"""models pretrained on data outside the corpus. We start with the first group,
the models that are in the same situation as ours.""",
  r"""models pretrained on data outside the corpus. We first compare with the
models that use no external data.""")

# 5.3
r(r"""\noindent Accuracy decides whether a recogniser is useful. However, as we explored in Section~\ref{sec:intro}, latency and memory decide whether it can be used at all. The settings this paper targets typically have a laptop and a browser rather than a server with a GPU. Sending video to a server is not always an option, as bandwidth may be unreliable.
%and the video itself identifies the signer.
A recogniser that consumes keypoints and runs in the browser avoids this problem. To that end, this section measures what each model costs at inference on hardware that could realistically be available.

\noindent All times below are for the recogniser alone, given the keypoints; pose estimation, which the deployed dictionaries run in the browser with MediaPipe, is not included.""",
  r"""\noindent Accuracy determines whether a recogniser is useful, but latency and memory determine whether it can run at all (Section~\ref{sec:intro}). The settings we target usually have a laptop and a browser rather than a GPU server. Sending video to a server is not always possible, because bandwidth may be unreliable and the video identifies the signer. A recogniser that uses keypoints and runs in the browser avoids both problems. This section measures the inference cost of each model on hardware these settings are likely to have.

\noindent All times below are for the recogniser alone, given the keypoints. Pose estimation is not included as every model here consumes the same keypoints, so it adds the same cost to each and leaves the differences between recognisers unchanged.""")
r(r""" All models were exported in single precision. A pretraining cost is paid once, but the cost of carrying a model to the device is paid on every deployment.""",
  r""" All models were exported in single precision.""")
r(r"""Table~\ref{tab:laptop} moves off the server onto a machine someone might plausibly own. PocketSign answers in 10.55\,ms on the laptop CPU, comfortably faster than the other pose-only transformers at 18 to 19\,ms.""",
  r"""Table~\ref{tab:laptop} reports the same measurements on a consumer laptop. PocketSign takes 10.55\,ms on the laptop CPU, faster than the other pose-only transformers (18 to 19\,ms).""")
r(r"""Parameter count therefore does not predict latency once the target stops being a server, which is why this section reports five targets rather than one.""",
  r"""Parameter count alone therefore does not predict latency once the target stops being a server.""")

# 5.4
r(r"""Unlike SiLT, our gate is computed per clip rather than shared across the corpus. What is new is not the multiplication itself but what it makes possible: a weighting that changes from sign to sign and can therefore be checked, sign by sign, against what is known about how those signs are made. This section checks whether the gate helps accuracy, and whether the weights it learns correspond to anything real.""",
  r"""Unlike SiLT, our gate is recomputed for each clip rather than shared across the corpus, so its weighting changes from sign to sign and can be checked against how individual signs are made. This section checks whether the gate helps accuracy, and whether its weights match known properties of the signs.""")
r(r"""Two controls separate the gate from what it costs.""",
  r"""Two controls test whether the gain comes from the per-clip weighting or from the extra parameters.""")
r(r"""The size of the effect depends on how much accuracy is left to gain. It is largest on WLASL100, the corpus with the fewest clips per sign; smaller on MSASL100 and Peruvian Sign Language; and it disappears on LSA64, where there is almost nothing left to gain. The remaining errors are not ones a better choice of keypoints can fix. The gate helps most where there is room for it to help at all.""",
  r"""The effect is largest on WLASL100, the corpus with the fewest clips per sign. It is smaller on MSASL100 and Peruvian Sign Language, and absent on LSA64, where accuracy is already close to 100\%.""")
r(r"""On average it leans on the dominant hand, gives the body some weight and the face little. The interesting part is the other hand. Its average weight is low, but it changes more from sign to sign than any other region: the model mostly ignores the non-dominant hand and switches it on only for particular signs.""",
  r"""On average, the gate gives most weight to the dominant hand, some to the body and little to the face. The non-dominant hand has a low average weight, but it varies more across signs than any other region. The model mostly ignores this hand and uses it only for some signs.""")
r(r"""Sign languages already say which signs those are.""",
  r"""Sign language phonology predicts which signs these should be.""")
r(r"""Two examples can always be chosen, so we tested every sign.""",
  r"""To go beyond two examples, we tested every sign.""")
r(r"""For a deployed system this is a practical asset. Every prediction comes with a readable account of which parts of the body it relied on, and an account that contradicts the sign is a warning: a two-handed sign predicted with the second hand switched off, or a one-handed sign predicted from the face alone, means something went wrong, and the gate says roughly where.""",
  r"""In a deployed system, each prediction comes with the body parts it relied on. A prediction that does not match the sign, such as a two-handed sign predicted with the second hand switched off, may indicate an error.""")

# Conclusions
r(r"""Against a system pretrained on 1{,}985 hours of another sign language it is 1.25 points ahead on Argentinian and within seed variation on Peruvian under the same checkpoint rule.

This does not mean pretraining is unnecessary in general: on American Sign Language benchmarks, where abundant data exists, it improves performance. But for all but a handful of the world's more than 300 sign languages, no comparable corpus exists, the nearest substitute comes from a different language and, scored under the same rule as every other model in this paper, ends up level with or behind a model trained from scratch, and the hardware at the point of use is typically a laptop rather than a server. Under those conditions, a model that answers in milliseconds and fits in 2.46\,MB can run where a larger, pretrained one is impractical.""",
  r"""Against a system pretrained on 1{,}985 hours of another sign language, scored under the same checkpoint rule, it is 1.25 points ahead on Argentinian and level on Peruvian.

This does not mean pretraining is unnecessary in general. On American Sign Language benchmarks, where abundant data exists, it does improve performance. But for all but a handful of the world's more than 300 sign languages, no comparable corpus exists. The nearest substitute comes from a different language, and scored under the same rule as every other model in this paper it ends up level with or behind a model trained from scratch. The hardware where the system runs is a further constraint, usually a laptop rather than a server. Under those conditions, a model that answers in milliseconds and fits in 2.46\,MB runs in a web browser, where a larger, pretrained one is impractical.""")

# Appendix
r(r"""\section{\uppercase{Training Details}}""", r"""\section{\uppercase{Experimental Details}}""")
r(r"""under the same checkpoint rule from its per-epoch log; for the 20-epoch run the averaging window covers the whole run,""",
  r"""under the same checkpoint rule from its per-epoch log. For the 20-epoch run the averaging window covers the whole run,""")

bad=[o[:70] for o,_ in E if s.count(o)!=1]
if bad:
    print('NOT UNIQUE/MISSING:',*bad,sep='\n'); sys.exit(1)
for o,n in E: s=s.replace(o,n)
open(P,'w').write(s); print('applied',len(E))
