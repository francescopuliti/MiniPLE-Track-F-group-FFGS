# Track F: An Italian Model

Francesco Puliti, Sapienza University of Rome\
Sara Marini, Sapienza University of Rome

## 1. Introduction

The MiniPLE challenge supplies a small decoder-only language model, its training code and a frozen evaluation
protocol: the validation data, the tokenizer and the evaluation scripts are fixed and may not be changed, so that
results are comparable across teams. We chose **Track F** (an Italian model) because it was the challenge that
intrigued us most, and started from the supplied *50B* checkpoint (146.5M parameters, trained on 50B English
tokens) [1].

Training a model further on a new language tends to erase the old one (catastrophic forgetting [10]). A simple
remedy is *replay*: keep mixing some of the old data into training [5]. Our **hypothesis** is that, at a fixed
budget of 1B training tokens, **20% English replay limits the forgetting of English at a small cost in Italian**.
To make it testable, we wrote down two thresholds before training the final models. Compared with Italian only
(model A), 20% replay (model B) must (i) at least halve the rise of the English validation loss over the 50B, and
(ii) make Italian at most 2% worse in bits per byte. If either condition failed, the hypothesis would be rejected.

The 20% value is a choice, so we also ran an *ablation*: an experiment that changes one factor and keeps
everything else fixed, to see how much that factor matters. Here the factor is the amount of English replay: 10%
(model C1) and 40% (model C2), next to 0% (A) and 20% (B).

## 2. Evaluated Approaches

**Table 1.** Final models. All start from the 50B and train on 1B tokens (6,103 updates of 163,840 tokens, seed
1337); only the English replay changes. A and B test the hypothesis, C1 and C2 are the ablation. Italian test
scored once. "Rise": English loss minus the 50B's. Accuracy standard errors 0.005–0.013. Best adapted model in bold.

| Model | English replay | Italian tokens read | Italian bpb ↓ dev | Italian bpb ↓ test | English loss (CE) ↓ value | English loss (CE) ↓ rise | English accuracy ↑ HellaSwag | English accuracy ↑ PIQA | English accuracy ↑ ARC-E | English accuracy ↑ ARC-C |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 50B (start) | – | – | 2.2162 | 2.2137 | 2.7996 | – | .392 | .680 | .584 | .276 |
| A | 0% | 1.0B | **1.0259** | **1.0221** | 4.4829 | +1.68 | .282 | .566 | .321 | .224 |
| C1 | 10% | 0.9B | 1.0334 | – | 3.3133 | +0.51 | .311 | .618 | .453 | .230 |
| B | 20% | 0.8B | 1.0432 | 1.0395 | 3.1766 | +0.38 | .320 | .634 | .487 | **.250** |
| C2 | 40% | 0.6B | 1.0683 | – | **3.0534** | **+0.25** | **.338** | **.641** | **.519** | .245 |

**Italian data.** FineWeb2 [13] applies the pipeline of the English FineWeb [12] to more than a thousand
languages; we used only its Italian part (`ita_Latn`), which is web text written natively in Italian, not
translated. We compared it with Clean mC4-it, a cleaned Italian mC4 corpus we found in the IT5 paper [15]: with
the course tokenizer both give 2.75–2.76 bytes per token, and we chose FineWeb2 because it has an official
held-out split and is deduplicated across the whole language. We built a 3.0B-token train split; dev and test
(5.0M tokens each, no document in common) come from the official held-out split. We removed from train the 35,427
documents that copy or nearly copy a held-out one, and from every split the 2,355 documents (0.09%) that contain
an item of the Italian benchmarks we evaluate.

**Why bits per byte.** The tokenizer was trained on English, so it cuts Italian into shorter pieces (2.75 bytes
per token, against 4.67 for English): a loss per token would make Italian look harder only because its tokens are
smaller. **Bits per byte (bpb)** measures how well the model predicts the text itself, whatever the tokenizer, so
it allows an honest comparison between Italian and English. English stays in the course's loss per token (CE), to
remain comparable with the course baselines.

**Training.** Our script loads only the 50B weights, starts a fresh optimizer with the 50B's settings (Muon [6]
for weight matrices, AdamW for the rest) and reuses the course training code unchanged. The learning rate is
warmed up again (62 updates), kept constant, then decayed linearly to zero over the last 20% of the run [4]. Each
update reads 80 sequences of 2,048 tokens from a fixed pattern of sources, so the replay is exact (at 20%: 64
Italian and 16 English sequences, in the 50B's own final English mix [17]). All models read the same streams in
the same order and differ only in the replay.

**Learning-rate pilot.** The peak learning rate was the one setting we could not inherit from the 50B. On
Kaggle's free T4 we ran three short adaptations (20% replay, 30M tokens each) at 1, ½ and ¼ times the 50B's peak,
with a rule fixed beforehand: lowest Italian dev bpb wins, a tie within 0.01 goes to the lower rate, and a run is
discarded if its English loss exceeds 3.5. Italian bpb / English loss were 1.366 / 3.186 (1×), 1.411 / 2.996 (½)
and 1.490 / 2.900 (¼), from 2.215 / 2.796 for the 50B: 1× won and was used for every model. It also forgot the
most English (+14% loss vs. +7% at ½), and ½ was slowly closing the gap (0.089 → 0.032 bpb during the constant
phase), so with more tokens a lower rate might have done as well.

**Evaluation.** We measured three things. *Italian quality*: bpb on the whole dev split; the test split was used
only once, at the end, so that no choice could be tuned on it. *English retention*: the course's validation loss
and four standard zero-shot benchmarks (HellaSwag, PIQA, ARC-Easy, ARC-Challenge). *Italian abilities*, on
benchmarks chosen before seeing any result: Evalita-LLM, six Italian multiple-choice tasks [9]; MultiBLiMP, pairs
of sentences where the model must prefer the grammatical one [7]; Global PIQA, physical-commonsense questions
written natively in Italian [2]; XCOPA, cause and effect [14]; and Italian translations of HellaSwag and ARC [8],
all run with the course's version of lm-eval [16]. Since all models answer the same questions, we compare two
models question by question (McNemar test [11] or a paired bootstrap), correcting for the many comparisons with
Holm's method [3].

## 3. Results

**Main result: the hypothesis holds.** Both A and B learn Italian: their bpb falls from 2.22 (50B) to 1.03 and
1.04, less than half (Tab. 1). Without replay, English is largely forgotten: A's English loss rises from 2.80 to
4.48 (+1.68). With 20% replay, B's loss rises only to 3.18 (+0.38), that is **22% of A's rise**, well within the
threshold of 50%. The price is paid in Italian: B's bpb is **1.7% higher** than A's, just inside the threshold of
2%, and the test split, scored once, gives the same +1.7%. The English benchmarks agree: on ARC-Easy A falls from
.58 to .32, while B keeps .49. Replay also acts early: B's English loss is 3.20 after 0.25B tokens and 3.18 at 1B,
while A's keeps rising (4.33 → 4.48).

![Figure 1](report_figure1.png)

**Figure 1.** Ablation: Italian quality (x) against English loss (y), lower is better on both. Each ≈ number is
the English loss recovered per unit of Italian bpb lost, measured from A.

**Ablation: how much replay is needed?** Figure 1 shows the trade-off. Going from A to C1 (10% replay) lowers the
English loss by 1.17 and costs only 0.0075 bpb of Italian: about 155 units of English recovered for each unit of
Italian lost. Going from A to B recovers 76 per unit, and from A to C2 only 34. In other words, the first 10% of
replay does most of the work: C1 removes 70% of A's English rise for 0.7% of Italian, which is 90% of B's English
gain for 44% of B's Italian cost. Beyond 10%, each extra point of replay recovers less English and costs more
Italian, although the English benchmarks keep improving up to 40%.

**Italian benchmarks.** Adaptation clearly helps where a model this small can be measured: MultiBLiMP grammar
goes from 56% to 94–96% in every model, Global PIQA from 50% to 60–67% (B vs. the 50B: *p* = 0.006), Italian
HellaSwag from .290 to .31–.32. The amount of replay hardly matters here: A and B do not differ significantly on
any of them. It shows only on MultiBLiMP, where C1 is best (96.0%, +1.2 points over B and +1.6 over C2); the
errors left are mostly subject–verb agreement in person and number. Evalita-LLM stays at or below chance for every
model, the 50B included; its differences reflect answer bias, not skill (B answers "positive" to 85–99% of the
sentiment items, against 16% in the labels).

**What we conclude.** English replay is a cheap and effective protection against forgetting, even for a
146M-parameter model, and its returns fall quickly: about 10% gives most of the English back, so the amount of
replay should follow how much English matters rather than be as large as possible.

**Limitations and cost.** One seed per model, so small differences may be noise; only 1B tokens (cut from a
planned 3B before any final run) and one English mix; the learning rate was tuned once, with 20% replay, for all
models; the English validation set is public, so English numbers are development results. The challenge's CE
target belongs to the scratch tracks and does not apply to Track F. Compute: 5.6 (A), 5.6 (B), 6.6 (C1) and 6.9
(C2) GPU-hours on a rented RTX 3090, peak memory 19.25 GiB. Total spend $8.59, plus about 8.5 free Kaggle T4
hours. Code, records and models: <https://github.com/francescopuliti/MiniPLE-Track-F-group-FFGS>.

## References

[1] MiniPLE challenge: course repository and 50B checkpoint. https://github.com/spindro/miniple-challenge, commit
99aa2da, 2026. Checkpoint `final_l3_mix.pt`.

[2] Tyler A. Chang, Catherine Arnett, Abdelrahman Sadallah, et al. Global PIQA: Evaluating commonsense reasoning
across 100+ languages and cultures. arXiv preprint arXiv:2510.24081, 2025.

[3] Sture Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*,
6(2):65–70, 1979.

[4] Shengding Hu, Yuge Tu, Xu Han, Chaoqun He, Ganqu Cui, Xiang Long, Zhi Zheng, Yewei Fang, Yuxiang Huang,
Weilin Zhao, et al. MiniCPM: Unveiling the potential of small language models with scalable training strategies.
arXiv preprint arXiv:2404.06395, 2024.

[5] Adam Ibrahim, Benjamin Thérien, Kshitij Gupta, Mats L. Richter, Quentin Anthony, Timothée Lesort, Eugene
Belilovsky, and Irina Rish. Simple and scalable strategies to continually pre-train large language models. arXiv
preprint arXiv:2403.08763, 2024.

[6] Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein.
Muon: An optimizer for hidden layers in neural networks. Blog post, https://kellerjordan.github.io/posts/muon/,
2024.

[7] Jaap Jumelet, Leonie Weissweiler, Joakim Nivre, and Arianna Bisazza. MultiBLiMP 1.0: A massively
multilingual benchmark of linguistic minimal pairs. arXiv preprint arXiv:2504.02768, 2025. Published in
Transactions of the ACL.

[8] Viet Dac Lai, Chien Van Nguyen, Nghia Trung Ngo, Thuat Nguyen, Franck Dernoncourt, Ryan A. Rossi, and Thien
Huu Nguyen. Okapi: Instruction-tuned large language models in multiple languages with reinforcement learning from
human feedback. arXiv preprint arXiv:2307.16039, 2023.

[9] Bernardo Magnini, Roberto Zanoli, Michele Resta, Martin Cimmino, Paolo Albano, Marco Madeddu, and Viviana
Patti. Evalita-LLM: Benchmarking large language models on Italian. arXiv preprint arXiv:2502.02289, 2025.

[10] Michael McCloskey and Neal J. Cohen. Catastrophic interference in connectionist networks: The sequential
learning problem. In *Psychology of Learning and Motivation*, pages 109–165. Academic Press, 1989.

[11] Quinn McNemar. Note on the sampling error of the difference between correlated proportions or percentages.
*Psychometrika*, 12(2):153–157, 1947.

[12] Guilherme Penedo, Hynek Kydlíček, Loubna Ben allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro
Von Werra, and Thomas Wolf. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv
preprint arXiv:2406.17557, 2024.

[13] Guilherme Penedo, Hynek Kydlíček, Vinko Sabolčec, Bettina Messmer, Negar Foroutan, Amir Hossein Kargaran,
Colin Raffel, Martin Jaggi, Leandro Von Werra, and Thomas Wolf. FineWeb2: One pipeline to scale them all –
adapting pre-training data processing to every language. arXiv preprint arXiv:2506.20920, 2025.

[14] Edoardo Maria Ponti, Goran Glavaš, Olga Majewska, Qianchu Liu, Ivan Vulić, and Anna Korhonen. XCOPA: A
multilingual dataset for causal commonsense reasoning. In *Proceedings of the 2020 Conference on Empirical
Methods in Natural Language Processing (EMNLP)*, pages 2362–2376. Association for Computational Linguistics, 2020.

[15] Gabriele Sarti and Malvina Nissim. IT5: Text-to-text pretraining for Italian language understanding and
generation. In *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language
Resources and Evaluation (LREC-COLING 2024)*, pages 9422–9433, Torino, Italy, 2024. ELRA and ICCL.

[16] Lintang Sutawika, Hailey Schoelkopf, Leo Gao, Baber Abbasi, Stella Biderman, Jonathan Tow, et al.
EleutherAI/lm-evaluation-harness. Zenodo, https://doi.org/10.5281/zenodo.12608602, 2024. We use the commit pinned
by the course, d6de816.

[17] Yudong Wang, Zixuan Fu, Jie Cai, Peijun Tang, Hongya Lyu, Yewei Fang, Zhi Zheng, Jie Zhou, Guoyang Zeng,
Chaojun Xiao, Xu Han, and Zhiyuan Liu. Ultra-FineWeb: Efficient data filtering and verification for high-quality
LLM training data. arXiv preprint arXiv:2505.05427, 2025.
