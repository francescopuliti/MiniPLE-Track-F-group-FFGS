# Track F: An Italian Model

Francesco Puliti, Sara Marini — Sapienza University of Rome, FDS course project, December 2026.

This is the text of our 2-page report, arranged under the headings of the course report template. Where the
template asks for more detail than fits in two pages (reproduction commands, artifact list), this file points to
the place in the repository that holds it.

## Question and claim

The MiniPLE challenge supplies a small decoder-only language model, its training code and a frozen evaluation
protocol: the validation data, the tokenizer and the evaluation scripts are fixed and may not be changed, so that
results are comparable across teams. We chose **Track F** (an Italian model) because it was the challenge that
intrigued us most, and started from the supplied **50B** checkpoint (146.5M parameters, trained on 50B English
tokens) [1].

Training a model further on a new language tends to erase the old one (catastrophic forgetting [2]). A simple
remedy is **replay**: keep mixing some of the old data into training [3]. Our **hypothesis** is that, at a fixed
budget of 1B training tokens, **20% English replay limits the forgetting of English at a small cost in Italian**.
To make it testable, we wrote down two thresholds before training the final models. Compared with Italian only
(model A), 20% replay (model B) must (i) at least halve the rise of the English validation loss over the 50B, and
(ii) make Italian at most 2% worse in bits per byte. If either condition failed, the hypothesis would be rejected.

The 20% value is a choice, so we also ran an **ablation**: an experiment that changes one factor and keeps
everything else fixed, to see how much that factor matters. Here the factor is the amount of English replay: 10%
(model C1) and 40% (model C2), next to 0% (A) and 20% (B).

**Conclusion.** The hypothesis holds: with 20% replay the English loss rises by 0.38 instead of 1.68 (22% of A's
rise, threshold 50%) and Italian is 1.7% worse in bits per byte (threshold 2%), on both the dev and the test
split. The challenge's CE target belongs to the scratch tracks and does not apply to Track F. All results come
from one seed.

## Method

**Italian data.** FineWeb2 [4] applies the pipeline of the English FineWeb [5] to more than a thousand languages;
we used only its Italian part (`ita_Latn`), which is web text written natively in Italian, not translated. We
compared it with Clean mC4-it, a cleaned Italian mC4 corpus we found in the IT5 paper [6]: with the course
tokenizer both give 2.75–2.76 bytes per token, and we chose FineWeb2 because it has an official held-out split and
is deduplicated across the whole language. We built a 3.0B-token train split; dev and test (5.0M tokens each, no
document in common) come from the official held-out split. We removed from train the 35,427 documents that copy or
nearly copy a held-out one, and from every split the 2,355 documents (0.09%) that contain an item of the Italian
benchmarks we evaluate.

**Why bits per byte.** The tokenizer was trained on English, so it cuts Italian into shorter pieces (2.75 bytes
per token, against 4.67 for English): a loss per token would make Italian look harder only because its tokens are
smaller. **Bits per byte (bpb)** measures how well the model predicts the text itself, whatever the tokenizer, so
it allows an honest comparison between Italian and English. English stays in the course's loss per token (CE), to
remain comparable with the course baselines.

**Training.** Our script loads only the 50B weights, starts a fresh optimizer with the 50B's settings (Muon [7]
for weight matrices, AdamW for the rest) and reuses the course training code unchanged. The learning rate is
warmed up again (62 updates), kept constant, then decayed linearly to zero over the last 20% of the run [8]. Each
update reads 80 sequences of 2,048 tokens from a fixed pattern of sources, so the replay is exact (at 20%: 64
Italian and 16 English sequences, in the 50B's own final English mix [9]). All models read the same streams in the
same order and differ only in the replay.

Model, tokenizer and accounting: the architecture and tokenizer are the 50B's, unchanged; all 146,496,016
parameters are trained. Each model trains for 6,103 updates of 163,840 tokens, i.e. 999,915,520 tokens ("1B"),
with seed 1337, on top of the 50B's inherited 50B English tokens.

**Learning-rate pilot.** The peak learning rate was the one setting we could not inherit from the 50B. On
Kaggle's free T4 we ran three short adaptations (20% replay, 30M tokens each) at 1, ½ and ¼ times the 50B's peak,
with a rule fixed beforehand: lowest Italian dev bpb wins, a tie within 0.01 goes to the lower rate, and a run is
discarded if its English loss exceeds 3.5.

| Peak learning rate | Italian dev bpb ↓ | English loss (CE) ↓ |
|---|---:|---:|
| 50B (start) | 2.215 | 2.796 |
| 1× | **1.366** | 3.186 |
| ½× | 1.411 | 2.996 |
| ¼× | 1.490 | 2.900 |

1× won and was used for every model. It also forgot the most English (+14% loss vs. +7% at ½), and ½ was slowly
closing the gap (0.089 → 0.032 bpb during the constant phase), so with more tokens a lower rate might have done as
well.

**Evaluation.** We measured three things.

- *Italian quality*: bpb on the whole dev split; the test split was used only once, at the end, so that no choice
  could be tuned on it.
- *English retention*: the course's validation loss and four standard zero-shot benchmarks (HellaSwag, PIQA,
  ARC-Easy, ARC-Challenge).
- *Italian abilities*, on benchmarks chosen before seeing any result: Evalita-LLM, six Italian multiple-choice
  tasks [10]; MultiBLiMP, pairs of sentences where the model must prefer the grammatical one [11]; Global PIQA,
  physical-commonsense questions written natively in Italian [12]; XCOPA, cause and effect [13]; and Italian
  translations of HellaSwag and ARC [14], all run with the course's version of lm-eval [15].

Since all models answer the same questions, we compare two models question by question (McNemar test [16] or a
paired bootstrap), correcting for the many comparisons with Holm's method [17].

## Reproduction

The exact setup, training, evaluation and inference commands, the software environment, the data and model
hashes and the tags of the code that ran are in the [README](../../README.md#how-to-reproduce). In short: one
RTX 3090 (Vast.ai), Ubuntu 24.04, Python 3.12, PyTorch 2.8.0 + CUDA 12.8, bf16, seed 1337; the code sent to each
machine is tagged (`vast-code-v1` for 50B, A, B; `vast-code-v2` for C1, C2) and every record names its tag. Each
code file has a unit test (`python -m unittest discover -s tests` in `miniple-challenge/`). B was evaluated again
on the second machine and gave identical numbers.

## Results

**Table 1. Final models.** All start from the 50B and train on 1B tokens (6,103 updates of 163,840 tokens, seed
1337); only the English replay changes. A and B test the hypothesis, C1 and C2 are the ablation. The Italian test
split was scored once. "Rise": English loss minus the 50B's. Accuracy standard errors 0.005–0.013. Best adapted
model in bold.

| Model | English replay | Italian tokens read | Italian bpb, dev ↓ | Italian bpb, test ↓ | English loss (CE) ↓ | Rise | HellaSwag ↑ | PIQA ↑ | ARC-E ↑ | ARC-C ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50B (start) | — | — | 2.2162 | 2.2137 | 2.7996 | — | .392 | .680 | .584 | .276 |
| A | 0% | 1.0B | **1.0259** | **1.0221** | 4.4829 | +1.68 | .282 | .566 | .321 | .224 |
| C1 | 10% | 0.9B | 1.0334 | — | 3.3133 | +0.51 | .311 | .618 | .453 | .230 |
| B | 20% | 0.8B | 1.0432 | 1.0395 | 3.1766 | +0.38 | .320 | .634 | .487 | **.250** |
| C2 | 40% | 0.6B | 1.0683 | — | **3.0534** | **+0.25** | **.338** | **.641** | **.519** | .245 |

Parameters, tokens and compute (rented RTX 3090; the 50B is the course's checkpoint, not a run of ours):

| Model | Total / trainable params | Consumed tokens | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---:|
| A | 146.5M / 146.5M | 999,915,520 | 5.6 | 19.25 GiB |
| C1 | 146.5M / 146.5M | 999,915,520 | 6.6 | 19.25 GiB |
| B | 146.5M / 146.5M | 999,915,520 | 5.6 | 19.25 GiB |
| C2 | 146.5M / 146.5M | 999,915,520 | 6.9 | 19.25 GiB |

**Main result: the hypothesis holds.** Both A and B learn Italian: their bpb falls from 2.22 (50B) to 1.03 and
1.04, less than half (Table 1). Without replay, English is largely forgotten: A's English loss rises from 2.80 to
4.48 (+1.68). With 20% replay, B's loss rises only to 3.18 (+0.38), that is **22% of A's rise**, well within the
threshold of 50%. The price is paid in Italian: B's bpb is **1.7% higher** than A's, just inside the threshold of
2%, and the test split, scored once, gives the same +1.7%. The English benchmarks agree: on ARC-Easy A falls from
.58 to .32, while B keeps .49. Replay also acts early: B's English loss is 3.20 after 0.25B tokens and 3.18 at 1B,
while A's keeps rising (4.33 → 4.48).

![Ablation trade-off](../../analysis/plots/en/6_ablation_compromesso.png)

*Figure 1. Ablation: Italian quality (x) against English loss (y), lower is better on both. Each ≈ number is the
English loss recovered per unit of Italian bpb lost, measured from A.*

**Ablation: how much replay is needed?** Figure 1 shows the trade-off. Going from A to C1 (10% replay) lowers the
English loss by 1.17 and costs only 0.0075 bpb of Italian: about 155 units of English recovered for each unit of
Italian lost. Going from A to B recovers 76 per unit, and from A to C2 only 34. In other words, the first 10% of
replay does most of the work: C1 removes 70% of A's English rise for 0.7% of Italian, which is 90% of B's English
gain for 44% of B's Italian cost. Beyond 10%, each extra point of replay recovers less English and costs more
Italian, although the English benchmarks keep improving up to 40%.

**Italian benchmarks.** Adaptation clearly helps where a model this small can be measured: MultiBLiMP grammar goes
from 56% to 94–96% in every model, Global PIQA from 50% to 60–67% (B vs. the 50B: p = 0.006), Italian HellaSwag
from .290 to .31–.32. The amount of replay hardly matters here: A and B do not differ significantly on any of them.
It shows only on MultiBLiMP, where C1 is best (96.0%, +1.2 points over B and +1.6 over C2); the errors left are
mostly subject–verb agreement in person and number. Evalita-LLM stays at or below chance for every model, the 50B
included; its differences reflect answer bias, not skill (B answers "positive" to 85–99% of the sentiment items,
against 16% in the labels).

Validation curves against tokens, all benchmark outputs and the paired tests are listed in the
[artifact index](#artifact-index-and-references).

## Interpretation

**What we conclude.** English replay is a cheap and effective protection against forgetting, even for a
146M-parameter model, and its returns fall quickly: about 10% gives most of the English back, so the amount of
replay should follow how much English matters rather than be as large as possible.

## Cost and limitations

One seed per model, so small differences may be noise; only 1B tokens (cut from a planned 3B before any final run)
and one English mix; the learning rate was tuned once, with 20% replay, for all models; the English validation set
is public, so English numbers are development results. The challenge's CE target belongs to the scratch tracks
and does not apply to Track F.

Compute: 5.6 (A), 5.6 (B), 6.6 (C1) and 6.9 (C2) GPU-hours on a rented RTX 3090, peak memory 19.25 GiB. Total
spend $8.59, plus about 8.5 free Kaggle T4 hours. Every attempted run, failed ones included, and its cost is in the
ledger of the [proposal](PROPOSAL.md).

## Artifact index and references

**Artifacts** (paths from the repository root):

- Records of the final runs (commands, logs, `metrics.jsonl`, evaluation JSON, hashes):
  `vast/records/rtx3090_20261211/RUN.md` (50B, A, B, the final test) and `vast/records/rtx3090_20261221/RUN.md`
  (C1, C2, B evaluated again).
- Development runs on Kaggle, failed attempts included: `kaggle/runs/`.
- Plan, decisions and run ledger: `miniple-challenge/templates/PROPOSAL.md`. Result metadata:
  `miniple-challenge/templates/result.json` (B) and `result_A.json`, `result_C1.json`, `result_C2.json`.
- Figures: `analysis/plots/en/` (data as CSV in `analysis/plots/data/`). Paired tests and error examples:
  `analysis/stats/`.
- Code: `miniple-challenge/prepare_italian_data.py`, `adapt_italian.py`, `scripts/evaluate_loss_it.py`,
  `scripts/evaluate_it_benchmarks.py`, `scripts/collect_benchmark_texts.py`, with tests in `tests/`.
- Models: Release `models-v1` of the public repository
  <https://github.com/francescopuliti/MiniPLE-Track-F-group-FFGS>, with SHA256 values in the README.

**References**

1. MiniPLE Challenge: course repository and 50B checkpoint. https://github.com/spindro/miniple-challenge, commit
   99aa2da; checkpoint `final_l3_mix.pt`, 2026.
2. M. McCloskey and N. J. Cohen. Catastrophic Interference in Connectionist Networks: The Sequential Learning
   Problem. *Psychology of Learning and Motivation*, 24:109–165. Academic Press, 1989.
3. A. Ibrahim, B. Thérien, K. Gupta, M. L. Richter, Q. Anthony, T. Lesort, E. Belilovsky and I. Rish. Simple and
   Scalable Strategies to Continually Pre-train Large Language Models. arXiv:2403.08763, 2024.
4. G. Penedo, H. Kydlíček, V. Sabolčec, B. Messmer, N. Foroutan, A. H. Kargaran, C. Raffel, M. Jaggi,
   L. Von Werra and T. Wolf. FineWeb2: One Pipeline to Scale Them All – Adapting Pre-Training Data Processing to
   Every Language. arXiv:2506.20920, 2025.
5. G. Penedo, H. Kydlíček, L. Ben allal, A. Lozhkov, M. Mitchell, C. Raffel, L. Von Werra and T. Wolf. The
   FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. arXiv:2406.17557, 2024.
6. G. Sarti and M. Nissim. IT5: Text-to-text Pretraining for Italian Language Understanding and Generation. In
   *Proceedings of LREC-COLING 2024*, pages 9422–9433, Torino, Italy. ELRA and ICCL, 2024.
7. K. Jordan, Y. Jin, V. Boza, J. You, F. Cesista, L. Newhouse and J. Bernstein. Muon: An optimizer for hidden
   layers in neural networks. Blog post, https://kellerjordan.github.io/posts/muon/, 2024.
8. S. Hu, Y. Tu, X. Han, C. He, G. Cui, X. Long, Z. Zheng, Y. Fang, Y. Huang, W. Zhao et al. MiniCPM: Unveiling
   the Potential of Small Language Models with Scalable Training Strategies. arXiv:2404.06395, 2024.
9. Y. Wang, Z. Fu, J. Cai, P. Tang, H. Lyu, Y. Fang, Z. Zheng, J. Zhou, G. Zeng, C. Xiao, X. Han and Z. Liu.
   Ultra-FineWeb: Efficient Data Filtering and Verification for High-Quality LLM Training Data. arXiv:2505.05427,
   2025.
10. B. Magnini, R. Zanoli, M. Resta, M. Cimmino, P. Albano, M. Madeddu and V. Patti. Evalita-LLM: Benchmarking
    Large Language Models on Italian. arXiv:2502.02289, 2025.
11. J. Jumelet, L. Weissweiler, J. Nivre and A. Bisazza. MultiBLiMP 1.0: A Massively Multilingual Benchmark of
    Linguistic Minimal Pairs. arXiv:2504.02768, 2025. Published in Transactions of the ACL.
12. T. A. Chang, C. Arnett, A. Sadallah et al. Global PIQA: Evaluating Commonsense Reasoning Across 100+ Languages
    and Cultures. arXiv:2510.24081, 2025.
13. E. M. Ponti, G. Glavaš, O. Majewska, Q. Liu, I. Vulić and A. Korhonen. XCOPA: A Multilingual Dataset for
    Causal Commonsense Reasoning. In *Proceedings of EMNLP 2020*, pages 2362–2376. ACL, 2020.
14. V. D. Lai, C. Van Nguyen, N. T. Ngo, T. Nguyen, F. Dernoncourt, R. A. Rossi and T. H. Nguyen. Okapi:
    Instruction-tuned Large Language Models in Multiple Languages with Reinforcement Learning from Human Feedback.
    arXiv:2307.16039, 2023.
15. L. Sutawika, H. Schoelkopf, L. Gao, B. Abbasi, S. Biderman, J. Tow et al. EleutherAI/lm-evaluation-harness.
    Zenodo, https://doi.org/10.5281/zenodo.12608602, 2024. We use the commit pinned by the course, d6de816.
16. Q. McNemar. Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages.
    *Psychometrika*, 12(2):153–157, 1947.
17. S. Holm. A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*,
    6(2):65–70, 1979.
