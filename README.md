# OTTO – Multi-Objective Recommender System

> Solution to the Kaggle competition **[OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system)**:
> from the beginning of an e-commerce session, predict the next **clicks**, **add-to-carts** and **orders**.

| At a glance | |
|---|---|
| **Result (late submission, v0.4.1)** | **0.54718 (private) / 0.54858 (public)** |
| **Method** | co-visitation graphs + item2vec embeddings to generate candidates, then a linear blend of scores whose weights are tuned on disjoint sessions |
| **No learned model** | every component is evaluated by an ablation with confidence intervals |
| **Data** | 12.9 M training sessions (216.7 M events), 1.67 M test sessions |
| **Code** | Python (pandas, numpy, pyarrow, gensim), 20 unit tests, ready-to-run Kaggle notebook |

### Table of contents

1. [Problem formulation](#1-problem-formulation)
2. [Solution architecture](#2-solution-architecture)
3. [Approach and justification of the choices](#3-approach-and-justification-of-the-choices)
4. [Execution workflow](#4-execution-workflow)
5. [Implementation (file – role – mechanism)](#5-implementation-file--role--mechanism)
6. [Choice of hyperparameters and fixed parameters](#6-choice-of-hyperparameters-and-fixed-parameters)
7. [Results and interpretations](#7-results-and-interpretations)
8. [Limitations and improvements](#8-limitations-and-improvements)
9. [Compliance with the competition rules](#9-compliance-with-the-competition-rules)
10. [Repository reuse guide](#10-repository-reuse-guide)
11. [Data, license and credits](#11-data-license-and-credits)

---

## 1. Problem formulation

**Context.** OTTO is the largest German online shop. The competition asks for a *multi-objective* recommender system: from the events observed at the beginning of a session, predict what happens **after** the truncation point. The competition is over (closed on January 31, 2023); late submissions are still possible and are scored.

**Data.**

| File | Content | Volume |
|---|---|---|
| `train.jsonl` | complete sessions | 12,899,779 sessions, 216.7 M events, 11.3 GB |
| `test.jsonl` | sessions truncated at a random instant | 1,671,803 sessions, 6.9 M events, 0.4 GB |
| `sample_submission.csv` | example of the format | 5,015,409 rows |

An event is a triplet `(aid, ts, type)`: article identifier, Unix timestamp (ms) and type ∈ {`clicks`, `carts`, `orders`}.

**Task.** For each test session and for each of the three types, produce an ordered list of at most **20 articles** that will occur after the truncation.

| Type | Ground truth |
|---|---|
| `clicks` | the **next** clicked article (a single one) |
| `carts` | **all** articles added to the cart after the truncation |
| `orders` | **all** articles ordered after the truncation |

**Metric.** Recall@20 per type, then a weighted average:

```
score = 0.10 · R_clicks + 0.30 · R_carts + 0.60 · R_orders
R_type = Σ_sessions |predicted ∩ ground truth| / Σ_sessions min(20, |ground truth|)
```

The recall is micro-averaged (sessions with many targets weigh more); **orders count for 60%**.

**Submission format.** A CSV `session_type,labels`: one row per (session, type) pair, i.e. 1,671,803 × 3 = 5,015,409 rows, with at most 20 identifiers separated by spaces.

**Difficulties.**

1. **Short and anonymous** sessions: no user profile, little history.
2. A catalog of the order of a million articles: it is impossible to score the whole catalog for every session.
3. **Three objectives** with different semantics (browse, set aside, buy) and very unequal weights.
4. Volume: 11 GB of JSONL, to be processed with bounded memory and compute time (Kaggle CPU).

---

## 2. Solution architecture

![Solution architecture](figures/architecture_en.png)

*LaTeX source: [`figures/architecture.tex`](figures/architecture.tex) — compilation: `pdflatex architecture.tex`, then, for a PNG: `pdftoppm -png -r 200 -singlefile architecture.pdf architecture`.*

**Reading the figure.**

| Layer | Input | Output | Code |
|---|---|---|---|
| Data | raw JSONL | parquet with compact types | `data.py` |
| 1. Candidate sources | events (train, or train + observed test) | six "article → weighted neighbors" graphs | `covisitation.py`, `embeddings.py` |
| 2. Session profile and candidates | beginning of the session + graphs | a table of candidates with one score per source | `candidates.py` |
| 3. Score per objective | source scores + weights | top-20 per session and per type | `scoring.py` |
| Tuning | candidate cache + ground truth | blend weights (`weights.json`) | `tune.py` |
| Evaluation / output | predictions | ablation, coverage, CIs / `submission.csv` | `metrics.py`, `submission.py` |

Both modes share layers 1 to 3: what is validated is exactly what is submitted. In `validate`, the graphs are built on the first three weeks of the train set; in `predict`, on the whole train set **plus** the observed events of the test set (these are inputs, not targets).

---

## 3. Approach and justification of the choices

### 3.1 General idea

Sessions have no user identity: the available signal is (a) **what the session has already done** and (b) **what other sessions did with the same articles**. The solution therefore generates **candidates** from neighborhood graphs, then **ranks** them with a linear blend of scores. No model is trained: every decision is readable and can be tested by ablation.

### 3.2 Design decisions

| Decision | Justification | Status |
|---|---|---|
| **Co-visitation** (article–article graphs) | the session plays the role of the user; inexpensive, explainable method suited to the volume | public practice |
| **One graph per type of relation**: `browse` (24 h), `cart` (24 h, neighbor weighted by its type), `buy` (carts/orders, 14 days) | browsing, add-to-cart intent and co-purchase do not have the same semantics; mixing them drowns the rare purchase signal in abundant browsing | hypothesis tested: **not confirmed** (§7.2) |
| **Directed graph `next`** (A then B), weight 1/position gap | we predict the *next* event: symmetric graphs mix "before" and "after"; the immediate successor weighs the most | measured (§7.3) |
| **Popularity normalization** (`browse_n`): `w / (out_deg(x)^0.5 · in_deg(y)^0.5)` | without it, the best neighbors are best-sellers, linked to almost everything; with 0.5 we obtain a cosine-type similarity | measured (§7.3) |
| **item2vec embeddings** (`i2v`): Word2Vec skip-gram, session = sentence | links articles never seen together but that appear in close contexts, which co-visitation (direct co-occurrence) cannot capture | measured (§7.3) |
| **Weighted session profile**: `0.85^age × type weight` (click 1, cart/order 3) | intent drifts (the last article is the best clue); a cart or an order is a stronger signal than a click | design choice |
| **Articles already seen are candidates** | users often come back to an article they already viewed, especially for clicks and orders | measured (`history_only`, §7.2) |
| **Scores normalized per session** (max = 1) | makes the sources comparable with each other and independent of the data volume (3 weeks in validation, 4 in test) | design choice |
| **Linear blend** | each weight reads as a relative importance: defensible and explainable | design choice |
| **Weight tuning with `tune`** (tuning on one half of the validation sessions, holdout on the other) | the ablation shows that the default weights are misspecified; tuning on disjoint sessions measures the gain honestly | measured (§7.5) |
| **Temporal validation** (last week of the train set, sessions truncated at random) | imitates the test set (which follows the train set in time) and avoids leaking the future | methodological choice |
| **Padding with popular articles** | guarantees 20 distinct articles per row at no cost | design choice |

### 3.3 Alternatives set aside

- **Neural network / sequence model**: high compute cost on 216 M events and little explainability; extension path (§8).
- **Learned reranker (LightGBM)**: tried as an exploration (outside the repository); real precision gain in local validation but greater complexity and no submission; the choice of this repository is explainability (§7.6, §8).

---

## 4. Execution workflow


![Execution workflow](figures/execution_workflow.png)


| # | Step | Command | Input → output | Measured duration (Kaggle CPU) |
|---|---|---|---|---|
| 1 | Conversion | `python -m otto.cli prepare --raw-dir <OTTO> --parquet-dir data/parquet` | JSONL → parquet (1.8 GB) | ≈ 9 min |
| 2 | Validation | `python -m otto.cli validate --parquet-dir data/parquet --cache-dir cache --train-every 4` | parquet → `reports/metrics.json` + cache (graphs, candidates) | ≈ 33 min (1/4 of the sessions) |
| 3 | Weight tuning | `python -m otto.cli tune --cache-dir cache --out reports/weights.json` | cache → `weights.json` | a few seconds |
| 4 | Prediction | `python -m otto.cli predict --parquet-dir data/parquet --cache-dir cache --train-every 4 --weights reports/weights.json --out submission.csv --sample-submission <OTTO>/sample_submission.csv` | parquet → `submission.csv` | ≈ 72 min without cache, ≈ 20 min with the graphs cached |
| 5 | Checks | notebook check cell | 5,015,409 rows, 20 identifiers per row, no duplicates | seconds |
| 6 | Upload | the competition's "Late Submission" page | `submission.csv` → private / public score | – |

**Running on Kaggle** (no 11 GB download: the data is mounted in `/kaggle/input`): the notebook `notebooks/run_on_kaggle.ipynb` chains the steps above (code copy, `gensim` check, conversion or reuse of the parquet files, `validate`, `tune`, `predict`, checks).

**Runs carried out for this repository.**

| Version | Configuration | Validation time | Prediction time |
|---|---|---|---|
| 0.2 | 3 graphs, default weights, all sessions | ≈ 1 h 30 | ≈ 2 h 25 |
| 0.4.1 | 6 sources, tuned weights, 1 session out of 4 | ≈ 33 min | ≈ 72 min (≈ 20 min with cache) |

---

## 5. Implementation (file – role – mechanism)

| File | Role | Mechanism |
|---|---|---|
| `src/otto/config.py` | task constants and hyperparameters | `TYPES`, `METRIC_WEIGHTS = {0.10 ; 0.30 ; 0.60}`, `TOP_N = 20`; `Config` dataclass (all the values of section 6), modifiable from the command line |
| `src/otto/data.py` | data preparation and validation | `jsonl_to_parquet`: line-by-line reading, flattening, `ts` in seconds (int32), one parquet file per slice of 100,000 sessions; `load_events` / `ensure_sorted`: checks in O(n) that sessions are contiguous; `iter_session_chunks`: blocks of whole sessions; `make_validation_split`: cut at `ts_max − 7 d`, sessions starting after it, uniform truncation in [1, n−1], targets = next click / future carts / orders; `sample_sessions` |
| `src/otto/covisitation.py` | co-visitation graphs | `SPECS` (`browse`, `cart`, `buy`, `next`); `_chunk_pairs`: keeps the last 30 events of each session, self-join on the session, filters window and direction (directed graph), deduplicates pairs per session, applies the weight (time, type, 1/gap or 1); `accumulate_pairs`: aggregates by blocks, merges every 8 blocks, prunes beyond 150 M rows; `normalize_pairs`; `_topk`: keeps the 40 best neighbors per article; `build_covisitation_pair`: raw and normalized graph in a **single pass** |
| `src/otto/embeddings.py` | item2vec embeddings | `_write_corpus`: one session per line (last 100 events, sessions of at least 2 articles); `train_item2vec`: `gensim.Word2Vec(corpus_file=…, sg=1, negative=5)`; `knn_graph`: matrix product by blocks of 500 queries, `argpartition` for the 40 nearest by cosine, restricted to the 200,000 most frequent articles |
| `src/otto/candidates.py` | session profile and candidates | `build_context`: builds or reloads the graphs (cache with a **fingerprint**: parameters, size and dates of the data); `_hist_table`: weight `0.85^age × type`, normalized per session; `_graph_scores`: `Σ hist × edge weight`, top-20, normalized per session; `build_candidates`: union (history, base sources, popular, extra sources) then one score column per source; `top_popular`: last 7 days (click 1, cart 3, order 6) |
| `src/otto/scoring.py` | final score | `WEIGHTS` (default weights), `VARIANTS` (ablation: `history_only`, `graphs_only`, `single_graph`, `final`), `load_weights`, `score` (linear blend), `top_n_per_session` (stable sort), `pad_with_popular` (cross join + anti-join for 20 distinct articles) |
| `src/otto/tune.py` | weight tuning | `split_halves` (even / odd session rank); `FastEval`: evaluates a weight vector in about one second (`lexsort`, `reduceat`); `coordinate_ascent`: coordinate search on a grid (3 passes); `run_tune`: tuning on half A, holdout on half B, gap to the default weights with a bootstrap CI |
| `src/otto/metrics.py` | evaluation | `recall_at_20` (micro-average), `weighted_score`, `evaluate`, `candidate_coverage` (upper bound), `coverage_by_source`, `hits_and_cap`, `bootstrap_from_arrays` (session resampling **paired** across variants) |
| `src/otto/pipeline.py` | orchestration | `run_validation` (split, graphs, candidates, ablation, coverage, bootstrap, cache writing) and `run_prediction` (graphs on train + observed test, candidates by blocks, padding, writing) |
| `src/otto/submission.py` | submission file | `to_labels` (concatenates the identifiers), `write_submission`, `check_submission` (columns, uniqueness, ≤ 20 identifiers, keys identical to `sample_submission.csv`) |
| `src/otto/cli.py` | interface | sub-commands `prepare`, `validate`, `tune`, `predict`; options `--train-every`, `--extra-sources`, `--cache-dir`, `--weights`, etc. |
| `scripts/make_synthetic.py` | synthetic data | generates a mini dataset in the OTTO format (article categories, power-law popularity) to test without the real data |
| `tests/test_otto.py` | 20 unit tests | metric, metric weights, co-visitation (pair weight, `buy` graph, directed graph, normalization), absence of leakage in the split, padding, top-n, per-objective weights, equivalence of `FastEval` with the official metric, bootstrap, graph cache, item2vec, missing `gensim`, coverage by source, balance of the `tune` split |
| `notebooks/run_on_kaggle.ipynb` | Kaggle execution | 7 cells: code, `gensim`, parquet files, validation, tuning, prediction, checks |
| `figures/architecture.tex/.pdf/.png` | architecture diagram | TikZ source compilable with `pdflatex` |
| `reports/` | results | `RESULTS.md` (provenance of every number), `weights.json`, `metrics_v02_full.json` |
| `requirements.txt`, `pyproject.toml`, `.gitignore`, `LICENSE` | project | dependencies, `src/` layout, exclusion of the data (rule 7.B), MIT license |

---

## 6. Choice of hyperparameters and fixed parameters

> **Principle.** Only the **blend weights** were tuned from the data (`tune`, §7.5). All the other values are fixed a priori, by design or from public practices; **no hyperparameter search** was carried out.

### 6.1 `Config` parameters

| Parameter | Value | Role | Justification | Status |
|---|---|---|---|---|
| `covis_max_events` | 30 | last events kept per session to form pairs | bounds the number of pairs per session (≤ 870 ordered): cost linear in the number of sessions | fixed |
| `covis_top_k` | 40 | neighbors kept per article | the full matrix is too large; only the strong neighbors are useful | fixed |
| `covis_max_rows` | 150,000,000 | intermediate pruning threshold | bounds memory during aggregation | fixed |
| `covis_chunk_sessions` | 50,000 | block size for the pairs | compatible with Kaggle's memory | fixed |
| `hist_len` | 20 | session events used | intent drifts: old events bring little | fixed |
| `hist_decay` | 0.85 | decay per event | weight 0.44 at 5 events, 0.20 at 10 | fixed |
| `cand_top_n` | 20 | neighbors kept per source | as many as the output size, without blowing up the number of rows | fixed |
| `n_popular_fill` / `n_popular_list` | 10 / 100 | popular articles added / padding list | safety net for sessions without neighbors | fixed |
| `chunk_sessions` | 50,000 | block size for the candidates | memory | fixed |
| `pop_norm_alpha` | 0.5 | exponent of the popularity normalization | 0.5 gives a cosine-type similarity | fixed |
| `i2v_dim` | 64 | embedding dimension | quality / memory trade-off | fixed |
| `i2v_window` | 5 | context window | local context of a session | fixed |
| `i2v_epochs` | 3 | training passes | quality / time trade-off | fixed |
| `i2v_min_count` | 5 | minimum frequency of an article | unreliable vectors below it | fixed |
| `i2v_max_items` | 200,000 | articles that have neighbors | exact search is quadratic | fixed |
| `i2v_max_events` | 100 | last events per session for training | bounds the corpus size | fixed |
| `val_days` | 7 | length of the validation period | reproduces the gap between train and test | fixed |
| `val_sessions` | 100,000 | validation sessions evaluated | precision / time trade-off | fixed |
| `seed` | 42 | random seed | reproducibility | fixed |
| `train_every` | 1 (default); **4** for the submitted version | keeps 1 training session out of k | compute-time constraint | fixed |
| `extra_sources` | `next, browse_n, i2v` | extra candidate sources | see §3.2 | fixed |

### 6.2 Constants written in the code

| Constant | Value | File |
|---|---|---|
| Windows: `browse`, `cart`, `next` / `buy` | 24 h / 14 days | `covisitation.py` |
| `browse` weight | `1 + 3·(ts − t0)/(t1 − t0)` (from 1 to 4 depending on the date) | `covisitation.py` |
| `cart` weight according to the neighbor's type | click 1, cart 6, order 3 | `covisitation.py` |
| `next` weight | 1/position gap (immediate successor = 1) | `covisitation.py` |
| History weight according to the type | click 1, cart 3, order 3 | `candidates.py` |
| Popular articles | last 7 days; click 1, cart 3, order 6 | `candidates.py` |
| Word2Vec | skip-gram (`sg=1`), `negative=5`, all cores | `embeddings.py` |
| `tune` grid | {0 ; 0.25 ; 0.5 ; 1 ; 2 ; 4}, 3 passes | `tune.py` |
| Bootstrap | 300 resamples, 95% CI, seed 0 | `metrics.py` |

### 6.3 Blend weights

| Objective | Default weights (design) | Weights tuned by `tune` (submitted version) |
|---|---|---|
| `clicks` | hist 1.0; browse 0.5 | hist 1; browse 0.0625; next 0.0625 |
| `carts` | hist 0.5; browse 0.5; cart 1.0 | hist 1; browse 0.0625; cart 0.0625; next 0.0625 |
| `orders` | hist 0.5; cart 0.5; buy 1.0 | hist 1; cart 0.0625 |

The sources that are not listed have a zero weight. The coarse grid explains the 0.0625 values (= 0.25 / 4).

---

## 7. Results and interpretations

> All the numbers come from runs on Kaggle (CPU). The details and the provenance of every value are in [`reports/RESULTS.md`](reports/RESULTS.md). "Local" refers to the local validation (last week of the train set, 100,000 sessions).

![kaggle submission](figures/otto_submission.png)

### 7.1 Summary

| Version | Configuration | Local (weighted) | Kaggle private / public |
|---|---|---|---|
| 0.2 | 3 graphs, default weights, all sessions | 0.4273 | 0.46663 / 0.46715 |
| **0.4.1** | 6 sources, tuned weights, 1 session out of 4 | ≈ 0.518 (holdout) | **0.54718 / 0.54858** |

The two versions differ by several factors at once (weights, sources, share of the data): the gain cannot be attributed to a single one. The gap between private and public scores is small (0.0014 for version 0.4.1).

### 7.2 Ablation (version 0.2, all sessions, Recall@20)

| Variant | Clicks | Carts | Orders | Weighted |
|---|---|---|---|---|
| `popular` | 0.0073 | 0.0062 | 0.0045 | 0.0053 |
| `history_only` | 0.3277 | 0.3089 | **0.5522** | **0.4568** |
| `graphs_only` | 0.2603 | 0.1705 | 0.1547 | 0.1700 |
| `single_graph` | 0.5053 | 0.3441 | 0.4644 | 0.4324 |
| `final` (default weights) | 0.5091 | 0.3436 | 0.4556 | 0.4273 |
| candidate coverage | 0.5395 | 0.4327 | 0.6267 | – |

**Interpretation.**

1. **Personalization is the dominant factor**: from 0.005 (popular articles) to about 0.43.
2. **The "one graph per objective" hypothesis is not confirmed**: `single_graph` (a single graph) does better than `final` (weighted gap +0.005 with all sessions; **+0.0215, 95% CI [+0.0175; +0.0253]** in version 0.4).
3. **The session history is the strongest signal**, especially for orders: `history_only` obtains 0.5522 against 0.4556 for `final`. Almost all orders concern articles already seen or added to the cart; when blended with the `buy` graph (weight 1.0 against 0.5 for the history), `final` pushes neighbors ahead of history articles.
4. **The graphs alone are weak** (0.17): they only bring value as a complement to the history, mainly for clicks.

### 7.3 Candidate coverage by source (version 0.4, `--train-every 4`)

Coverage is the share of the ground truth present among the candidates: it is an **upper bound** on the Recall@20 for any ranking applied to these candidates.

| Sources | Clicks | Carts | Orders | Candidates / session |
|---|---|---|---|---|
| base (history + browse + cart + buy + popular) | 0.5114 | 0.4153 | 0.6132 | 47.0 |
| + `browse_n` | 0.5263 | 0.4244 | 0.6176 | 56.7 |
| + `next` | 0.5265 | 0.4229 | 0.6174 | 52.2 |
| + `i2v` | 0.5294 | 0.4270 | 0.6187 | 59.5 |
| all sources | 0.5504 | 0.4395 | 0.6256 | 72.9 |

**Interpretation.**

- All sources together: +0.039 (clicks), +0.024 (carts), +0.012 (orders); i.e. about +0.019 on the weighted coverage (0.544 → 0.562), for **+55% candidates**. The individual gains partly overlap (sum 0.022; together 0.019).
- **`next` is the most economical source**: about +5 candidates for +0.015 of click coverage. `i2v` brings the most in absolute value (+0.018) but costs the most (≈ +12 candidates).
- **Orders** (60% of the score) barely move: their target is almost always already in the session history.

### 7.4 Ablation with confidence intervals (version 0.4, `--train-every 4`)

| Variant | Weighted | 95% CI | Paired gap with `final` |
|---|---|---|---|
| `history_only` | 0.4508 | [0.4439; 0.4586] | +0.0664 [+0.0602; +0.0717] |
| `single_graph` | 0.4059 | [0.3984; 0.4137] | +0.0215 [+0.0175; +0.0253] |
| `final` | 0.3844 | [0.3776; 0.3921] | — |
| `graphs_only` | 0.1504 | – | – |

The paired gaps (same resampled sessions) do not contain zero: on this sample, `single_graph` and `history_only` are **significantly** better than `final`.

### 7.5 Weight tuning (`tune`)

Tuned on 50,000 sessions, checked on 50,000 others (disjoint), `--train-every 4`.

| Objective | Default weights (holdout) | Tuned weights (holdout) |
|---|---|---|
| Clicks | 0.4838 | 0.4889 |
| Carts | 0.3233 | 0.3860 |
| Orders | 0.4051 | **0.5883** |
| **Weighted gap** | | **+0.1295, 95% CI [+0.1230; +0.1357]** |

**Interpretation.**

1. **The history dominates**: weight 1 against 0.0625 for the graphs, which mainly serve to fill the remaining places of the top-20 after the articles already seen. This result is consistent with the ablation.
2. **`buy`, `browse_n` and `i2v` receive a zero weight**: in this linear blend with a coarse grid, their extra candidates do not improve the top-20. The coverage gain (§7.3) is therefore not exploited by this ranker; a learned model might take advantage of it (not measured).
3. **The ranking is close to the candidate ceiling**: the tuned recall reaches about 89% (clicks), 88% (carts) and 94% (orders) of the coverage (approximate comparison: coverage on 100,000 sessions, recall on the holdout half). What remains to be gained is mostly in **candidate generation**.
4. The fast evaluator of `tune` ignores the padding with popular articles: the recalls are very slightly underestimated.

### 7.6 Kaggle leaderboard

- **0.46663 → 0.54718 (private)** between versions 0.2 and 0.4.1 (+0.081). The local validation predicted a larger gain (+0.13 on the holdout) but in the same direction.
- **The local validation is pessimistic** by about 0.03 to 0.04 compared with the leaderboard in both cases; the cause is not identified (leads: a different session truncation distribution, graphs built on four weeks in test against three in validation, a sample of 100,000 sessions).
- A **LightGBM reranker** tried as an exploration (outside the repository) reached 0.542 in local validation on all sessions, against 0.426 for the blend with default weights; it was not submitted: its gain is not measured on the leaderboard.

---

## 8. Limitations and improvements

### 8.1 Limitations

| # | Limitation | Effect |
|---|---|---|
| 1 | Validation on a sample of 100,000 sessions, a single random cut per session | differences of a few thousandths must be interpreted with caution |
| 2 | Weights tuned and checked on the same validation week (disjoint sessions, not period); coarse grid | gain probably slightly optimistic |
| 3 | Submitted version built with 1 training session out of 4 | the effect of the share of data is not measured |
| 4 | Leaderboard gain due to several simultaneous changes | not attributable to a single factor |
| 5 | No learned model in the repository | precision margin not exploited (§7.6) |
| 6 | Type weights (1/6/3), windows and decay inherited from public practices | not optimized |
| 7 | Unexplained gap between local validation and leaderboard | the local validation underestimates the score |
| 8 | Three sources (`buy`, `browse_n`, `i2v`) have a zero weight in the linear blend | compute cost without measured benefit at this level |

### 8.2 Improvement paths

| Path | Motivation | Cost |
|---|---|---|
| **Learned reranker** (LightGBM, one model per objective, on the seven scores) | test whether the zero-weight sources help a non-linear ranker; local gain already observed | medium |
| **Submit other variants** (`history_only`, `single_graph`, isolated sources) | check on the leaderboard the conclusions of the ablation, which are local so far | low (with cache) |
| **Run on all sessions** (`--train-every 1`) | measure the effect of the share of the data | medium to high |
| **Per-objective history weights** (value the articles added to the cart for orders) | orders almost always concern articles from the cart | low |
| **Finer weight grid**, logistic regression on the scores | reduce optimism and refine the blend | low |
| **Several cuts per session** for the validation | reduce the variance | low |
| **New sources** (other windows, extended directed graphs, conditional popularity) | coverage remains the ceiling (0.55 / 0.44 / 0.63) | medium |
| **Sequence model** (GRU4Rec, transformer) | capture the order of events | high |
| **Performance**: cuDF/Polars, parallelization by blocks | reduce compute times | medium |
| **Understand the local / leaderboard gap** | calibrate the validation | medium |

---

## 9. Compliance with the competition rules

Reading of the competition's official rules (sections cited in parentheses). The project is a **late submission**: not eligible for prizes.

| Rule | Requirement | Project situation |
|---|---|---|
| One account per participant (B.6.A) | a single Kaggle identity | submissions made from a single Kaggle account |
| No private code sharing during the competition (B.8.A) | forbidden outside a team | **individual** participation; the competition being over, the code is shared after the closing |
| Submission limit | 5 per day | respected (see the Kaggle submission history) |
| Selection of 2 final submissions | for judging | not applicable (late submission) |
| External data (B.7.C) | public and accessible to all | **no external data**: only the provided data is used |
| Data access and use (B.7.A) | CC-BY 4.0 license, in accordance with the rules | use for the competition and for teaching purposes |
| Data security, no redistribution (B.7.B) | do not transmit or publish the data | **data not included** in the repository; `data/`, parquet, JSONL and CSV files are excluded by `.gitignore`; the derived parquet files are kept in a **private** Kaggle dataset; the tests use synthetic data |
| No hand labeling of the test set (B.5) | forbidden | no hand labeling or human prediction of the test data |
| Open-source code (B.8.C) | dependencies under an OSI-approved license | numpy, pandas (BSD), pyarrow (Apache-2.0), gensim (LGPL-2.1), pytest (MIT), to our knowledge |
| Public code sharing (B.8.B) | allowed if it violates no third-party right; during the competition period, it had to be done on Kaggle | the competition is closed; the repository is published outside this framework (a copy as a Kaggle notebook remains possible) |
| Originality of the work (B.17) | own work, no infringement | independent reimplementation of public techniques (co-visitation, item2vec); no copied third-party code |
| AutoML tools (A.2) | allowed under license conditions | no AutoML tool used |
| Winners' obligations, open license (A.1, B.11) | MIT for winners | not applicable (not eligible for prizes); the repository is under the MIT license |
| Eligibility (B.2) | of legal age, outside excluded countries or entities | individual participation, not concerned by the listed exclusions |

> **AI assistance.** The rules do not address AI assistance. For transparency, the development of the code was assisted by Claude (Anthropic); the executions and results come from runs carried out by the author on Kaggle.

---

## 10. Repository reuse guide

### 10.1 Installation

```bash
git clone <repository-url> && cd otto-recsys
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

Python ≥ 3.10. `gensim` is required for the `i2v` source; without it, use `--extra-sources next,browse_n` (the absence of `gensim` is also detected: the source is ignored with a warning). Versions used on Kaggle: pandas 2.3.3, numpy 2.1.3, pyarrow 23.0.1, gensim 4.4.0.

### 10.2 Check the installation without the real data

```bash
python scripts/make_synthetic.py --out data/raw_synth
python -m otto.cli prepare  --raw-dir data/raw_synth --parquet-dir data/pq_synth
python -m otto.cli validate --parquet-dir data/pq_synth --val-sessions 4000 --cache-dir data/cache
python -m otto.cli tune     --cache-dir data/cache --out data/cache/weights.json
python -m otto.cli predict  --parquet-dir data/pq_synth --cache-dir data/cache --weights data/cache/weights.json --out data/sub.csv
pytest -q                   # 20 tests
```

### 10.3 Reproduce the results

Follow the workflow of §4 with `--train-every 4` (results of the submitted version) or `--train-every 1` (all sessions). In a Kaggle notebook, add the competition and a dataset containing this repository, then run `notebooks/run_on_kaggle.ipynb`.

### 10.4 Adapt the code to another session dataset

Format expected after `prepare`: an events DataFrame sorted by session then by time, with columns `session` (int32), `aid` (int32), `ts` (seconds, int32), `type` (int8, 0/1/2). For other event types, adapt `TYPES`, `TYPE2ID` and `METRIC_WEIGHTS` in `config.py`, as well as the per-type weights (`TYPE_WEIGHT_Y`, `HIST_TYPE_W`).

### 10.5 Add a candidate source

1. Write a function that returns a graph `DataFrame(aid_x, aid_y, wgt, rank)` (neighbors of each article).
2. Register it in `EXTRA_GRAPHS` and in `build_context` (`candidates.py`) with its cache fingerprint (`_graph_meta`).
3. It automatically becomes a score column; `validate` displays its coverage and `tune` assigns it a weight.

### 10.6 Modify or load weights, add an ablation variant

- Default weights: `WEIGHTS` in `scoring.py`. Tuned weights: `--weights reports/weights.json` (key `weights`; zero weights are ignored).
- New ablation variant: add an entry to `VARIANTS` (`scoring.py`); it will be evaluated, with a confidence interval, by `validate`.

### 10.7 Troubleshooting

| Symptom | Probable cause | Solution |
|---|---|---|
| `gensim` not found | library missing (Internet disabled on Kaggle) | enable it and `pip install gensim`, or `--extra-sources next,browse_n` |
| memory saturated | large graphs | `--train-every 4`, or `--covis-max-rows 80000000` |
| the cache is ignored | the fingerprint no longer matches (parameters, `--train-every`) | normal: the graphs are rebuilt |
| old results after an update | the notebook copies the first `src/otto` found in `/kaggle/input` | update the code dataset; cell 1 displays all the copies found |
| `/kaggle/working` empty on resume | files are erased at the end of the session | save a notebook version or download the outputs |

---

## 11. Data, license and credits

- **Data**: © OTTO, CC-BY 4.0 license, subject to the competition rules; it is **not** redistributed in this repository. Dataset presentation: [otto-de/recsys-dataset](https://github.com/otto-de/recsys-dataset).
- **Code**: MIT license (see `LICENSE`).
- **References**: co-visitation (public technique, widely documented by the competition participants); item2vec: Barkan & Koenigstein, *Item2Vec: Neural Item Embedding for Collaborative Filtering*, 2016; Word2Vec trained with the `gensim` library.
- **Transparency**: development assisted by Claude (Anthropic); results from the author's runs on Kaggle.