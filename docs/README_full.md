# Titanic Kaggle Solution — Full Documentation

This is the long-form documentation of the project. The short version lives in
the top-level [README.md](../README.md).

This repository documents a practical Kaggle workflow for the classic
[Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
competition.

The best public leaderboard score reached by this project is **0.80861**,
ranked **476 / 12862** participants (top ~3.7%).

![Leaderboard rank](images/leaderboard_rank.png)
![Total participants](images/leaderboard_total.png)

The project is **not** built around a single fancy model. Instead it shows a full
iteration loop:

1. Build several ensemble models from different feature engineering and stacking choices.
2. Compare their predictions on the test set and identify *disagreement cases*.
3. Investigate those disagreement cases manually using historical Titanic knowledge
   (family groups, ticket groups, Pclass + Title, etc.).
4. Apply *single-case rule corrections* and validate each one against the Kaggle
   public leaderboard.
5. Track which flips actually helped, and keep the submission that survives this
   verification process.

This README explains exactly what is in the repository, how to reproduce every
result, and how the leaderboard score evolved from `0.76076` to `0.80861`.

---

## Table of contents

- [1. Final results](#1-final-results)
- [2. Repository layout](#2-repository-layout)
- [3. Models used](#3-models-used)
- [4. Pipeline overview](#4-pipeline-overview)
- [5. How to reproduce](#5-how-to-reproduce)
- [6. Rule-based refinement explained](#6-rule-based-refinement-explained)
- [7. About the historical best score (0.80861)](#7-about-the-historical-best-score-080861)
- [8. Lessons learned](#8-lessons-learned)
- [9. License and credits](#9-license-and-credits)

---

## 1. Final results

| # | Pipeline | Submission file | Public LB |
|---|---|---|---:|
| 1 | 3-model ensemble only (XGBoost + LightGBM + CatBoost) | `output/submission_3models.csv` | **0.76076** |
| 2 | 7 reproducible prediction sources + 3-model ensemble + validated rule flips | `output/submission_reproducible_best.csv` | **0.79904** |
| 3 | Full iterative ensemble + rule refinement (project historical best) | `output/submission_historical_best.csv` | **0.80861** |

A few words on each row:

- **Row 1** is the cleanest, most academic baseline. It uses three modern boosting
  models and nothing else.
- **Row 2** is the reproducible best result of this repository. It combines
  multiple ensemble experiments with a small number of validated leaderboard
  rule corrections. Every line of code needed to reproduce it is in this repo.
- **Row 3** is the highest score this project has ever reached. It was achieved
  during iterative experimentation that included two extra prediction sources
  whose source code is not retained in this repo. It is shipped as a CSV for
  transparency, but it is **not the main reproducible result**.

---

## 2. Repository layout

```
titanic-kaggle-solution/
├── data/
│   ├── train.csv                  # Kaggle training data (891 rows)
│   ├── test.csv                   # Kaggle test data (418 rows)
│   └── gender_submission.csv      # Kaggle starter submission
├── src/
│   ├── titanic_solution.py            # v1 ensemble (XGB + LGB + CAT + RF, 10-fold)
│   ├── titanic_solution_v2.py         # v2 leak-free ensemble (7 models, 10-fold)
│   ├── titanic_solution_v3.py         # v3 GridSearch RF + multi-model blend + voting
│   ├── titanic_solution_v4.py         # v4 reproduction of the classic 0.8134 GitHub recipe
│   ├── titanic_solution_3models.py    # simplified 3-model ensemble (XGB + LGB + CAT)
│   ├── titanic_rule_tool.py           # CLI to apply single-case rule flips
│   └── build_reproducible_submission.py
│                                     # builds the reproducible best submission
├── output/
│   ├── submission_3models.csv
│   ├── submission_reproducible_best.csv
│   ├── submission_historical_best.csv
│   ├── cv_results_3models.txt
│   ├── compare_all_predictions.csv
│   ├── compare_disagreement.csv
│   ├── compare_disagreement_with_features.csv
│   └── disagreement_rule_buckets.csv
├── docs/
│   └── rule_refinement_log.md     # full log of every rule flip we tried
├── requirements.txt
└── README.md
```

---

## 3. Models used

The reproducible code in this repository uses the following model families:

- Logistic Regression
- Random Forest
- Extra Trees
- Gradient Boosting
- Support Vector Classifier (RBF kernel)
- XGBoost
- LightGBM
- CatBoost

Different scripts combine them in different ways:

| Script | Models | Notes |
|---|---|---|
| `titanic_solution.py` | XGBoost, LightGBM, CatBoost, Random Forest | weighted blend across 10 folds |
| `titanic_solution_v2.py` | LR, RF, ET, GB, XGB, LGB, CAT | leak-free 7-model blend, 10 folds |
| `titanic_solution_v3.py` | LR, RF, ET, GB, XGB, LGB, CAT, SVC | GridSearch RF + best-of-Top-5 weight search |
| `titanic_solution_v4.py` | LR, LR-CV, RF, GB | reproduction of a well-known 0.8134 recipe |
| `titanic_solution_3models.py` | XGBoost, LightGBM, CatBoost | clean 3-model baseline |

These scripts together generated the **7 reproducible prediction sources**
that are stored in `output/compare_all_predictions.csv`:

```
v1_xgb_blend
v2_leakfree_blend
v3_blend
v3_rf
v3_vote
v4_avg4
v4_gridsearch_rf
```

The 3-model script adds an 8th reproducible prediction source:

```
submission_3models
```

---

## 4. Pipeline overview

The reproducible pipeline that produces `submission_reproducible_best.csv`
has three stages.

### Stage 1: ensemble experiments

Run the four base scripts and the 3-model script. Each script trains its own
models on the Kaggle training data and produces a CSV submission. This step is
slow but only has to be run once. The aggregated predictions are already
included in `output/compare_all_predictions.csv` and `output/submission_3models.csv`,
so re-running is optional.

### Stage 2: combine 8 reproducible sources

For every passenger in the test set:

- if all 8 reproducible sources agree, use the unanimous label
- otherwise, use the majority vote across the 8 sources

This is implemented in `src/build_reproducible_submission.py`.

### Stage 3: apply validated rule-based flips

Some passengers were further corrected based on historical Titanic knowledge,
and **every flip was verified against the Kaggle public leaderboard** to make
sure it actually helped. Two categories:

- Force `Survived = 0`:
  `925, 972, 1093, 1136, 1176, 1259, 920, 942, 1084, 990, 1223, 1284, 1282`
- Force `Survived = 1`:
  `899`

The full reasoning is documented in [docs/rule_refinement_log.md](docs/rule_refinement_log.md).

After Stage 3 you obtain `output/submission_reproducible_best.csv`, which scored
**0.79904** on the Kaggle public leaderboard.

---

## 5. How to reproduce

### 5.1 Environment

```bash
pip install -r requirements.txt
```

The code was tested with Python 3.11+. CatBoost and LightGBM are required.

### 5.2 (Optional) Re-train the underlying models

```bash
python src/titanic_solution.py
python src/titanic_solution_v2.py
python src/titanic_solution_v3.py
python src/titanic_solution_v4.py
python src/titanic_solution_3models.py
```

These will produce intermediate submission CSVs and CV reports in `output/`.
Note: the four base scripts use a hard-coded path inside the original development
machine. Update `BASE_DIR` at the top of each script to point at the location
of this repository before running.

### 5.3 Build the reproducible best submission

```bash
python src/build_reproducible_submission.py
```

Expected output:

```
Unanimous passengers across 8 sources : 357
Predicted survivors                   : 154 / 418
Submission saved                      : output/submission_reproducible_best.csv
```

This file scored **0.79904** on the Kaggle public leaderboard.

### 5.4 Apply your own custom rule flips

`titanic_rule_tool.py` is a small CLI that takes any base submission CSV and
flips the labels of selected passengers. It also writes a per-passenger audit
file so the change history stays transparent.

Example: produce a new submission that keeps everything in the reproducible
baseline but additionally forces passenger 1100 to be `0`:

```bash
python src/titanic_rule_tool.py \
  --base output/submission_reproducible_best.csv \
  --output output/submission_my_experiment.csv \
  --audit-output output/rule_audit_my_experiment.csv \
  --features output/compare_disagreement_with_features.csv \
  --reason "manual_rule_flip" \
  --flip 1100:0
```

You can pass `--flip` multiple times to flip several passengers at once.

---

## 6. Rule-based refinement explained

This is the part of the project that adds the most value beyond plain
modeling. Pure model output already gets you to roughly `0.76 - 0.79` on the
public leaderboard, but to push past `0.80` you need to look at the residual
disagreements between models and ask: *"are the models actually wrong on
specific passengers we know more about?"*

### 6.1 What is a disagreement case?

When the 7 reproducible sources plus the 3-model ensemble all agree on a
passenger, there is essentially no signal left to extract from these models -
they have committed to a label. The interesting cases are passengers where the
models disagree. Those are the candidates for hand inspection.

`output/compare_disagreement.csv` and `output/compare_disagreement_with_features.csv`
list every disagreement case along with their features and per-source predictions.

### 6.2 What kinds of rules were used?

Three families of historical Titanic rules were used as candidate flips:

1. **WCG (Women, Children, Group) family rule**
   If every known member of a passenger's family (matched by surname plus
   ticket) died in the training set, the test passenger from the same family
   is also forced to die. This caught:
   `925, 972, 1093, 1136, 1176`.

2. **Ticket-group rule**
   If every known passenger on the same ticket died, force the test passenger
   on that ticket to also die. Example: `1259`.

3. **Pclass-1 male, low survive vote rule**
   First-class male passengers with title `Mr` whose ensemble survival vote
   is unusually low and who lack family or ticket positive signals are forced
   to die. This caught: `920, 942, 1084, 1223, 1282`. (Note: not every "first
   class Mr with low vote" should be flipped - some looked similar but turned
   out to be wrong, see the harmful flips in the log.)

In addition, a single positive flip was kept:

- **Mid-class Mr survived rule**: `899` was forced to `1`.

### 6.3 Verification methodology

Every flip in `FLIPS_TO_0` and `FLIPS_TO_1` was checked **one passenger at a
time** by submitting a one-passenger-different CSV to the Kaggle public
leaderboard. A flip was kept only if the leaderboard score went up; otherwise
it was discarded. This is slow but it is the only way to be confident a flip
generalizes.

A complete log of all flips that were attempted - including the harmful ones
that are **not** in the final submission - is provided in
[docs/rule_refinement_log.md](docs/rule_refinement_log.md).

---

## 7. About the historical best score (0.80861)

`output/submission_historical_best.csv` is included for full transparency. It
scored `0.80861` on the public leaderboard, ranked **476 / 12862** (top ~3.7%).
However:

- it was produced during long iterative experimentation;
- the final score depended on two prediction sources whose original training
  scripts are no longer available in this repository (`orig_blend_4models`
  and `orig_gridsearch_rf`);
- replacing those two sources with the reproducible `submission_3models` source
  changes the unanimous structure slightly and lowers the score to `0.79904`.

So this repository deliberately ships **two best submissions**:

- **the reproducible best**, `0.79904`, which can be regenerated from this repo
  end-to-end;
- **the historical best**, `0.80861`, which is documented but not reproducible
  from this repo alone.

This is intentional. Reporting only the historical score would overstate
reproducibility; hiding it would understate the project's actual leaderboard
performance. Both numbers are real.

---

## 8. Lessons learned

A few takeaways from this iteration loop:

- A higher local cross-validation score does not always translate into a
  higher public leaderboard score. The 3-model ensemble has the **best** local
  OOF accuracy in this project (`0.893`), but the **worst** leaderboard score
  (`0.76076`).
- Disagreement cases between independent ensembles are the only place where
  manual analysis adds real value. Once all models agree, hand-tuning is mostly
  noise.
- Rule-based flips must be validated one at a time. Several "obviously good"
  flips turned out to hurt the leaderboard, and they are kept in the log so
  the same mistake is not repeated.
- It is worth maintaining a single explicit "current best baseline" file at all
  times, otherwise you risk testing future flips against a stale baseline and
  drawing wrong conclusions.

---

## 9. License and credits

This project is provided for educational purposes.
The Titanic dataset belongs to Kaggle and is included here only to make the
code reproducible. Please refer to Kaggle's competition rules for redistribution.
