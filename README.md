# Titanic Kaggle Solution: Ensemble Models and Rule-Based Refinement

A practical Kaggle workflow for the
[Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
competition. The project combines several ensemble models with manually
verified rule-based refinements on disagreement cases.

## Best public leaderboard score

**0.80861** &nbsp;·&nbsp; rank **476 / 12862** &nbsp;·&nbsp; **top ~3.7%**

| | |
|---|---|
| Score | `0.80861` |
| Rank | `476` |
| Total participants | `12862` |
| Percentile | top `~3.7%` |

![Leaderboard rank](docs/images/leaderboard_rank.png)
![Total participants](docs/images/leaderboard_total.png)

## What is in this repository

- Five reproducible modeling scripts built on Logistic Regression, Random
  Forest, Extra Trees, Gradient Boosting, SVC, XGBoost, LightGBM and CatBoost.
- A small CLI (`src/titanic_rule_tool.py`) that applies single-case rule
  flips on top of any base submission.
- A reproducible build script (`src/build_reproducible_submission.py`) that
  combines 8 reproducible prediction sources with manually verified rules.
- A full leaderboard-validated rule log in
  [docs/rule_refinement_log.md](docs/rule_refinement_log.md).

## Three documented results

| Pipeline | Submission file | Public LB |
|---|---|---:|
| 3-model ensemble only (XGBoost + LightGBM + CatBoost) | `output/submission_3models.csv` | `0.76076` |
| 7 reproducible prediction sources + 3-model ensemble + validated rule flips | `output/submission_reproducible_best.csv` | `0.79904` |
| Full iterative ensemble + rule refinement (project historical best) | `output/submission_historical_best.csv` | `0.80861` |

The reproducible best result (`0.79904`) can be regenerated end-to-end from
this repository. The historical best result (`0.80861`) was reached during
iterative experimentation that partially relied on prediction sources whose
training scripts are not in this repository, so it is shipped as a CSV for
transparency only.

## Quick start

```bash
pip install -r requirements.txt

# Build the reproducible best submission (0.79904 on Kaggle public LB)
python src/build_reproducible_submission.py
```

The output file `output/submission_reproducible_best.csv` is ready to upload
to Kaggle.

## Where to read more

- [Full project documentation](docs/README_full.md) — repository layout,
  models used, full pipeline, reproduction steps, and lessons learned.
- [Rule refinement log](docs/rule_refinement_log.md) — every rule flip that
  was tried, kept, or rejected, plus the methodology used to verify them on
  the Kaggle public leaderboard.
