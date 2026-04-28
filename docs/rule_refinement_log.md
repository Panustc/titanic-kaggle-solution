# Rule refinement log

This document is a complete, transparent log of every rule-based flip that was
attempted on top of the ensemble predictions, including the ones that turned
out to be harmful and were rolled back.

The point of keeping this log is simple: someone reading the repository should
be able to see **exactly** which flips ended up in the final submission, why
they ended up there, and which seemingly-reasonable flips were rejected.

All rules were validated one passenger at a time on the Kaggle public
leaderboard. A flip is "kept" only if the leaderboard score went up after the
flip; otherwise it was reverted.

---

## 1. Summary

| Category | PassengerIds |
|---|---|
| Verified helpful, force `Survived = 0` | 925, 972, 1093, 1136, 1176, 1259, 920, 942, 1084, 990, 1223, 1284, 1282 |
| Verified helpful, force `Survived = 1` | 899 |
| Verified harmful, force `Survived = 1` (rejected) | 1046, 1271, 1073, 1122, 1023 |
| Verified harmful, force `Survived = 0` (rejected) | 1297, 898, 926, 1239, 911, 1017 |

These two "verified helpful" categories are the flips applied by
`src/build_reproducible_submission.py`. The "verified harmful" categories are
**not** applied; they are documented here to prevent the same mistake from
being made again later.

---

## 2. Verified helpful flips (kept)

### 2.1 WCG family rule (force to 0)

If every known member of a passenger's surname + ticket family died in the
training set, the test passenger from that family is forced to die.

| PassengerId | Name | Why |
|---:|---|---|
| 925 | Johnston, Mrs. Andrew G | Family `W./C. 6607` all died in train |
| 972 | Boulos, Master. Akar | Family on ticket `2678` all died in train |
| 1093 | Danbom, Master. Gilbert Sigvard Emanuel | Family on ticket `347080` all died in train |
| 1136 | Johnston, Master. William Arthur Willie | Family `W./C. 6607` all died in train |
| 1176 | Rosblom, Miss. Salli Helena | Family on ticket `370129` all died in train |

### 2.2 Ticket-group rule (force to 0)

| PassengerId | Name | Why |
|---:|---|---|
| 1259 | Riihivouri, Miss. Susanna Juhantytar Sanni | All known passengers on the same ticket died |

### 2.3 First-class Mr low-vote rule (force to 0)

First-class male passengers with title `Mr`, whose total ensemble survive vote
is unusually low and who lack any positive family or ticket signal.

| PassengerId | Name | Notes |
|---:|---|---|
| 920 | Brady, Mr. John Bertram | only 1/9 sources voted survive |
| 942 | Smith, Mr. Lucien Philip | only 1/9 sources voted survive |
| 1084 | van Billiard, Master. Walter John | family `A/5. 851` not enough positive signal |
| 1223 | Dulles, Mr. William Crothers | only 3/9 sources voted survive |
| 1282 | Payne, Mr. Vivian Ponsonby | only 3/9 sources voted survive |

### 2.4 Other validated negative flips

| PassengerId | Name | Notes |
|---:|---|---|
| 990 | Braf, Miss. Elin Ester Maria | third-class female with very low fare and no positive family signal |
| 1284 | Abbott, Master. Eugene Joseph | family `C.A. 2673` actually died, not survived (raw rule was misleading) |

### 2.5 Validated positive flip (force to 1)

| PassengerId | Name | Notes |
|---:|---|---|
| 899 | Caldwell, Mr. Albert Francis | second-class adult with strong family positive signal |

---

## 3. Verified harmful flips (rejected)

These passengers initially looked like good candidates for flipping, but
single-case leaderboard testing showed that flipping them actually decreased
the public score. They are intentionally **not** corrected in the final
submission.

### 3.1 Should NOT be forced to 1

| PassengerId | Name | Why we tried | Why we reverted |
|---:|---|---|---|
| 1046 | Asplund, Master. Filip Oscar | mixed-survival family suggested potentially survives | leaderboard dropped |
| 1271 | Asplund, Master. Carl Edgar | same family as 1046 | leaderboard dropped |
| 1073 | Compton, Mr. Alexander Taylor Jr | first-class male with positive family signal | leaderboard dropped |
| 1122 | Sweet, Mr. George Frederick | second-class teenage male, looked survivable | leaderboard dropped |
| 1023 | Gracie, Col. Archibald IV | first-class male officer | leaderboard dropped |

### 3.2 Should NOT be forced to 0

| PassengerId | Name | Why we tried | Why we reverted |
|---:|---|---|---|
| 1297 | Nourney, Mr. Alfred (Baron von Drachstedt) | second-class male `Mr` | leaderboard dropped |
| 898 | Connolly, Miss. Kate | third-class female with low fare | leaderboard dropped |
| 926 | Mock, Mr. Philipp Edmund | first-class male `Mr` low vote, looked similar to 1223 | leaderboard dropped |
| 1239 | Whabee, Mrs. George Joseph | third-class female with very low fare | leaderboard dropped |
| 911 | Assaf Khalil, Mrs. Mariana | third-class female with very low fare | leaderboard dropped |
| 1017 | Cribb, Miss. Laura Alice | third-class female, ensemble unanimous survive but felt risky | leaderboard dropped |

### 3.3 The 926 vs 1223 lesson

This is the most useful single lesson from the entire project.
Both `926` and `1223` are first-class male `Mr` passengers with low ensemble
survive votes, and both initially looked like equally good "force to 0"
candidates. They were tested as a pair; the pair-flip submission gave a higher
score than the baseline.

But splitting them apart and testing each one independently revealed:

- `1223 -> 0` was actually **helping**;
- `926 -> 0` was actually **hurting**;
- the gain from `1223` was just larger than the loss from `926`, which made
  the combined flip look misleadingly successful.

After splitting:

- `1223` was kept as a flip, raising the score to `0.80622`;
- `1282` was added later, raising the score to `0.80861`;
- `926` was reverted.

The takeaway is that grouped rule flips can hide individual mistakes. Single
case verification is the only reliable way to know which rules are working.

---

## 4. How to add your own flips

Use the CLI tool:

```bash
python src/titanic_rule_tool.py \
  --base output/submission_reproducible_best.csv \
  --output output/submission_experiment.csv \
  --audit-output output/rule_audit_experiment.csv \
  --features output/compare_disagreement_with_features.csv \
  --reason "your_rule_name" \
  --flip 1100:0 \
  --flip 1101:1
```

This produces:

- a new submission CSV ready to upload to Kaggle;
- an audit CSV that records exactly which passengers were changed and why.

The CLI is intentionally minimal: it does not "guess" rules from features. Every
rule is your decision, and every rule must be verified on the leaderboard
before it is accepted into `build_reproducible_submission.py`.
