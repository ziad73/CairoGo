# CairoGo — Team Project (Fall 2026)

Private team repository: https://github.com/your-org/cairogo-team

> Keep this repository **private** and add only the five team members.
> Individual Parts 0 and 4 are **not** stored here.

## Team

| # | Student ID | Role | Primary tasks |
|---|---|---|---|
| 1 | `<leader ID>` | Leader | Task 1 audit, `results.json` integration, coordination |
| 2 | `<ID>` | Modeling | Task 2 missingness, Task 3/3b models, Task 6 recent period |
| 3 | `<ID>` | Unsupervised | Task 4 segments, Task 5 Local-k, dashboard |
| 4 | `<ID>` | Production | Task 8 `predict.py`, Part 2 analysis, dashboard data |
| 5 | `<ID>` | Decisions & API | Task 7 reviews, Part 2 `policy.py`, FastAPI + Docker |

Put the leader first and keep `team.csv` identical to this roster.

## Data setup (local only, never committed)

Unpack the **leader's** CairoGo pack into `data/CairoGo_pack_vXX/`:

```text
data/CairoGo_pack_vXX/
├── trips.csv
├── recent_labelled.csv
├── holdout_inputs.csv
├── customers.csv
├── drivers.csv
├── zones.csv
├── data_dictionary.md
├── policy_notes.md
└── PACK_VERSION.json
```

The pack version is the leader's `last4 % 25`. `data/` is gitignored and must
never appear in the submission ZIP.

## Layout

```text
.
├── README.md
├── team.csv
├── team_analysis.ipynb        required evidence notebook
├── results.json               machine-graded answers
├── predict.py                 request scorer
├── policy.py                  decision policy (starter TODOs)
├── DECISION_RULES.json        unchanged copy
├── holdout_predictions.csv    trip_id,p_fail
├── segments.csv               customer_id,cluster
├── decisions.csv              Part 2 output
├── customer_history.csv       built with the supplied build_history.py
├── models/                    saved model artifacts
├── data/                      local pack (gitignored)
├── service/                   FastAPI + Docker (Part 3)
└── dashboard/                 Streamlit/Gradio/HTML + summary.json
```

The repository root mirrors the final `T_<leaderID>.zip` root.

## Environment

The grader pins these versions; use them for training too:

```text
numpy==2.3.5  pandas==2.2.3  scipy==1.17.0  scikit-learn==1.8.0  joblib==1.5.3
```

They are listed in `service/requirements.txt`. Python 3.13 is recommended.

## Commands

```bash
# Customer history (script is in CairoGo_common/decision_starter/)
python build_history.py --help

# Score requests
python predict.py --input data/CairoGo_pack_vXX/holdout_inputs.csv --output /tmp/pred.csv

# Decisions
python policy.py --input data/CairoGo_pack_vXX/holdout_inputs.csv \
                 --predictions /tmp/pred.csv --output decisions.csv \
                 --summary dashboard/summary.json
```

## Packaging

Build the ZIP from the repository root and exclude local data:

```bash
zip -r "T_<leaderID>.zip" \
  README.md team.csv team_analysis.ipynb results.json predict.py policy.py \
  DECISION_RULES.json holdout_predictions.csv segments.csv decisions.csv \
  customer_history.csv models service dashboard
```

Then format-check with the supplied tool:

```bash
python CairoGo_common/check_submission.py team "T_<leaderID>.zip" data/CairoGo_pack_vXX
```

## Workflow

- One branch per task, PR into `main`, one reviewer who is not the author.
- Commit messages start with the task number, e.g. `task1: fix legacy zone names`.
- Tag checkpoints: `checkpoint-audit`, `model-freeze`, `submission-v1`.

## Integrity

- Team code and results stay inside this repository.
- Never commit raw trips, holdout data, labelled review text, secrets, or credentials.
- Never copy individual Part 0 notebooks or memos between members.
- A public repository counts as sharing and is penalised.
