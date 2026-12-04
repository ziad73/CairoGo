# CairoGo — Team Project (Fall 2026)

Private team repository: https://github.com/ziad73/CairoGo

## Team

| # | Member | Role | Contributions |
|---|---|---|---|
| 1 | Ziad | M1 — Lead, audit & service | Task 1 audit, `results.json` integration, validation contract, FastAPI + Docker packaging |
| 2 | IsRaa | M2 — Modeling | Task 2 missingness, Task 3/3b models, Task 6 recent period |
| 3 | Salma | M3 — Unsupervised | Task 4 segments, Task 5 Local-k |
| 4 | Menna | M4 — Production & dashboard | Task 8 `predict.py`, Part 2 analysis, dashboard |
| 5 | Nourhan | M5 — Decisions | Task 7 reviews, Part 2 `policy.py`, `customer_history.csv` |

Student IDs are listed in [`team.csv`](team.csv), leader first.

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

## Validation contract (pack v02)

M1 fixes this so every model is comparable:

- Sort `trips.csv` by `request_ts`; train on the earliest **80%**, validate on the latest **20%**.
- For pack v02: train **21,570** rows; validation **5,393** rows; first validation request `2026-08-04 19:01:02`; validation failures **1,044**.
- Use `prep.add_zone_features()` and `prep.fix_distance_units()`.
- Use request-time columns only. Drop `actual_trip_time_min`, `cancel_reason`, `fare_final`, `support_ticket_flag`; the target is `request_failed`.
- Never tune on `holdout_inputs.csv`. Use `recent_labelled.csv` only for Task 6.
- Recall@15: sort by `p_fail` descending, break ties by `trip_id` ascending, take `floor(0.15 * N)`.
- Cost: `(4 * FN + FP) / n` at threshold `0.2`.
- Do not edit the audit blocks in `results.json`; coordinate with M1.

## Layout

```text
.
├── README.md
├── team.csv
├── team_analysis.ipynb        required evidence notebook
├── results.json               machine-graded answers
├── predict.py                 request scorer
├── features.py                request feature builder used by predict.py
├── prep.py                    shared Task 1 repairs (zones, units)
├── policy.py                  decision policy (proposed)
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
  README.md team.csv team_analysis.ipynb results.json \
  predict.py features.py prep.py policy.py \
  DECISION_RULES.json holdout_predictions.csv segments.csv decisions.csv \
  customer_history.csv models service dashboard .dockerignore \
  -x "*/__pycache__/*" "*.pyc" "*/.ipynb_checkpoints/*"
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
