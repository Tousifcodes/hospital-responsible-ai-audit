# Hospital Responsible AI Audit: 30-day readmission model

An independent responsible-AI audit of a 30-day readmission model for a **fictional** network of four community hospitals in Lucknow, India.
**All data are synthetic.** No real patient data are used anywhere in this repository.

## What the audit does
1. Generates a reproducible synthetic extract of about 500,000 rows with the data problems named in the brief: dates of birth typed into the age field, free-text diagnoses, GST counted twice, duplicates and impossible values. A bias is built into the data (rural readmissions are under-recorded) so the audit has something real to find.
2. Cleans the data and trains a baseline logistic-regression model on admissions.
3. Measures fairness by gender, age group, region and language (selection rate, equal opportunity, calibration).
4. Explains the model with SHAP (global and local) and tests for proxy variables.
5. Compares five mitigations at a fixed follow-up capacity and picks one with a pre-set rule.
6. Checks privacy (k-anonymity) and maps data handling to the DPDP Act 2023 and NABH information-management expectations.
7. Red-teams the model with 30 edge cases, fixes guardrail gaps, and retests.

## Main results (test set, simulated data)
| | Baseline | Recommended (M5: remove proxies + reweigh) |
|---|---|---|
| Accuracy | 79.4% | 79.4% |
| Recall | 54.2% | 53.8% |
| Largest equal-opportunity gap (gender, region, language) | 0.203 | 0.037 (82% lower) |
| Real readmissions caught, urban vs rural | 58% vs 38% | 54% vs 53% |
| Red-team cases passed (of 30) | 27 with guardrails | 30 after fixes (21 at first) |

Age shows a large detection gap (7% caught at ages 18-39) that is a base-rate effect; it is reported as a residual risk and not fixed. See the report for caveats.

## Repository layout
```
src/gen_data.py          synthetic data generator (seed 42)
src/audit_lib.py         cleaning, metrics, mitigation helpers
src/run_audit.py         the full audit as a script (percent-format cells)
src/build_notebook.py    turns run_audit.py into an executed notebook
src/make_risk_register.py  builds the risk register (xlsx/csv/json)
notebooks/responsible_ai_audit.ipynb   executed audit notebook with outputs
docs/model_card.md       model card
docs/risk_register.csv   risk register (16 risks, each with an owner)
outputs/tables/          fairness comparison and other result tables
outputs/figures/         charts used in the report
reports/                 Word report, two-page summary, model card, risk register
```

## How to reproduce
```bash
pip install -r requirements.txt
python src/gen_data.py data/synthetic_network_data.csv     # about 20 seconds
python src/run_audit.py                                    # runs the whole audit, writes outputs/
# or open notebooks/responsible_ai_audit.ipynb and run all cells
```
The raw CSV is not committed (it is about 70 MB); the generator recreates it exactly.
Tested with Python 3.13 on Windows (results reproduced), pandas 3.0, scikit-learn 1.9, shap 0.54.

## Limitations
Synthetic data with a designed-in bias; a logistic-regression baseline; fairness measured against recorded labels; no intersectional analysis; legal points are audit checks and not legal advice.
