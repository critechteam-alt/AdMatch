# AdMatch: personalised ad recommendation with a from-scratch Factorization Machine

**Live app:** https://admatch.streamlit.app

You choose six values about yourself (gender, age group, consumption level, shopping depth, student or not, city level). AdMatch then ranks a fixed catalog of 300 real Taobao ads by how likely you are to click each one, and shows your top 5 with a reason for each. When you change a value, it shows the list before and after.

The model is a Factorization Machine written in NumPy only. The forward pass, loss, hand-derived gradients, the optimisers and all metrics are our own code. Pandas is used only to read the CSV files, Matplotlib for graphs and Streamlit for the page.

## Getting the data

Download these three files from the Kaggle dataset **"Ad Display/Click Data on Taobao.com"**: `raw_sample.csv` (about 1 GB), `ad_feature.csv` and `user_profile.csv`. Put them in `data/raw/`. The fourth file, `behavior_log.csv`, is very large and is not needed.

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_all.sh                    # gradient check -> data prep -> analysis -> tuning + training -> evaluation
.venv/bin/streamlit run app.py  # the interface, at http://localhost:8501
```

`./run_all.sh --sample` runs everything on a small **fake** dataset in the same format. Use it only to check that the code works; its numbers mean nothing.

You can also run the steps one by one:

| Step | Command | Writes |
|---|---|---|
| Gradient check + metric tests | `.venv/bin/python tests/test_gradients.py` | prints the gradient errors |
| Data preparation | `.venv/bin/python src/data_prep.py` | `data/processed/` (clean subset, encoded arrays, catalog) |
| Data analysis | `.venv/bin/python src/eda.py` | `reports/eda.json`, `reports/figures/eda_*.png` |
| Training | `.venv/bin/python src/train.py --tune` | `models/fm.npz`, `models/lr.npz`, `reports/tuning.json`, loss graphs |
| Evaluation | `.venv/bin/python src/evaluate.py` | `reports/metrics.json`, `reports/examples.md`, ROC and other graphs |
| Recommendations in the terminal | `.venv/bin/python src/recommend.py --gender 2 --consumption 3` | prints the top 5 |

## Project layout

```
src/config.py      settings and the meaning of each value
src/data_prep.py   catalog selection, joining, missing values, price ranges, one-hot encoding
src/fm.py          the Factorization Machine, gradients, SGD and Adagrad
src/metrics.py     AUC, log loss, ROC, Precision@K
src/train.py       time split, settings search, final training, loss graphs
src/evaluate.py    test-day results, baselines, personalisation check, example recommendations
src/recommend.py   ranking, before/after comparison, reasons
src/predict.py     click chance of one person for one ad (or their top N), with the reason
src/eda.py         click rate by value, missing values
app.py             Streamlit interface
tests/             gradient check, metric tests, fake-data generator
docs/              01 proposal, 02 progress report, 03 final report, 04 simple explanation, 05 viva questions
                   (.md sources + .docx; rebuild Word files with .venv/bin/pip install python-docx && .venv/bin/python docs/build_docx.py)
```

## Results (test day 13 May 2017, never used for tuning)

| Model | AUC | Log loss | Precision@5 |
|---|---|---|---|
| Popularity (same list for everyone) | 0.5800 | 0.2335 | 0.185 |
| Logistic regression (FM, k=0) | 0.5805 | 0.2335 | 0.184 |
| **Factorization Machine (k=16)** | **0.5820** | **0.2335** | **0.186** |

A random order gives Precision@5 = 0.173. The full discussion is in `docs/03_Project_Report.docx`.
