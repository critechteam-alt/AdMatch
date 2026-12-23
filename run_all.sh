#!/usr/bin/env bash
# Runs the whole pipeline on the real data in data/raw/.
#   ./run_all.sh            real data
#   ./run_all.sh --sample   small fake data (only to test that the code runs)
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
RAW=data/raw
if [ "$1" == "--sample" ]; then
  $PY tests/make_sample_data.py
  RAW=tests/sample_raw
fi
for f in raw_sample.csv ad_feature.csv user_profile.csv; do
  [ -f "$RAW/$f" ] || { echo "Missing $RAW/$f (see README: Getting the data)"; exit 1; }
done
$PY tests/test_gradients.py
$PY src/data_prep.py --raw "$RAW"
$PY src/eda.py
$PY src/train.py --tune
$PY src/evaluate.py
echo "Done. Start the interface with:  .venv/bin/streamlit run app.py"
