#!/bin/zsh
# Double-click this file to start the solver page.
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=4
python3 -m streamlit run app.py
