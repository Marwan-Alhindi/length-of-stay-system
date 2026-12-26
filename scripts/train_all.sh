#!/bin/sh
# Builds every model from an empty registry: first champions for the small families,
# the SPARCS replay (one retrain per year), then the two reference experiments.
# Usage: sh scripts/train_all.sh        (from the project root; takes roughly an hour)
set -u
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
LOS=.venv/bin/los
step() { echo; echo "===== $1 ($(date +%H:%M:%S))"; }
step "clinical";  $LOS retrain clinical --reason "first model"
step "diabetes";  $LOS retrain diabetes --reason "first model"
step "icu";       $LOS retrain icu --reason "first model"
step "nhds";      $LOS retrain nhds --reason "first model"
step "sparcs replay 2018 to 2024"; $LOS replay sparcs 2018
step "sparcs coded reference"; $PY scripts/coded_reference.py 2023
step "pooled experiment"; $PY scripts/pooled_experiment.py
step "status"; $LOS status; $LOS report
echo "===== done ($(date +%H:%M:%S))"
