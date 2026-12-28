#!/usr/bin/env bash
# Runs the tests and all experiments; install requirements.txt first.
cd "$(dirname "$0")" || exit 1
python -m pytest || exit 1
for experiment in exp1 exp2 exp3 exp4 exp5 sensitivity; do
    python -m "exp.${experiment}" || exit 1
done
