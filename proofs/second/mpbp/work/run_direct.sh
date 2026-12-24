#!/bin/sh
# the six instances solved in one piece, with full solver logs.  usage: sh work/run_direct.sh PYTHON NN...
PY=$1; shift
for n in "$@"; do { echo "COMMAND python work/mps.py mpbp_$n 14400 101 v"; $PY -u work/mps.py mpbp_$n 14400 101 v; } > runs/direct/mpbp_$n.log 2>&1; done
