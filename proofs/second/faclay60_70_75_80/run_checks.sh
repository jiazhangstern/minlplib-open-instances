#!/bin/sh
# all four certificate checks; run from this folder.  usage: sh run_checks.sh [python]
PY=${1:-python3}; mkdir -p checks
for n in 60 70 75 80; do
  { echo "command: python work/sdpver2.py $n certificates/faclay${n}_cert.npz"; $PY -c "import sys,numpy,scipy,platform;print('python',sys.version.split()[0],'numpy',numpy.__version__,'scipy',scipy.__version__,platform.system(),platform.machine())"; $PY work/sdpver2.py $n certificates/faclay${n}_cert.npz; echo "exit code $?"; } > checks/check_faclay$n.log 2>&1 &
done; wait
$PY work/check_point.py faclay60 faclay70 faclay75 faclay80 > checks/check_points.log 2>&1
