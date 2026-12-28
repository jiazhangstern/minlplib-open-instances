#!/bin/bash
# run_classes.sh SEED TARGET SECONDS [CLASS...]: all classes (or the named ones), one after the other; finished ones are skipped.  Results: classes_s<SEED>.txt, logs: logs/
cd "$(dirname "$0")"; export PYTHONPATH=..:../deps OMP_NUM_THREADS=1 NM=gabriel10; mkdir -p logs; S=$1; T=$2; L=$3; shift 3; O=classes_s$S.txt; touch $O
for c in ${@:-$(python classes.py list)}; do
  grep -q "^CLASS $c seed $S .*\(Infeasible\|Optimal\)" $O && continue
  python -u classes.py run $c $S $L $T 2>&1 | grep "^CLASS\|^S\|^    T\|Error" >> $O; mv core_${c}_s$S.log logs/ 2>/dev/null
done
