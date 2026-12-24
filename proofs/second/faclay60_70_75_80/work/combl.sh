#!/bin/zsh
# repeat the combination until the bound reaches $2 : combl.sh N TARGET MAXROUNDS
cd .; export RAYON_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=1
for i in $(seq 1 $3); do
  b=$(.venv/bin/python work/comb.py $1 100 | tail -1); echo "$(date +%H:%M) $b"; v=$(echo $b | awk '{print int($2)}'); [ "$v" -ge "$2" ] && { echo REACHED; break; }; sleep 60
done
