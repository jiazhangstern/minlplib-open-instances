# one tree of the proof:  bash run_tree.sh T SEED TAG [FIRST_STATE]
#   T = number of transfers 41 to 52, or low (at most 40), or high (53 and more)
#   without FIRST_STATE: as in the first pass; with it: as in the second pass (questions and thresholds taken over, restarts of the solver allowed)
#   state runs/ct_30_TAG.jsonl (the same command continues it), log runs/ct_30_TAG.log, number of processes in runs/k_ct_30_TAG.txt (read every few seconds), TARGET=8230.7
cd "$(dirname "$0")"; mkdir -p runs; T=$1; . ./tree_env.sh
case $T in low) R="41 40"; export LOW=1 HIGH=0;; high) R="53 52"; export LOW=0 HIGH=1;; *) R="$T $T"; export LOW=0 HIGH=0;; esac
export HO="mip_pool_soft_limit:2000"; [ -n "$4" ] && export HINT=$4 HO="mip_pool_soft_limit:2000 mip_allow_restart:True"
[ -s runs/k_ct_30_$3.txt ] || echo 2 > runs/k_ct_30_$3.txt
SEED=$2 python -u work/ctree.py 30 $3 ${TARGET:-8230.7} $R 2>&1 | tee -a runs/ct_30_$3.log
