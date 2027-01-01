# one tree of the proof:  bash run_tree.sh T SEED TAG [FIRST_STATE]
#   T = number of transfers 54 to 72, or low (at most 53), or high (73 and more)
#   without FIRST_STATE: as in the first pass; with it (.jsonl, unpacked): as in the second pass (questions and thresholds taken over, restarts of the solver allowed, no exclusions from the linear program with quality)
#   state runs/ct_21_TAG.jsonl (the same command continues it), log runs/ct_21_TAG.log, number of processes in runs/k_ct_21_TAG.txt (read every few seconds), TARGET=12524.17
cd "$(dirname "$0")"; mkdir -p runs; T=$1; . ./tree_env.sh
case $T in low) R="54 53"; export LOW=1 HIGH=0;; high) R="73 72"; export LOW=0 HIGH=1;; *) R="$T $T"; export LOW=0 HIGH=0;; esac
export LONG=1800 HO="mip_pool_soft_limit:2000"; [ -n "$4" ] && export HINT=$4 LONG=3400 NOQX=1 HO="mip_pool_soft_limit:2000 mip_allow_restart:True"
[ -s runs/k_ct_21_$3.txt ] || echo 2 > runs/k_ct_21_$3.txt
SEED=$2 python -u work/ctree.py 21 $3 ${TARGET:-12524.17} $R 2>&1 | tee -a runs/ct_21_$3.log
