# recorded: arki0015
cd . && .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *
r=rec('arki0015',-272.325001,'numeric','Reduced to the yearly energy spending of the five leader regions: the second technology is dominated (same learning weights, lower start) and spending under 15% of income never helps. Concave envelopes of the learning curve, joint concavity of utility where it holds, range tightening by linear programs, then 805 branching nodes, none left (a15.py, a15bb.py, a15tree.py). Checked on 179 random boxes and against the original two-technology utility (a15chk.py). Linear programs by HiGHS; double precision.',primal=-272.2997782); print(r['relgap'],r['closed'])
EOF
pkill -CONT -f "wnolag.py waterno2_24"; pkill -CONT -x dp2; sleep 1; ps -axo pid,stat,etime,time,command | grep -E "dp2|dose_bs16 0|chp.py|cesam3|eg_bb|waterc|mcbb" | grep -v -E "grep|sh -c|xargs|sh q2" | cut -c1-110; tail -1 runs/dose5.log | cut -c1-60; tail -1 runs/cesam3.log | cut -c1-150; uptime | sed 's/.*load/load/'
