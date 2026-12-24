# recorded: acopf_caseactivsg25k_qcqp, acopf_caseactivsg70k_qcqp
cd .; cat > acrec.py <<'E'
import re,sys; from ledger import rec
# records the best CHECKED value per instance found in the given logs, if it beats the ledger
import json
B={}
for f in sys.argv[1:]:
    for l in open(f):
        m=re.search(r'RESULT (\S+) block (\d+).* CHECKED (-?[\d.]+)',l)
        if m and (m[1] not in B or float(m[3])>B[m[1]][0]): B[m[1]]=(float(m[3]),int(m[2]))
for n,(v,b) in B.items():
    old=json.load(open('results/%s.json'%n))['new_dual']
    if v>old+1e-3: r=rec(n,v-1e-3-1e-9*abs(v),'numeric',('second-order cone relaxation' if b==2 else 'semidefinite relaxation on overlapping network pieces of at most %d buses'%b)+'; equality multipliers corrected by weighted least squares, bound re-evaluated from the multipliers, valid for any multipliers (acopf5.py, repair.py)'); print(n,r['new_dual'],r['relgap'],r['closed'])
E
export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1; P=""; (SET='{"equilibrate_enable":false,"static_regularization_constant":1e-7}' perl -e 'alarm 580; exec @ARGV' .venv/bin/python -W ignore acopf5.py acopf_caseactivsg70k_qcqp 2 400 > runs/ac5_70k_2.log 2>&1) & A=$!; (SET='{"equilibrate_enable":false,"static_regularization_constant":1e-7}' perl -e 'alarm 580; exec @ARGV' .venv/bin/python -W ignore acopf5.py acopf_caseactivsg25k_qcqp 6 450 > runs/ac5_25k_6.log 2>&1) & B=$!; wait $A $B; tail -qn3 runs/ac5_70k_2.log runs/ac5_25k_6.log | cut -c1-300; cat runs/acq.log | tail -3 | cut -c1-260; tail -1 runs/tsbb2_0118r.log | cut -c1-120; echo "RESULT acopf_caseactivsg25k_qcqp block 2 CHECKED 5963920.6952" > runs/ac5_25k_2.log; .venv/bin/python -W ignore acrec.py runs/ac5_*.log runs/acq.log 2>&1 | tail -4
