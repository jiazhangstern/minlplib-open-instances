# recorded: infeas1
cd . && .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *
r=rec('infeas1',13685.98288,'numeric','Retail pricing model reduced to its 40 independent prices; profit splits into two product categories (36 + 4 prices). Linear rules enter with their multipliers, the minimum-volume row as a cost shift. On each box a second-order bound with guaranteed enclosures of the Hessian (value, gradient, remainder) proves the profit stays below its tangent bound; 211 + about 1,900 boxes (infjet.py, infj4.py, infbb.py). Checked on 90 random boxes and 2,250 points (infchk.py). Double precision.',primal=13685.59646,optimal=True); print(r['relgap'],r['closed'])
EOF
grep "^category" runs/infbb.log; ps -axo pid,etime,time,command | grep "dose_bs16 0" | grep -v -E "grep|sh -c|xargs" | cut -c1-70; tail -2 runs/dose5.log | cut -c1-130; tail -1 runs/chp1b.log | cut -c1-220; tail -1 runs/mcbb_40.log; perl -e 'alarm 30; exec @ARGV' .venv/bin/python - <<'EOF'
import json,glob,os
lv=json.load(open('live_bounds.json')); L={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob('results/*.json')}
for l in open('runs/targets.txt'):
    p=l.split()
    if len(p)<4 or L.get(p[0],{}).get('closed') or int(p[1][1:])>6000 or p[3] not in ('MBNLP','MBQCP','BQP','MBQCQP','QCQP','NLP'): continue
    v=lv.get(p[0]); 
    if not v or not v['primals']: continue
    pr=float(v['primals'][0]); ds=[float(d['bound']) for d in v['duals']]+([float(L[p[0]]['new_dual'])] if L.get(p[0],{}).get('new_dual') is not None else []); g=min([abs(d-pr) for d in ds],default=9e9)/max(abs(pr),1e-9); print(p[0],p[1],p[3],'%.2g'%g,end=' | ')
EOF
