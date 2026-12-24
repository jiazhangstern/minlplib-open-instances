# recorded: waterful2
cd .; cat > rec_wful.py <<'E'
"""records waterful2 as closed, only if the coverage, the independent reruns and the control run in the logs all passed"""
import pickle,re; from ledger import *
S=pickle.load(open('runs/w2/wfod_b.pkl','rb')); LIM=933.0404140997705; R=sorted(d[0] for d in S['done']); assert not S['T'] and min(d[2] for d in S['done'])>=LIM
e=0.
for a,b in R: assert a<=e+1e-15,(a,e); e=max(e,b)
assert e>=2.5
t1,t2,t3=[open('runs/w2/wfodchk_%s.log'%k).read() for k in ('rerun1','rerun2','control')]
n=[int(re.search(r'END rerun limit 933.040414 ranges (\d+) not infeasible 0 ',t)[1]) for t in (t1,t2)]; inf=set(re.findall(r'^(\d\.\d{5}\.\.\d\.\d{5}) Infeasible',t1+t2,re.M)); assert sum(n)==len(R)==len(inf)=={'%.5f..%.5f'%r for r in R}.__len__() and inf=={'%.5f..%.5f'%r for r in R}
assert re.search(r'END control limit \S+ ranges 1 not infeasible 1 ',t3),t3; m=re.search(r"\((\d+\.\d+), (\d+\.\d+), '(\S+)', (\d\.\d+)\)",t3); assert abs(float(m[2])-933.124395)<1e-3 and float(m[3])<1e-6,t3
how='One diameter per pipe as the library requires (56 SOS1 sets). The source flow s1 in [0,2.5] is covered by %d ranges; on each, a mixed-integer linear relaxation (HiGHS) with one binary per pipe and diameter, tangents and secants of the head loss on flow pieces, pump cost from the energy balance (sum of r q^3 plus demand times head) and product planes has no design at cost <= 933.0404140997705 (wfo.py, wfod.py, state runs/w2/wfod_b.pkl). Checked: ranges leave no gap; all ranges infeasible again with another random seed, no heuristics and tolerances 1e-8/1e-9; with the limit just above the listed value the same model finds the listed design; the six listed solutions and 966 random true designs satisfy the refined model (violation at most 5e-8); the pressure cap used is implied by the cost limit. Rests on HiGHS tolerances.'%len(R)
r=rec('waterful2',LIM,'solver',how); print({k:r[k] for k in r if k!='how'})
E
grep -v ^first runs/w2/wfodchk_rerun2.log | tail -n +3; grep -v ^first runs/w2/wfodchk_control.log | tail -n +3 | cut -c1-250; grep -v ^first runs/w2/pc28_e.log | tail -1
