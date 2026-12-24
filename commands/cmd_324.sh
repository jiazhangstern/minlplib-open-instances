# recorded: nuclear10b, nuclear14, nuclear25, nuclear49
cd .; .venv/bin/python -W ignore - <<'E' | grep -v ^first
import json; from ledger import rec
H='burn-up chain inequality with capped convex functions (12 caps) + cone program in the power vector (k falls every step); dual certificate re-checked in exact rational arithmetic with an allowance for data rounding (nucexact.py); relaxation tested on real reload patterns (nucsound.py); reload structure read from the model. Proof: NUCLEAR.md'
B={'14':-1.15382,'25':-1.1484,'49':-1.16404}
for f,b in B.items():
    for v in ('','a','b'): r=rec('nuclear'+f+v,b,'rigorous',H+'; point: best reload pattern found, verified in this version'); print('nuclear'+f+v,r['cls'],r['new_dual'],r['new_primal'],'%.3e'%r['relgap'])
r=rec('nuclear10b',-1.1828,'rigorous',H+'; point: own reload-pattern search (one bundle arrives with lowered K, which the linearised model allows), verified'); print('nuclear10b',r['cls'],r['new_dual'],r['new_primal'],'%.3e'%r['relgap'])
E
python3 - <<'E'
f='./results/NUCLEAR.md'; s=open(f).read(); a=s.index("Infeasibility is shown by"); b=s.index("## What limits the method")
s=s[:a]+'''Infeasibility is shown by a dual vector from Clarabel. `nucexact.py` checks it in exact rational arithmetic: cone membership is tested exactly, the remaining residual is charged against the variable limits, and every matrix and right-hand-side entry gets a relative error allowance of 1e-12 for rounding of the model data.

| | k_T is below | certified slack | residual share | data allowance |
|---|---:|---:|---:|---:|
| nuclear14, 14a, 14b | 1.15382 | -2.9e-4 | 9.9e-8 | 2.2e-9 |
| nuclear25, 25a, 25b | 1.1484 | -4.9e-3 | 2.2e-7 | 1.8e-9 |
| nuclear49, 49a, 49b | 1.16404 | -1.5e-4 | 1.4e-6 | 2.9e-9 |
| nuclear10b | 1.1828 | -2.1e-3 | 1.2e-5 | 6.1e-9 |

`nucsound.py` tests the program code from the other side: 63 real reload cycles (the best patterns and random ones) satisfy every row and cone with an error of at most 4e-14.

The second session found a similar burn-up argument independently, certified with a linear program in exact arithmetic: 1.1563, 1.1505, 1.1656 and 1.1834.

'''+s[b:]; open(f,'w').write(s)
E
date +%T; tail -c 30 runs/acs3_60-45.log; tail -2 runs/pm_b5_5.log | cut -c1-150; grep -h better runs/dv2_b5_1?.log; for f in runs/sb_10b_3*_1.log runs/sb_49a_30_0.log runs/sbf_49_2.log; do echo $f $(grep -E "BEST" $f | tail -1); done
