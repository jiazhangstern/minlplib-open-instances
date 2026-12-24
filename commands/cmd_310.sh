# recorded: autocorr_bern55-55, powerflow2736spp
cd .; .venv/bin/python -W ignore - <<'E' 2>&1 | tail -3
import re; from ledger import rec
r=rec('autocorr_bern55-55',-242144.0,'numeric-cert','complete search over all spin vectors up to the three symmetries (sign, alternating sign, mirror), pruned by level certificates: sum-of-squares lower bounds with prefix-dependent offset, residuals charged; final vectors evaluated in integers; lowest value = listed optimum (acgen.py, acsearch2.c, acfin.py); method reproduces 40-40 and 45-45',optimal=True); print(r['name'],r['new_dual'],r['best_primal'],r['relgap'],r.get('closed'))
v=float(re.search(r'CHECKED (\S+)',open('runs/sdpt_2736spp_40b.log').read().strip().split('\n')[-1])[1])
r=rec('powerflow2736spp',v-1e-2,'numeric','complete semidefinite relaxation over maximal cliques, multipliers repaired by weighted least squares, bound recomputed independently (sdptrunc.py, repair.py)'); print(r['name'],r['new_dual'],r['best_primal'],'%.3e'%r['relgap'])
E
for f in runs/sdpt_2736spp_40b.log runs/sdpt_2736spr_40.log; do grep -n -E "^ *[0-9]+ +[+-]" $f | tail -3 | cut -c1-120; grep -i -E "scale|OSC|before" $f | tail -3 | cut -c1-200; tail -14 $f | cut -c1-140; done; sed -n 1,60p sdptrunc.py | cut -c1-260
