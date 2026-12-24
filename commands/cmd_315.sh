# recorded: powerflow2736spr
cd .; pkill -f chp2.py; .venv/bin/python -W ignore - <<'E' 2>&1 | tail -1
import re,json; from ledger import rec
t=open('runs/sdpt_2736spr_40b.log').read().strip().split('\n')[-1]; v=float(re.search(r'CHECKED (\S+)',t)[1])
r=rec('powerflow2736spr',v-1e-2,'numeric','complete semidefinite relaxation over maximal cliques, multipliers repaired by weighted least squares, bound recomputed independently (sdptrunc.py, repair.py)'); print(r['name'],r['new_dual'],r['best_primal'],'%.3e'%r['relgap'])
E
.venv/bin/python - <<'E'
s=open('./chp2.py').read()
s=s.replace("h.setOptionValue('threads',th); inf=highspy","h.setOptionValue('threads',1); inf=highspy")
s=s.replace("    if TL>0:\n","    assert cnt>0 and len(cuts)>200,'no cuts generated'\n    if TL>0:\n        highspy.Highs.resetGlobalScheduler(True); h.setOptionValue('threads',th)\n")
s=s.replace("p.run(); y=","p.run(); y=").replace("h.passModel(lp); h.run(); y=","h.passModel(lp); h.run(); assert h.getModelStatus()==highspy.HighsModelStatus.kOptimal; y=")
open('./chp2.py','w').write(s)
E
nohup nice -n 3 .venv/bin/python chp2.py 5000 2 40 > runs/chp2_mip.log 2>&1 & sleep 240; cd .; grep -E "^round|cut check" runs/chp2_mip.log | tail -2 | cut -c1-160; tail -5 runs/chp2_mip.log | cut -c1-150; tail -3 runs/acs3_60-45.log
