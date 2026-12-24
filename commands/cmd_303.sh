# recorded: transswitch0118r
cd .; .venv/bin/python -W ignore - <<'E' 2>&1 | tail -3
from ledger import rec
r=rec('transswitch0118r',129435.5045-1e-3,'numeric','chordal SDP with reverse-cone cuts, voltage ranges and conditional angle ranges tightened under the target 129435.5045, then complete branch and bound on the switches (19988 nodes, none open); every range, bound and infeasibility certificate recomputed from multipliers; control with the target above the known cost keeps the known design inside every range (tsobbt2.py, tsbb2.py, relax3.py, ts118rctl.py)'); print({k:r[k] for k in ('new_dual','best_primal','relgap','closed')})
r=rec('powerflow2736spp',1315002.6415-1e-2,'numeric','chordal semidefinite relaxation, largest clique 39 (sdptrunc.py, default Clarabel settings); bound re-evaluated from multipliers, valid for any multipliers'); print({k:r[k] for k in ('new_dual','relgap','closed')})
E
.venv/bin/python - <<'E'
s=open('./sdptrunc.py').read()
s=s.replace("lb=check2(K,lo,hi,y,lam,Zs); r=json","lb0=check2(K,lo,hi,y,lam,Zs); import pickle; pickle.dump((y,lam,Zs,xs),open('runs/sdpt_%s_%d%s.pkl'%(nm,MB,os.environ.get('TAG','')),'wb')); from repair import repair; lb,y=repair(K,lo,hi,y,lam,Zs,xs,log=True); print('before repair',lb0); r=json"); open('./sdptrunc.py','w').write(s)
E
export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1; perl -e 'alarm 200; exec @ARGV' .venv/bin/python -W ignore sdptrunc.py powerflow2736spp 14 180 2>&1 | tail -4 | cut -c1-300
