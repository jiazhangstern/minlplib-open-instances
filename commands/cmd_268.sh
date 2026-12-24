# recorded: transswitch0057p, transswitch0057r
cd . && export OMP_NUM_THREADS=1; .venv/bin/python - <<'EOF'
from show import *
for a,b,r in (('powerflow0300p','transswitch0300p','e5455 e5224 e5454 e5457 e5459 e5456'),('powerflow0300r','transswitch0300r','e3823 e3592 e3822 e3825 e3827 e3824')):
    A,B=read(a),read(b); ia={c:k for k,c in enumerate(A.cn)}; ib={c:k for k,c in enumerate(B.cn)}; print(b,[(q,A.cl[ia[q]],B.cl[ib[q]],len(A.J[ia[q]]),len(B.J[ib[q]])) for q in r.split()],len(set(B.int)))
EOF
ROOT=e5455,e5224,e5454,e5457,e5459,e5456 nohup .venv/bin/python swbb.py transswitch0300p soc 5000 4 > runs/swbb_300p_soc.log 2>&1 &
cd .; ROOT=e3823,e3592,e3822,e3825,e3827,e3824 OMP_NUM_THREADS=1 nohup .venv/bin/python swbb.py transswitch0300r soc 5000 4 > runs/swbb_300r_soc.log 2>&1 &
sleep 60; cd .; tail -n 3 runs/swbb_300p_soc.log runs/swbb_300r_soc.log | cut -c1-260; .venv/bin/python - <<'EOF'
from ledger import *
for n,o in (('transswitch0057p',427),('transswitch0057r',425)):
    r=rec(n,float('inf'),'numeric-cert','infeasible: branching on the switches near two load buses; %d nodes, each closed by a cone-relaxation infeasibility certificate re-evaluated from the raw rows; repeated with a semidefinite relaxation (swbb.py)'%o); r['infeasible']=True; r['closed']=True; json.dump(r,open(RES+n+'.json','w'),indent=1); print({k:r.get(k) for k in ('name','new_dual','cls','closed','infeasible')})
EOF
cat results/powerflow0057p.json | cut -c1-500
