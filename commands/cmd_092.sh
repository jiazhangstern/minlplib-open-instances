# recorded: faclay33
cd . && pkill -f "c16bb.py chimera_selby-c16-01"; .venv/bin/python - <<'EOF'
from ledger import rec
r=rec('faclay33',60704.,'exact','single-row layout: exact subset dynamic program over all 2^33 subsets (meet in the middle); objective reconstructed exactly from the model',optimal=True); print('faclay33',r['new_dual'],r['listed_primal'],r['closed'])
s=open('./lukvle.py').read()
s=s.replace("@nb.njit(cache=True)\ndef sweep","@nb.njit(cache=True,parallel=True)\ndef sweep").replace("""        for i in range(n):
            b=1e30
            for e""","""        for i in nb.prange(n):
            b=1e30
            for e""").replace("        for i in range(n): best[i]=min(","        for i in nb.prange(n): best[i]=min(").replace("    # soundness of","    nb.set_num_threads(3)\n    # soundness of")
open('./lukvle.py','w').write(s)
EOF
cat > c16warm.py <<'EOF'
"""continue a strip split with additional strips (warm start: old strips keep their parts, new ones start at zero)"""
from c16 import *
nm,Emin,D=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); st=eval(sys.argv[4]); tl=float(sys.argv[5]); thr=int(sys.argv[6]); lam=float(sys.argv[7]); d=np.load('runs/%s.th.npy'%nm,allow_pickle=True)[0]; w=d['w']; assert set(d['st'])<=set(st); a=load('runs/%s.chi'%nm,16)
th=[]; z=lambda:{k:np.zeros((16,w)+a[k].shape[2:]) for k in 'CVFH'}
for p in st: th.append({k:v.astype(float).copy() for k,v in d['th'][d['st'].index(p)].items()} if p in d['st'] else z())
S=Dec(a,w,st,1024,th,thr); lb,t,ub,s,it=optimise(S,Emin,tl,np.random.default_rng(0),None,lam0=lam); print(nm,st,'E>=%.3f its %d (was %.3f)'%(lb/1024,it,d['lb']/1024),flush=True)
if lb>d['lb']: np.save('runs/%s.th.npy'%nm,np.array([dict(w=w,st=st,lb=lb,th=t)],dtype=object),allow_pickle=True)
EOF
(nice -n 1 .venv/bin/python c16warm.py chimera_selby-c16-01 -14960 20 "[0,1,2,3,4,5,6,7,8,9,10,11]" 1500 4 0.3 > runs/selby01w.log 2>&1 & nice -n 1 .venv/bin/python lukvle.py 9e-5 1500 0.2 10 > runs/lukvle.log 2>&1; wait)
