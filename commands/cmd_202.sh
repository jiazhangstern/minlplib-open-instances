# recorded: kall_circlespolygons_c1p5a
cd . && sed -i '' 's/Hl=2.0;/Hl=2*max(circ);/' polypack.py && cat > polyrun.py <<'EOF'
import sys,os,json,time,heapq; from multiprocessing import Pool; from polypack import model; from ledger import rec; from show import *
nm='kall_circlespolygons_c1p5a'; V=[(-5/6,-.75),(1/6,-.75),(2/3,-.25),(2/3,.25),(1/6,.75),(-5/6,.75)]; P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); off=P.cl[106]; UB=objective(P,X); AT=UB-off-2.5e-4*1.0
def job(a):
    lo,hi,TL=a; t=time.time(); m,v=model(V,2,[1.2],lo,hi,min(hi,4,AT/lo),AT,TL); m.optimize(); st=m.getStatus(); pt=None
    if m.getNSols(): pt=[m.getObjVal()]+[m.getVal(v[k]) for k in('W','H')]+[[m.getVal(q) for q in v[k]] for k in('cx','cy','c','s')]+[[m.getVal(q) for q in v['C'][0][:2]]]
    return lo,hi,TL,st,m.getDualbound(),m.getNTotalNodes(),time.time()-t,pt
if __name__=='__main__':
    n=int(sys.argv[1]); TT=float(sys.argv[2]); S='runs/polyrun_state.json'; t0=time.time(); ar=-off; r2=2.4; A0,B0=(ar)**.5,AT/r2
    st=json.load(open(S)) if os.path.exists(S) else dict(open=[[A0+(B0-A0)*i/16,A0+(B0-A0)*(i+1)/16,300.] for i in range(16)],done=[]); st['open'][-1][1]=max(st['open'][-1][1],B0) if not st['done'] else st['open'][-1][1]
    print('UB',UB,'area offset',off,'target area',AT,'W range',A0,B0,flush=True); pend=[]; found=False
    with Pool(n) as p:
        q=list(st['open']); run=[]
        while (q or run) and time.time()-t0<TT and not found:
            while q and len(run)<n: a=q.pop(0); run.append((a,p.apply_async(job,(a,))))
            time.sleep(1)
            for it in list(run):
                if it[1].ready():
                    run.remove(it); lo,hi,TL,s_,d,nn,tt,pt=it[1].get()
                    if s_=='infeasible': st['done'].append([lo,hi])
                    elif pt and pt[0]<AT-1e-6: print('BETTER POINT',pt,flush=True); found=True
                    else: md=.5*(lo+hi); q+=[[lo,md,TL*1.4],[md,hi,TL*1.4]]
                    st['open']=q+[r[0] for r in run]; json.dump(st,open(S,'w')); print('[%.4f,%.4f] %s nodes %d %.0fs open %d'%(lo,hi,s_,nn,tt,len(st['open'])),flush=True)
        p.terminate()
    if not st['open'] and not found:
        d=sorted(st['done']); assert d[0][0]<=A0+1e-12 and d[-1][1]>=B0-1e-12 and all(abs(a[1]-b[0])<1e-12 for a,b in zip(d,d[1:]))
        r=rec(nm,AT+off,'solver','compact disjunctive model (hexagon edge/vertex separation in the rotating frame), box width swept in %d slabs, each proved infeasible by SCIP below the target area'%len(d),x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
(nohup nice -n 3 .venv/bin/python -u polyrun.py 3 15000 > runs/polyrun.log 2>&1 &); sleep 100; cat runs/polyrun.log | cut -c1-250; tail -2 runs/pack_c6c.log | cut -c1-150
