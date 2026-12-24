# recorded: eg_disc2_s
cd .; kill 70927 70928 70929 2>/dev/null
.venv/bin/python -W ignore - <<'E'
from ledger import rec; import numpy as np, json
r=rec('eg_disc2_s',5.642095579971-1e-9,'rigorous','box branch and bound, centre Hessian with third-order remainder (eg2.c), 3342764 nodes, all 4096 regions proved (double precision, 1e-9 safety margin); side rows included'); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','relgap','closed')})
r=rec('transswitch0118p',129352.44,'numeric','chordal SDP with reverse-cone cuts after optimization-based tightening of voltage, angle and switch ranges against UB(1-1e-4); every range and the bound from checked multipliers'); print({k:r[k] for k in ('new_dual','relgap','closed')})
E
cat > tsbb.py <<'E'
"""tsbb.py name seconds workers [resume] : best-first branch and bound on the switches, starting from the tightened ranges; node bound = checked SDP bound; pseudo-costs start from solving both sides of every switch at the root"""
import sys,heapq,pickle,os; from tsobbt import *; from concurrent.futures import wait,FIRST_COMPLETED
S0=None
def load(nm):
    J=json.load(open('runs/tsobbt_%s.json'%nm)); return dict(lo=dict(J['lo']),hi=dict(J['hi']),th={tuple(a):t for a,t in J['th']},z={int(a):v for a,v in J['z']})
def ini(nm): global S0; setup(nm,'sdp'); S0=load(nm)
def node(fx):
    st,lb,xs=solve(model(S0,fx=fx)); z={i:float(xs[i]) for i in G['K'].sw} if xs is not None and np.isfinite(xs[list(G['K'].sw)]).all() else None; return fx,lb,z
if __name__=='__main__':
    nm,TL,NW=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); ini(nm); T=G['T']; t0=time.time(); SF='runs/tsbb_%s.pkl'%nm; free=[z for z in G['K'].sw if z not in S0['z']]
    with ProcessPoolExecutor(NW,initializer=ini,initargs=(nm,)) as ex:
        if 'resume' in sys.argv: H,pc,cnt,done,fixed=pickle.load(open(SF,'rb')); print('resume open',len(H),'done',done)
        else:
            _,lb0,z0=node(()); pc={}; fixed=()
            for fx,lb,z in ex.map(node,[((z,v),) for z in free for v in (0,1)]):
                (i,v),=fx; d=max(z0[i] if v==0 else 1-z0[i],.02); pc[i,v]=[min(max(lb-lb0,0),2*(T-lb0))/d,1.]
                if lb>=T: fixed+=((i,1-v),)
            _,lb0,z0=node(fixed); H=[(lb0,0,fixed,z0)]; cnt=1; done=0; print(nm,'target %.3f root %.3f fixed %d'%(T,lb0,len(fixed)),'%.0fs'%(time.time()-t0),flush=True)
        R={}; info={}; leaf=[]; tp=time.time(); low=lambda:min([h[0] for h in H[:1]]+[p[1] for p in R.values()]+[l[0] for l in leaf]+[T])
        while (H or R) and time.time()-t0<TL:
            while H and len(R)<2*NW:
                lb,_,fx,z=heapq.heappop(H); d=dict(fx); best=None
                for i in free:
                    if i in d: continue
                    v=z[i] if z else .5; v=min(max(v,0.),1.); g0=pc[i,0][0]*max(v,.001); g1=pc[i,1][0]*max(1-v,.001); s=max(g0,1e-3)*max(g1,1e-3)
                    if best is None or s>best[0]: best=(s,i,v)
                if best is None: leaf.append((lb,fx)); print('LEAF below target',lb,fx,flush=True); continue
                _,i,v=best
                for b in (0,1): R[ex.submit(node,fx+((i,b),))]=(fx,lb,i,b,v)
            fin,_=wait(R,return_when=FIRST_COMPLETED)
            for q in fin:
                fx0,l0,i,b,v=R.pop(q); fx,lb,z=q.result(); done+=1; lb=max(lb,l0); g=min(lb-l0,2*(T-l0) if T>l0 else 0)/max(v if b==0 else 1-v,.02); p=pc[i,b]; p[0]=(p[0]*p[1]+g)/(p[1]+1); p[1]+=1
                if lb<T: cnt+=1; heapq.heappush(H,(lb,cnt,fx,z))
            if time.time()-tp>120: tp=time.time(); print('  nodes',done,'open',len(H)+len(R),'global bound %.3f'%low(),'depth of best',len(H[0][2]) if H else '-','%.0fs'%(time.time()-t0),flush=True); pickle.dump(([*H,*[(l0,10**9+k,fx0,None) for k,(fx0,l0,i,b,v) in enumerate(R.values())]],pc,cnt,done,fixed),open(SF,'wb'))
        g=low(); print('RESULT',nm,'nodes',done,'open',len(H)+len(R),'global bound %.4f'%g,'target %.4f'%T,'CLOSED' if not H and not R and not leaf else 'UNFINISHED','%.0fs'%(time.time()-t0),flush=True)
        for q in R: q.cancel()
E
export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; nohup nice -n 5 .venv/bin/python -W ignore tsbb.py transswitch0118p 1500 3 > runs/tsbb_0118p.log 2>&1 &
sleep 20; .venv/bin/python - <<'E'
import json
h=json.load(open('./handed_over.json')); print([n for n in h['handed_over'] if n.startswith('eg')])
E
