"""Certified branch and bound: no solution of the relaxation (identical pools of 186 units, all arcs) with at most N pools has loss<=EPS.
prove.py EPS SECONDS WORKERS OUTDIR [NCAND] [N]     every processed node is one line in OUTDIR/nodes.jsonl (append only); a restart continues from it.
A node is closed only by certify() in cert.py (weak duality plus guaranteed pricing bounds) or, for children, by the exact 2x2 argument (nofit).  Heuristic values only steer the search."""
import json,multiprocessing as mp
from cert3 import *; from tree import children,scores,hcap
G={}; PERT=(.05,.4)
def init(eps,N,seed): 
    G['p']=Prob(eps,N); p=G['p']; C=COV(p.g,p.R,eps,p.Tl); C.solve(tl=60); G['pool']=[(x,y) for w,x,y in C.act]; G['seed']=seed
def enc(nd): return ([[[int(i),int(t)] for i,t in sorted(A)] for A in nd.A],[[int(i),int(t)] for i,t in sorted(nd.split)])+(([list(f) for f in nd.fl],) if nd.fl else ())
def dec(r): return Node([{tuple(q) for q in A} for A in r[0]],[tuple(q) for q in r[1]],r[2] if len(r)>2 else ())
def job(id_,r,cols,nc,tls,hint=0.):
    p=G['p']; nd=dec(r); t0=time.time(); seed=G['seed']+id_; m=len(nd.A); out={'id':id_,'node':r}
    if m>p.N: return dict(out,status='closed',why='more than N designated pools',kids=[])
    rD=p.nM+1+len(p.need)+len(p.Tl); act=None; vb=0.; tried=[]; found=[]; pool_=G['pool']+cols
    L=[(.1,1.),(.05,.4),(.2,1.),(.02,.1)] if hint>18.3 else [(.05,.4),(.02,.1),(.1,1.)] if hint>17.3 else [(.05,.4),(.02,.1),(.01,.05)] if hint>17.17 else [(.02,.1),(.01,.05)]
    if hint<17.015: L=[]
    for k,pe in enumerate(L):          # several choices of multipliers: stronger perturbation gives simpler prices with a smaller value
        ok=False
        for z in range(16):          # columns found by the certificate go back into the master
            v,ac,inf=solve(p,nd,pool_,tl=40.,seed=seed+k*31+z,pert=pe); d=inf.get('dual')
            if d is None: break
            if act is None: act=ac
            pool_=G['pool']+cols+[(x,y) for w,c,x,y in ac]; nocol=not all(inf.get('have',[True])); d2,D0=safe(p,nd,d); tv=D0+d2[rD:rD+m].sum()+0.; out['nocol']=nocol
            if not nocol and tv<p.N+(.02 if pe[0]<.03 else .07): vb=max(vb,tv) if z==0 else vb; tried.append((pe,round(float(tv),3),None)); break
            ok,i_=certify(p,nd,d,tl=tls[0],tl2=tls[1] if vb<17.6 else 90.); new=i_.pop('newcol',None); tried.append((pe,round(float(tv),3),round(float(i_.get('lb',0)),2),round(i_.get('t',0),1))+((len(new),) if new else ())); out['cert']={k_:(float(x) if isinstance(x,(float,np.floating)) else x) for k_,x in i_.items() if k_!='top'}
            if new: pool_=pool_+new; found=found+new; continue
            vb=max(vb,tv); break
        out['tried']=tried; out['v']=float(max(vb,out.get('v',0.)))
        if d is None: continue
        if ok: return dict(out,status='closed',dual=[float(x) for x in d],kids=[],t=time.time()-t0)
    if act is None: v,act,inf=solve(p,nd,pool_,tl=60.,seed=seed+999); out['v']=float(v)
    cand=scores(p,nd,act)
    if not cand: return dict(out,status='stuck',kids=[],t=time.time()-t0)
    best=None; pool=G['pool']+cols+found+[(x,y) for w,c,x,y in act]; fine=m>=p.N-1 and out['v']<p.N+.02   # all pools named: the count cannot rise before the node is impossible, so children are compared with 60 % of the loss budget
    for q in cand[:nc if m>11 or out['v']>17 else 60]:          # near the root all pairs are tried: a good first choice saves whole subtrees
        R=[]
        for name,ch in children(p,nd,q):
            v1,a1,i1=solve(p,ch,pool[-500:],tl=15.,seed=seed,**({'pert':(0.,-.4)} if fine else {})); nc_=not all(i1.get('have',[True])); R.append((30. if nc_ else min(v1,30.),ch,[(x,y) for w,c,x,y in a1]))
        key=sum((4. if not fine else 3000.)**(p.N-r_[0]) for r_ in R)
        if best is None or key<best[0]: best=(key,q,R)
    if best is None: return dict(out,status='tested',kids=[])
    if fine:
        R=[]
        for name,ch in children(p,nd,best[1]):
            v1,a1,i1=solve(p,ch,(pool+[u for r_ in best[2] for u in r_[2]])[-700:],tl=15.,seed=seed); R.append((30. if not all(i1.get('have',[True])) else min(v1,30.),ch,[(x,y) for w,c,x,y in a1]))
        best=(best[0],best[1],R)
    key,q,R=best; no=[]          # merges excluded by the 2x2 argument
    for j in range(m):
        B=list(nd.A); B[j]=B[j]|{q}
        if not any(frozenset(B[j]) in ch.A for _,ch,_ in R): no.append(j)
    return dict(out,status='branched',pair=[int(q[0]),int(q[1])],nofit=no,t=time.time()-t0,kids=[(v1,enc(ch),c) for v1,ch,c in sorted(R,key=lambda r_:r_[0])])
if __name__=='__main__':
    eps,TL,nw,out=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; nc=int(sys.argv[5]) if len(sys.argv)>5 else 3; N=int(sys.argv[6]) if len(sys.argv)>6 else 17; seed=int(os.environ.get('SEED','0'))*100000; os.makedirs(out,exist_ok=True); f=out+'/nodes.jsonl'; t0=time.time(); tls=(15.,240.); todo={0:(0.,json.loads(os.environ.get('ROOT','[[],[]]')),[])}; nxt=1; cnt={}
    if os.path.exists(f):          # columns are not stored: they are found again
        for L in open(f):
            try: r=json.loads(L)
            except Exception: continue
            todo.pop(r['id'],None); cnt[r['status']]=cnt.get(r['status'],0)+1
            for k,(v1,e) in zip(r['kid_ids'],r['kids']): todo[k]=(v1,e,[]); nxt=max(nxt,k+1)
        print('continues with',len(todo),'open nodes',cnt,flush=True)
    with mp.Pool(nw,initializer=init,initargs=(eps,N,seed)) as po, open(f,'a') as F:
        run={}
        while (todo or run) and time.time()-t0<TL:
            while todo and len(run)<nw:
                k=max(todo,key=lambda k:(len(todo[k][1][0])+len(todo[k][1][1]),todo[k][0])); v1,e,c=todo.pop(k); run[k]=(po.apply_async(job,(k,e,c,nc,tls,v1)),v1,e)
            time.sleep(.2)
            for k in [k for k in run if run[k][0].ready()]:
                a,v1,e=run.pop(k)
                try: r=a.get()
                except Exception as ex: print('node',k,'failed',repr(ex),flush=True); todo[k]=(v1,e,[]); time.sleep(1); continue
                kids=r.pop('kids'); r['kid_ids']=list(range(nxt,nxt+len(kids))); r['kids']=[(v2,e2) for v2,e2,_ in kids]; F.write(json.dumps(r)+'\n'); F.flush(); cnt[r['status']]=cnt.get(r['status'],0)+1
                for i_,(v2,e2,c2) in zip(r['kid_ids'],kids): todo[i_]=(v2,e2,c2)
                nxt+=len(kids); c_=r.get('cert',{}); print('%d'%k,'m%d s%d'%(len(r['node'][0]),len(r['node'][1])),'v %.3f'%r.get('v',0),r['status'],('s%d>t%d'%tuple(r['pair'])+' kids '+' '.join('%.2f'%x[0] for x in kids)+' nofit %d'%len(r['nofit'])) if 'pair' in r else '',('lb %.3f'%c_['lb'] if 'lb' in c_ else c_.get('why','')) if c_ else '','try %d'%len(r.get('tried',[])),'%.0fs'%r.get('t',0),'| open',len(todo)+len(run),cnt,'%.0fs'%(time.time()-t0),flush=True)
        print('END open',len(todo)+len(run),cnt,'%.0fs'%(time.time()-t0),flush=True)
        if not todo and not run and not cnt.get('stuck'): print('ALL NODES CLOSED: no solution with at most',N,'pools and loss <=',eps,flush=True)
