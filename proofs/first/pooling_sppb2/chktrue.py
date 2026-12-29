"""True solutions against the tree: every stored solution (mixes q, best deliveries by LP on the original network) is followed down the tree; in its end node it must satisfy every row, and the proved value of the node must not exceed its value.
chktrue.py OUTDIR STAGE SECONDS MIXFILES...      also random mixes near them (feasible, worse solutions)
ALLROWS=1: with all rows of the network, as in the second pass of vtree.py
NOLIM=1: all rows, but without the certified delivery limits, which hold only for points better than the cutoff (file CUT or env CUT): then every true solution has to fit its end node.
With the limits, a solution that breaks one of them is only counted (its end node need not hold it)."""
import sys,json,time,glob; out,stage,TL,files=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4:]; import vtree; from vtree import *
for k,x in enumerate(json.load(open(out+'/targets.json'))): TARGET[k+1]=x
vtree.TARGET.update(TARGET); front,closed,cnt=read(out,stage); b=os.environ.get('INST','a5'); sys.argv=['x',b]; M_=model(b); vr=None if os.environ.get('ALLROWS') or os.environ.get('NOLIM') else np.load(HERE+'vrows_%s.npy'%b); F=Leaf(M_,vr); NR=M_['A'].shape[0]; isl=(np.arange(NR) if vr is None else np.arange(NR)[vr])>=NR-M_['nlim']; CUT=float(os.environ.get('CUT') or open(HERE+'CUT').read()); inside=0; from gs import *; a=G(b); N=a.N; key=[(int(i),int(l),int(t)) for i,l,t in zip(F.I,F.L,F.T)]
# the end nodes in order: the way down is found by bisection, so no second copy of the tree is needed
import bisect; n_=len(closed); S=closed+front; o_=sorted(range(len(S)),key=lambda k:S[k]); S=[S[k] for k in o_]
rng=np.random.default_rng(5); t0=time.time(); seen={}; n=0; worst=9e9; viol=0.; mind=99
Q=[]; 
for f in files:
    try: Q.append(np.load(f)['q'])
    except Exception: pass
print('stored mixes',len(Q),'end nodes',len(closed)+len(front),flush=True); j=0
while time.time()-t0<TL:
    q=Q[j%len(Q)].copy(); j+=1
    if j>len(Q):          # a changed mix
        far=j%2; h=1. if far else .3          # every second one far from the stored mixes
        for l in rng.choice(a.nL,int(rng.integers(1,a.nL+1 if far else 4)),replace=False): e=np.where(a.aq[:,1]==l)[0]; g=rng.dirichlet(np.full(len(e),.2)); q[e]=(1-h*rng.random())*q[e]+h*rng.random()*g; q[e]/=q[e].sum()
    y,z,v=a.stepY(q); y=np.maximum(y,0); z=np.maximum(z,0); w=q[N.qi]*y[N.yi]; tot=np.bincount(F.L,w,F.nL); qq=np.zeros(F.nq)
    for (l,i),k in F.qi.items(): e=np.where((a.aq[:,0]==i)&(a.aq[:,1]==l))[0]; qq[k]=q[e[0]]
    x=np.r_[w,z,qq,np.zeros(2*F.nL)]; val=float(F.c@x); cuts=[]
    while True:
        k=bisect.bisect_left(S,cuts); assert S[k][:len(cuts)]==cuts
        if len(S[k])==len(cuts): break
        l,kd,e,al=S[k][len(cuts)][:4]; p=F.P[l]; sh=(qq[F.qi[l,e]] if kd==0 else (w[p][F.T[p]==e].sum()/tot[l] if tot[l]>1e-9 else 0.)); sd=1 if sh<=al else -1; cuts.append((l,kd,e,al,sd))
    lo,er=F.value(cuts,0.); brk=float(np.maximum(x-F.ub,0).max())          # delivery limits only hold for points better than the cutoff
    AA=F.A[:-F.nL]@x-F.rhs[:-F.nL]; own=float(AA[~isl].max()); rows=max([float(x[i]@vv-rh) for _,R,_ in F.stack for i,vv,rh in R]+[0.])
    best_=globals().get('best_',(9e9,0,0)); best_=min(best_,(val,lo,len(cuts))) if val<best_[0] else best_; n+=1; viol=max(viol,own,0.); seen[tuple(cuts)]=1; mind=min(mind,len(cuts))
    ymax=max(brk,max(w[(F.L==l)&(F.T==t)].sum()-F.UY[l,t] for l,t in F.UY)); assert ymax<1e-6 or val>CUT,'a limit is broken by a point better than the cutoff'; inside+=ymax<1e-6; worst=min(worst,val-lo) if ymax<1e-6 else worst; best_=(*best_[:3],ymax) if best_[0]==val and len(best_)==3 else best_          # limits may be broken by points above the cutoff; then the node need not hold the point
    if (lo>val+1e-6 or rows>1e-6) and ymax<1e-6: print('CONFLICT','closed' if o_[k]<n_ else 'open','value',val,'node',lo,'rows',rows,'own',own,flush=True)
print('solutions followed',n,'of these within the limits',inside,'different end nodes',len(seen),'best value',round(min(a.stepY(Q[0])[2],9e9),4),'smallest (value - proved value of its node) %.4f'%worst,'largest violation of the network rows %.1e'%viol,'%.0fs'%(time.time()-t0))
print('best solution followed %.6f'%best_[0],'proved value of its end node %.6f'%best_[1],'after',best_[2],'splits; largest violation of a limit %.4f'%best_[-1])
