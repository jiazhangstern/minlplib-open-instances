"""tree search with bbc.py: tree.py EPS SECONDS NCAND [N]   (depth first, best child last explored first; state saved every 5 minutes)"""
from bbc import *
MIN=[0]
def hcap(p,B,split):
    h=p.hi.copy()
    for A in B:
        for q in A: h[q]=p.hi[q]/2
    for q in split: h[q]=min(h[q],p.lo[q]/2)
    return h
def children(p,nd,q):
    out=[('split',Node(nd.A,nd.split|{q},nd.fl))]
    for j in range(len(nd.A)):
        B=list(nd.A); B[j]=B[j]|{q}
        if nofit(p,B[j],np.where(np.isin(np.arange(p.hi.size).reshape(p.hi.shape),[a_*p.hi.shape[1]+b_ for a_,b_ in B[j]]),p.hi,p.hi if 0 else hcap(p,B,nd.split))): MIN[0]+=1; continue
        out.append(('with '+show(min(nd.A[j])),Node(B,nd.split,nd.fl)))
    out.append(('new',Node(list(nd.A)+[{q}],nd.split,nd.fl))); return out
def scores(p,nd,act):
    des={q for A in nd.A for q in A}|nd.split; m=len(nd.A); out=[]
    for q in p.need:
        if q in des: continue
        tot=np.zeros(m+1); part=0.
        for w,c,x,y in act: f=x[q[0]]*y[q[1]]; tot[c]+=w*f/p.lo[q]; part+=w*(.02*p.lo[q]<f<.5*p.lo[q])
        s_=tot.sum(); spread=1-(tot[:m].max()/s_ if m else 0); mixed=1-abs(2*tot[m]/s_-1); out.append((spread+.5*mixed+.5*min(part,1.)+.4*min(p.lo[q]/20.,1.),q))
    out.sort(reverse=True); return [q for _,q in out]
if __name__=='__main__':
    eps,TL,nc=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); N=int(sys.argv[4]) if len(sys.argv)>4 else 17; p=Prob(eps,N); LIM=N+float(os.environ.get('MARGIN','.02')); t0=time.time(); C=COV(p.g,p.R,eps,p.Tl); C.solve(tl=60); pool0=[(x,y) for w,x,y in C.act]; A=[]; v,act,inf=solve(p,Node(A,[]),pool0); print('root %.4f'%v,flush=True)
    stack=[(v,Node(A,[]),pool0+[(x,y) for w,c,x,y in act],act,0,'')]; nn=0; nl=0; tsv=time.time(); leaves=[]; ns=0
    while stack and time.time()-t0<TL:
        v,nd,pool,act,dep,path=stack.pop(); nn+=1; cand=scores(p,nd,act)
        if not cand: print('!! nothing left to branch on',v,nd.A,flush=True); leaves.append((v,nd,'open')); continue
        best=None
        for q in cand[:nc]:
            R=[]
            for name,ch in children(p,nd,q):
                v1,a1,i1=solve(p,ch,pool,tl=30.,seed=nn); ns+=1; nocol=not all(i1.get('have',[True])); R.append((99. if nocol else v1,name,ch,a1,i1))
            op=[r for r in R if r[0]<=LIM]; key=(sum(4.**(min(N,20)-r[0]) for r in op),)      # estimated size of the subtrees
            if best is None or key<best[0]: best=(key,q,R,op)
            if not op: break
        key,q,R,op=best; nl+=len(R)-len(op); leaves+=[(r[0],r[2],'pruned') for r in R if r[0]>LIM]; op.sort(key=lambda r:r[0])
        print('%d d%d %.3f'%(nn,dep,v),show(q),' '.join('%s %.2f'%(r[1],r[0]) for r in sorted(R,key=lambda r:r[0])),'| open',len(stack)+len(op),'leaves',nl,'solves',ns,'minors',MIN[0],'%.0fs'%(time.time()-t0),'LP %.0fs %d stalled %d'%tuple(STAT),flush=True)
        for r in op: stack.append((r[0],r[2],pool[-600:]+[(x,y) for w,c,x,y in r[3]],r[3],dep+1,path+' '+r[1]))      # largest bound on top
        if time.time()-tsv>300: tsv=time.time(); pickle.dump(([(s_[0],s_[1]) for s_ in stack],leaves,nn),open('tree_%g_%d.pkl'%(eps,N),'wb'))
    pickle.dump(([(s_[0],s_[1]) for s_ in stack],leaves,nn),open('tree_%g_%d.pkl'%(eps,N),'wb')); print('END open',len(stack),'nodes',nn,'leaves',nl,'%.0fs'%(time.time()-t0),'LP %.0fs'%STAT[0],flush=True)
