"""assignment -> point of the original model.  python nucw.py TARGET SOURCE_BESTFILE   (TARGET any variant with the same core)"""
import sys,pickle,os; sys.path[:0]=['work','.']
from show import *; import numpy as np
def tochains(S,a):       # type-1 slots (one node per slot) -> pred
    n=S['n']; at={s:i for i,s in enumerate(a)}; return [-1 if S['pred'][a[i]]<0 else at[S['pred'][a[i]]] for i in range(n)]
def toslots(S,pred):     # chains of equal length -> slots
    n=S['n']; ch=[]; nx={p:i for i,p in enumerate(pred) if p>=0}
    for i in range(n):
        if pred[i]<0:
            c=[i]
            while c[-1] in nx: c.append(nx[c[-1]])
            ch.append(c)
    a=[None]*n; roots=[s for s,p in enumerate(S['pred']) if p<0]; nxt={p:s for s,p in enumerate(S['pred']) if p>=0}
    if len({len(c) for c in ch})!=1 or len(ch)!=len(roots): return None
    for r,c in zip(roots,ch):
        for i in c: a[i]=r; r=nxt.get(r)
    return a
def simulate(D,feed,tol=1e-16,cyc=20000):
    import mpmath
    n,T,G,w,al=D['n'],D['T'],D['G'],D['w'],D['alpha']; K1=np.full(n,D['Kf']); R=np.full((T,n),1./n); old=9
    for c in range(cyc):
        K=K1.copy(); Ks=[]; ks=[]
        for t in range(T):
            for z in range(6): p=K*R[t]; p/=w@p; q=G@p; k=w@(K*q); R[t]=q/k
            p=K*R[t]; Ks.append(K); ks.append(k); K=K-al*p
        N1=feed(Ks[-1]); d=abs(N1-K1).max(); K1=N1
        if d<=tol*2 and c>50 or (d<1e-14 and d>=old): break
        old=d
    return Ks,R,ks,c,d
def point(D,a):
    P=read(D['nm']); n,T=D['n'],D['T']; x=[None]*P.n; I=set(P.int); w=D['w']
    for j in I: x[j]=0.
    if D['type']==1:
        cont={}; [cont.setdefault(s,[]).append(i) for i,s in enumerate(a)]
        feed=lambda KE:np.array([D['Kf'] if D['pred'][a[i]]<0 else sum(w[j]*KE[j] for j in cont[D['pred'][a[i]]]) for i in range(n)])
        for i in range(n): x[D['xv'][i,a[i]]]=1.
    else:
        feed=lambda KE:np.array([D['Kf'] if a[i]<0 else KE[a[i]] for i in range(n)])
        for i in range(n): x[D['fr'][i] if a[i]<0 else D['X'][i,a[i]]]=1.
    Ks,R,ks,c,d=simulate(D,feed)
    for t in range(T):
        x[D['keff'][t]]=float(ks[t])
        for i in range(n): x[D['K'][t][i]]=float(Ks[t][i]); x[D['R'][t][i]]=float(R[t][i])
    # remaining variables from equality rows with one unknown; z<=c*x with x=0 gives z=0
    unk={j for j in range(P.n) if x[j] is None}
    for k in range(P.m):
        nz={j:c for j,c in P.J[k].items() if c}
        if P.con[k] in (None,('n','0')) and len(nz)==2 and P.cu[k]==0:
            z=[j for j in nz if j in unk]; b=[j for j in nz if j in I]
            if len(z)==1 and len(b)==1 and x[b[0]]==0 and P.lb[z[0]]>=0 and (nz[z[0]]>0>nz[b[0]] or P.cl[k]==0): x[z[0]]=0.; unk.discard(z[0])
    ch=True
    while unk and ch:
        ch=False
        for k in range(P.m):
            if P.cl[k]!=P.cu[k]: continue
            u=[j for j in P.J[k] if j in unk]
            if len(u)!=1: continue
            j=u[0]; x[j]=0.; a0=activity(P,k,[0. if v is None else v for v in x]); x[j]=1.; a1=activity(P,k,[0. if v is None else v for v in x]); 
            if a1!=a0: x[j]=(P.cu[k]-a0)/(a1-a0); unk.discard(j); ch=True
            else: x[j]=None
    assert not unk,(len(unk)); return P,x,(c,d,max((Ks[t]*R[t]).max() for t in range(T))/D['f']-1)
if __name__=='__main__':
    tgt,fn=sys.argv[1],sys.argv[2]; src=fn.split('/')[-1].split('_s')[0]; a=[int(v) for v in open(fn).read().split()]; D=pickle.load(open('work/nuc/%s.pkl'%tgt,'rb')); S=pickle.load(open('work/nuc/%s.pkl'%src,'rb'))
    assert D['n']==S['n'] and D['T']==S['T'] and abs(D['G']-S['G']).max()<1e-15 and D['alpha']==S['alpha'] and D['Kf']==S['Kf'] and D['f']==S['f'],'different data'
    if S['type']!=D['type']: a=tochains(S,a) if S['type']==1 else toslots(D,a)
    if a is None: print(tgt,'chains of unequal length: no slot form'); sys.exit()
    P,x,inf=point(D,a); o,v=objective(P,x),violation(P,x); print(tgt,'from',src,'objective',o,'violation %.2e'%v,'cycles',inf[0],'cap slack %.1e'%inf[2]); f='work/sol/%s.sol'%tgt; prev=float(open(f).readline().split()[1]) if os.path.exists(f) else 1e99
    if v<=1e-9 and o<prev-1e-12:
        with open(f,'w') as h: h.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],x[j]) for j in range(P.n) if x[j]))
