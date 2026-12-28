"""gabriel*: component model (sources + distinct initial lots).  python gabm.py NAME SECONDS SEED [relax]"""
import sys,os,time; sys.path[:0]=['work','.']
from gab import *; from pyscipopt import Model,quicksum
def net(nm):
    P,B,nl,ln,oth=parse(nm); lk={k:(set(r),r,c) for k,r,c in ln}; cnt={}
    for k,bl,r,c in nl:
        S={b for a,b,s in bl}|{a for a,b,s in bl}|set(r); z=max(lk,key=lambda q:len(lk[q][0]&S)); Z=lk[z][0]; bl=[(a,b,s) if b in Z else (b,a,s) for a,b,s in bl]; assert set(r)<=Z and all(b in Z and a not in Z for a,b,s in bl); cnt.setdefault(z,[]).append((bl,r,c))
    nq={len(v) for v in cnt.values()}; assert len(nq)==1; nq=nq.pop(); N=[]
    for z,rows in cnt.items():
        _,L,c0=lk[z]; D=[{b:(a,s) for a,b,s in bl} for bl,r,c in rows]; assert all(len(d)==len(r[0]) for d,r in zip(D,rows))
        # current-inventory flow: + sign, its C differs from other + flows' C ; find f whose C var is used in no other flow of the row group and sign +
        pos=[f for f in L if L[f]>0]; from collections import Counter
        cc=Counter(d[f][0] for d in D[:1] for f in d); con=[f for f in pos if f not in D[0]]
        cand=[f for f in pos if f in D[0] and cc[D[0][f][0]]==1]; N.append([z,L,c0,D,rows,cand])
    return P,B,cnt,N,nq,oth,lk
def pos_(L): return [f for f in L if L[f]>0]
def states(N,nq):
    """order quality rows, find I_t, own previous state"""
    used={}      # C var -> rows in which it appears with + sign more than once (previous state)
    out=[]
    for z,L,c0,D,rows,cand in N:
        assert len(cand)>=1,(z,len(cand)); 
        if len(cand)>1:   # last period: single outflow sharing; the previous-state C also appears on a negative (I_{t-1}) flow
            neg={D[0][f][0] for f in L if L[f]<0 and f in D[0]}; cand=[f for f in cand if D[0][f][0] not in neg]
        assert len(cand)==1,(z,cand); It=cand[0]; rf=[f for f in pos_(L) if f!=It and f in D[0]]; rf=rf[0] if rf else It; o=sorted(range(nq),key=lambda q:D[q][rf][0]); D=[D[q] for q in o]; rows=[rows[q] for q in o]; out.append((z,L,c0,D,rows,It))
    return out
class G:
    def __init__(s,nm):
        s.P,s.B,cnt,N,nq,s.oth,lk=net(nm); S=states(N,nq); s.nq=nq; st={tuple(d[It][0] for d in D):z for z,L,c0,D,rows,It in S}; s.node={}; comp=[]; s.lin=[lk[k] for k in lk if k not in cnt]; s.linall=[lk[k] for k in lk]
        def key(q): return tuple(round(v,8)+0. for v in q)
        raw=[]
        for z,L,c0,D,rows,It in S:
            up={}; own=None
            for f,sg in L.items():
                if f==It: continue
                if f in D[0]: t=tuple(d[f][0] for d in D); up[f]=('node',st[t]); 
                else: up[f]=('const',key([r[1].get(f,0.)/sg for r in rows]))
            init=key([r[2]/c0 for r in rows]) if c0 else None; raw.append((z,L,c0,It,up,init,tuple(d[It][0] for d in D)))
        # components: every distinct constant appearing as inflow (sign -) plus initial lots
        cs=set()
        for z,L,c0,It,up,init,C in raw:
            if init: cs.add(init)
            for f,(k,v) in up.items():
                if k=='const' and L[f]<0: cs.add(v)
        s.comp=sorted(cs); s.ci={c:i for i,c in enumerate(s.comp)}; s.nodes=raw
        for z,L,c0,It,up,init,C in raw:
            for f,(k,v) in up.items():
                if k=='const': assert v in s.ci,(z,f,v,L[f])
            pr={v for f,(k,v) in up.items() if k=='node' and L[f]>0}; assert len(pr)<=1      # own previous state
        # conc-binary rows: C <= U + s*b
        Cset={c for r in raw for c in r[6]}; s.cb=[k for k in s.oth if any(j in Cset for j in s.P.J[k])]; s.rest=[k for k in s.oth if k not in set(s.cb)]
        s.cloc={c:(r[0],q) for r in raw for q,c in enumerate(r[6])}
def build(g,seed,relax=False):
    P=g.P; B=g.B; m=Model(); ns=len(g.comp); q=np.array(g.comp); Cs=set(g.cloc); V={}
    for j in range(P.n):
        if j not in Cs: V[j]=m.addVar(name='v%d'%j,lb=float(P.lb[j]),ub=float(P.ub[j]),vtype='B' if j in B else 'C')
    # quality order: node C tuples were ordered by the reference flow; check consistency through sources
    p={}; G_={}; nd={r[0]:r for r in g.nodes}
    for z,L,c0,It,up,init,C in g.nodes:
        p[z]=[m.addVar(lb=0,ub=1,name='p%d_%d'%(z,i)) for i in range(ns)]; m.addCons(quicksum(p[z])==1)
        for k,c in enumerate(C):
            lo,hi=P.lb[c],P.ub[c]; e=quicksum(q[i,k]*p[z][i] for i in range(ns))
            if lo>q[:,k].min()+1e-9 or hi<q[:,k].max()-1e-9: m.addCons(e<=float(hi)); m.addCons(e>=float(lo))
    A={}
    def gvar(f,z):      # component flow of f carrying state z
        if (f,z) not in G_:
            u=float(P.ub[f]); w=[m.addVar(lb=0,ub=u,name='g%d_%d_%d'%(f,z,i)) for i in range(ns)]; m.addCons(quicksum(w)==V[f]); G_[f,z]=w
            for i in range(ns):
                if not relax: m.addCons(w[i]==p[z][i]*V[f])
                else: m.addCons(w[i]<=u*p[z][i]); m.addCons(w[i]>=V[f]-u*(1-p[z][i]))
        return G_[f,z]
    for z,L,c0,It,up,init,C in g.nodes:
        for i in range(ns):
            e=gvar(It,z)[i]-(c0 if init and g.ci[init]==i else 0.)
            for f,(k,v) in up.items():
                if k=='const': e=e+(L[f]*V[f] if g.ci[v]==i else 0.)
                else: e=e+L[f]*gvar(f,v)[i]
            m.addCons(e==0)
    for S_,r,c in g.linall: m.addCons(quicksum(v*V[j] for j,v in r.items())==c)
    for k in g.rest:
        r={j:v for j,v in P.J[k].items() if v}; e=quicksum(v*V[j] for j,v in r.items())
        if P.cu[k]<1e19: m.addCons(e<=float(P.cu[k]))
        if P.cl[k]>-1e19: m.addCons(e>=float(P.cl[k]))
    # concentration - binary rows; plus arc-wise cuts when the binary switches a flow leaving that state
    f_of={}
    for k in g.rest:
        r={j:v for j,v in P.J[k].items() if v}
        if len(r)==2:
            b=[j for j in r if j in B and r[j]==-1]; f=[j for j in r if j not in B and r[j]==1]
            if b and f and P.cu[k]==0: f_of[b[0]]=f[0]
    nc=0
    for k in g.cb:
        r={j:v for j,v in P.J[k].items() if v}; c=[j for j in r if j in Cs][0]; b=[j for j in r if j!=c][0]; z,kq=g.cloc[c]; e=quicksum(r[c]*q[i,kq]*p[z][i] for i in range(ns))+r[b]*V[b]
        if P.cu[k]<1e19: m.addCons(e<=float(P.cu[k])); lim=[(r[c],P.cu[k]-r[b])]
        if P.cl[k]>-1e19: m.addCons(e>=float(P.cl[k])); lim=[(-r[c],-P.cl[k]+r[b])]
        f=f_of.get(b)
        if f is not None and (f,z) in G_:
            a,U=lim[0]; co=[a*q[i,kq]-U for i in range(ns)]
            if max(co)>1e-12: m.addCons(quicksum(co[i]*G_[f,z][i] for i in range(ns))<=0); nc+=1
    m.setObjective(quicksum(c*V[j] for j,c in P.g.items() if c),'maximize' if P.sense=='max' else 'minimize'); m.setParam('randomization/randomseedshift',seed); m.data=(V,p,G_,nc); return m
def warm(g,m,x):
    V,p,G_,nc=m.data; s=m.createSol(); q=np.array(g.comp); ns=len(g.comp); st={}; todo=list(g.nodes); 
    while todo:
        n0=len(todo)
        for r in list(todo):
            z,L,c0,It,up,init,C=r; need={v for f,(k,v) in up.items() if k=='node'}
            if not need<=set(st): continue
            A=np.zeros(ns); 
            if init: A[g.ci[init]]+=c0
            for f,(k,v) in up.items():
                if k=='const': A[g.ci[v]]-=L[f]*x[f]
                else: A-=L[f]*x[f]*st[v]
            t=A.sum(); st[z]=np.maximum(A,0)/np.maximum(A,0).sum() if t>1e-9 else np.eye(ns)[0]; todo.remove(r)
        assert len(todo)<n0
    for j in V: m.setSolVal(s,V[j],x[j])
    for z in p: [m.setSolVal(s,p[z][i],st[z][i]) for i in range(ns)]
    for (f,z),w in G_.items(): [m.setSolVal(s,w[i],st[z][i]*x[f]) for i in range(ns)]
    dev=max(abs(q[:,k]@st[r[0]]-x[c])*(x[r[3]]>1e-6) for r in g.nodes for k,c in enumerate(r[6])); return s,dev
if __name__=='__main__':
    nm,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); t0=time.time(); g=G(nm); print(nm,'nodes',len(g.nodes),'comps',len(g.comp),'cb rows',len(g.cb),'%.0fs'%(time.time()-t0),flush=True); m=build(g,seed,'relax' in sys.argv); print('vars',m.getNVars(),'cons',m.getNConss(),'arc cuts',m.data[3],flush=True)
    X=[solx(g.P,d) for d in readsol(nm).values()]; X=[x for x in X if violation(g.P,x)<1e-6]; x=max(X,key=lambda x:objective(g.P,x)); s,dev=warm(g,m,x); print('listed',objective(g.P,x),'composition deviation',dev,'feasible in my model',m.checkSol(s,original=True),flush=True); m.addSol(s)
    m.setParam('limits/time',tl); m.setParam('display/freq',500); m.setParam('display/verblevel',4 if 'v' in sys.argv else 1); m.optimize(); print('RESULT',nm,m.getStatus(),'bound',m.getDualbound(),'primal',m.getPrimalbound(),'nodes',m.getNNodes(),'%.0fs'%(time.time()-t0),flush=True)
