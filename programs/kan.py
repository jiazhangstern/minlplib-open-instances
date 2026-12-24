"""kan_*: recover f(x)=C0+C*sum_q psi_q(b_q+sum_p phi_pq(x_p)) (cubic spline pieces + w*silu) exactly from the rows, then second-order interval branch and bound in the inputs"""
import sys,time,json,numpy as np, numba as nb; from fractions import Fraction as Fr; from nl import *; from ledger import rec
F=lambda v:Fr(repr(float(v)))
def extract(nm):
    P=read(nm); I=set(P.int); lin0=lambda k:not P.con[k] or (P.con[k][0]=='n' and float(P.con[k][1])==0); J=[{j:F(c) for j,c in P.J[k].items() if c} for k in range(P.m)]
    iv={}                                    # binary -> (z var, lo, hi)
    for k in range(P.m):
        if lin0(k) and P.cl[k]==-np.inf and P.cu[k]<np.inf:
            z=[j for j in J[k] if j not in I]; b=[j for j in J[k] if j in I]
            if len(z)==1 and len(b)<=1: 
                s=J[k][z[0]]; assert abs(s)==1
                iv.setdefault(z[0],{}).setdefault(b[0] if b else None,[]).append((s,J[k][b[0]] if b else Fr(0),F(P.cu[k])))
    grp=[[j for j in J[k]] for k in range(P.m) if P.cl[k]==P.cu[k]==1 and set(J[k])<=I and set(J[k].values())=={1}]; pieces={}
    for z,d in iv.items():
        G=[g for g in grp if set(d)&set(g)]
        if not G: continue
        assert len(G)==1; pc=[]; free=d.get(None,[])
        for b in G[0]:
            lo=[-(c0-c) for s,c,c0 in d.get(b,[]) if s==-1]; hi=[c0-c for s,c,c0 in d.get(b,[]) if s==1]     # b=1: s z <= c0-c
            allr=[r for q in d.values() for r in q]; LO=max(-c0 for s,c,c0 in allr if s==-1); HI=min(c0 for s,c,c0 in allr if s==1)      # with the group row the b=0 versions give the outer grid
            pc.append((max(lo+[-max(c0 for s,c,c0 in allr if s==-1)]),min(hi+[max(c0 for s,c,c0 in allr if s==1)]),b))
        pc.sort(); assert all(abs(float(pc[i][1]-pc[i+1][0]))<1e-9 for i in range(len(pc)-1)),[(float(a),float(b)) for a,b,_ in pc]; pieces[z]=pc
    # representation of a variable: const, {root: (poly pieces list of 4 Fractions, silu coef)}
    root={}; defs={}; rep={}
    def mkroot(z,d=None): root[z]=len(root); defs[z]=d; K=len(pieces[z]); rep[z]=(Fr(0),{z:([[Fr(0),Fr(1),Fr(0),Fr(0)] for _ in range(K)],Fr(0))}); [rep.__setitem__(b,(Fr(0),{z:([[Fr(int(i==t)),Fr(0),Fr(0),Fr(0)] for i in range(K)],Fr(0))})) for t,(_,_,b) in enumerate(pieces[z])]
    def isroot(j): return j in root
    def comb(ts):
        c=Fr(0); R={}
        for w,(c1,r1) in ts:
            c+=w*c1
            for z,(p,s) in r1.items():
                if z not in R: R[z]=([[Fr(0)]*4 for _ in p],Fr(0))
                R[z]=([[a+w*b for a,b in zip(u,v)] for u,v in zip(R[z][0],p)],R[z][1]+w*s)
        return c,R
    def vs(e,o): 
        if e[0]=='v': o.add(e[1])
        elif e[0]!='n': [vs(b,o) for b in e[1:]]
        return o
    def ev(e):                               # polynomial expression, products inside one root
        o=e[0]
        if o=='n': return F(e[1]),{}
        if o=='v': return rep[e[1]]
        if o=='neg': return comb([(Fr(-1),ev(e[1]))])
        if o=='+': return comb([(Fr(1),ev(b)) for b in e[1:]])
        if o=='*':
            a=ev(e[1])
            for b in e[2:]:
                b=ev(b)
                if not a[1]: a=comb([(a[0],b)]); continue
                if not b[1]: a=comb([(b[0],a)]); continue
                (z,(p,s)),=a[1].items(); (y,(q,t)),=b[1].items(); assert z==y and s==t==0; pp=[]
                for u,v in zip(p,q):
                    u=[u[0]+a[0]]+u[1:]; v=[v[0]+b[0]]+v[1:]; w=[Fr(0)]*7
                    for i in range(4):
                        for j in range(4): w[i+j]+=u[i]*v[j]
                    assert not any(w[4:]); pp.append(w[:4])
                a=(Fr(0),{z:(pp,Fr(0))})
            return a
        if o=='/' and e[1][0]=='v' and e[2]==('+',('exp',('neg',e[1])),('n','1')) : 
            z=[r for r in rep[e[1][1]][1]]; assert len(z)==1; z=z[0]; assert rep[e[1][1]]==rep[z]; return Fr(0),{z:([[Fr(0)]*4 for _ in pieces[z]],Fr(1))}
        raise ValueError(e)
    alias=[k for k in range(P.m) if lin0(k) and len(J[k])==2 and P.cl[k]==P.cu[k]==0 and sorted(J[k].values())==[-1,1]]; todo=[k for k in range(P.m) if P.cl[k]==P.cu[k] and not (set(J[k])<=I)]
    NV=[vs(P.con[k],set()) if not lin0(k) else set() for k in range(P.m)]; args=set(pieces); prod={k:[j for j in J[k]] for k in range(P.m)}
    # input roots: spline arguments that are not determined by other spline outputs
    out=[j for j,c in enumerate(P.g if isinstance(P.g,(list,np.ndarray)) else [P.g.get(j,0) for j in range(P.n)]) if c]; assert P.obj is None or P.obj[0]=='n' or not P.obj; assert len(out)==1
    prim=[j for j in range(P.n) if j not in I and j not in args]; pend=list(todo)
    def sweep():
        ch=True
        while ch:
            ch=False
            for k in list(pend):
                un=[j for j in set(J[k])|NV[k] if j not in rep]
                if not un: pend.remove(k); chk.append(k); ch=True; continue
                if len(un)==1 and un[0] in J[k] and un[0] not in NV[k]:
                    j=un[0]; r=comb([(-1/J[k][j],ev(P.con[k])) if not lin0(k) else (Fr(0),(Fr(0),{}))]+[(-c/J[k][j],rep[i]) for i,c in J[k].items() if i!=j]+[(1/J[k][j],(F(P.cl[k]),{}))])
                    al=[z for z in r[1]]; same=j in args and len(al)==1 and r[0]==0 and r[1][al[0]]==rep[al[0]][1][al[0]]      # exact copy of an existing root
                    if same:
                        z=al[0]; assert len(pieces[z])==len(pieces[j]) and all(abs(float(u[0]-v[0]))<1e-12 and abs(float(u[1]-v[1]))<1e-12 for u,v in zip(pieces[z],pieces[j])),('grids differ',z,j); rep[j]=rep[z]; [rep.__setitem__(bj,rep[bz]) for (_,_,bj),(_,_,bz) in zip(pieces[j],pieces[z])]
                    elif j in args: mkroot(j,r)
                    else: rep[j]=r
                    pend.remove(k); ch=True
    chk=[]; tail={j for k in alias for j in J[k]}
    inp=[]
    for z in sorted(args):                    # greedily declare an input root when nothing else can be derived; keep it only if needed
        if z in rep: continue
        pass
    cand=sorted(args,key=lambda z:(sum(1 for k in todo if z in J[k]),z))
    # inputs = arguments having the scaling row with an outside variable that occurs nowhere else
    use={}
    for k in todo:
        for j in set(J[k])|NV[k]: use[j]=use.get(j,0)+1
    for k in todo:
        if lin0(k) and len(J[k])==2:
            a,b=J[k]
            for u,v in ((a,b),(b,a)):
                if use[u]==1 and u not in args and u!=out[0] and v in args and v not in rep: mkroot(v); inp.append(v)
    sweep(); assert out[0] in rep and not pend,(len(pend),[ (k,J[k],[j for j in set(J[k])|NV[k] if j not in rep]) for k in pend[:3]])
    return P,inp,root,defs,pieces,rep,out[0],chk
def build(nm):
    P,inp,root,defs,pieces,rep,o,chk=extract(nm); hid=[z for z in root if defs[z] is not None]; c,R=rep[o]; assert set(R)<=set(hid); p,q=len(inp),len(hid); K=max(len(pieces[z]) for z in root)
    T=np.zeros((p+q,K+1)); nK=np.zeros(p+q,np.int64)
    for i,z in enumerate(inp+hid): t=[float(a) for a,_,_ in pieces[z]]+[float(pieces[z][-1][1])]; nK[i]=len(pieces[z]); T[i,:len(t)]=t; T[i,len(t):]=np.inf
    def loc(pp,z): # shift each cubic to the piece midpoint
        o_=np.zeros((K,4))
        for i,u in enumerate(pp): m=F(float((T[(inp+hid).index(z)][i]+T[(inp+hid).index(z)][i+1])/2)); o_[i]=[float(u[0]+m*(u[1]+m*(u[2]+m*u[3]))),float(u[1]+m*(2*u[2]+3*m*u[3])),float(u[2]+3*m*u[3]),float(u[3])]
        return o_
    A=np.zeros((p,q,K,4)); wA=np.zeros((p,q)); b=np.zeros(q); B=np.zeros((q,K,4)); wB=np.zeros(q)
    for j,z in enumerate(hid):
        c1,r1=defs[z]; b[j]=float(c1); assert set(r1)<=set(inp)
        for i,x in enumerate(inp):
            if x in r1: A[i,j]=loc(r1[x][0],x); wA[i,j]=float(r1[x][1])
        B[j]=loc(R[z][0],z); wB[j]=float(R[z][1])
    lo=[max(P.lb[z],T[i,0]) for i,z in enumerate(inp)]; hi=[min(P.ub[z],T[i,nK[i]]) for i,z in enumerate(inp)]
    # bounds of every variable that is affine in one input root alone
    for j,(c1,r1) in rep.items():
        if len(r1)==1 and j not in root:
            z,(pp,s)=next(iter(r1.items()))
            if z in inp and s==0 and all(u==pp[0] for u in pp) and pp[0][2]==pp[0][3]==0 and pp[0][1]!=0:
                i=inp.index(z); e=[(F(v)-c1-pp[0][0])/pp[0][1] for v in (P.lb[j],P.ub[j]) if np.isfinite(v)]; f=[np.isfinite(P.lb[j]),np.isfinite(P.ub[j])]; w=pp[0][1]>0
                if f[0]: v=float((F(P.lb[j])-c1-pp[0][0])/pp[0][1]); (lo.__setitem__(i,max(lo[i],v)) if w else hi.__setitem__(i,min(hi[i],v)))
                if f[1]: v=float((F(P.ub[j])-c1-pp[0][0])/pp[0][1]); (hi.__setitem__(i,min(hi[i],v)) if w else lo.__setitem__(i,max(lo[i],v)))
    return P,inp,hid,rep,(T,nK,A,wA,b,B,wB,float(c)),np.array(lo),np.array(hi),o
