"""consts.py model.nl [points] : NE=200.  Compares the scalar functions of boxw.py (which use the decimals of the model file) with the model file itself in 60 digit arithmetic:
for random rates the file's own linear rows are solved for the states (double LU + refinement with 60 digit residuals); the objective of the file must equal 1e5*sum of squared residuals computed by the recursion with scalars()."""
import sys,re; from collections import Counter,defaultdict; import mpmath as mp, numpy as np; mp.mp.dps=60; sys.path[:0]=['pq','pq/two']; A=sys.argv; f=A[1]; NP=int(A[2]) if len(A)>2 else 4
src=open('pq/two/e2e2.py').read().split("sys.path[:0]")[0]; src=src.replace('float(c[1:])','mp.mpf(c[1:])').replace('(int(a),float(b))','(int(a),mp.mpf(b))').replace('float(q.split()[1])','mp.mpf(q.split()[1])').replace('s=0.','s=mp.mpf(0)').replace('np.array([ev','np.array([ev').replace('int(sys.argv[3])','200'); exec(src)
import scipy.sparse as sp, scipy.sparse.linalg as sla, boxw as B; from flint import arb,ctx; ctx.prec=220; B.constants(200); NE=200; rng=np.random.default_rng(11); xv=lambda s: mp.mpf(s)
c=Counter(re.findall(r'-?\d*\.\d+(?:e-?\d+)?',open(sys.argv[1]).read())); print('uses of the collocation decimals',{k:c[k] for k in ('-.21132486540519','-.78867513459481','-1.05662432702595e-2','-3.94337567297405e-2','-1.11645496846304e-3','-1.55502116982035e-2')})
def solve(rate,c0):
    x=[mp.mpf(0)]*nv; st=800*NE//50; z=16*NE; ini=list(range(z+15,z+23))
    for i,q in enumerate(rate): x[st+i]=q; x[z+i]=q
    for i,q in zip(ini,c0): x[i]=q
    fixed=set(range(z,z+15))|set(ini); free=[i for i in range(nv) if i not in fixed]; pos={j:i for i,j in enumerate(free)}; R=[];C=[];D=[]
    for i in range(nc):
        co=defaultdict(float)
        for j,c_ in J[i]: co[j]+=float(c_)
        t=seg[('C',i)]
        if t!=['n0']:
            for j in {int(q[1:]) for q in t if q[0]=='v'}:
                if j in pos:
                    a=ev(t,x); o=x[j]; x[j]=o+1; co[j]+=float(ev(t,x)-a); x[j]=o
        for j,c_ in co.items():
            if j in pos: R.append(i);C.append(pos[j]);D.append(c_)
    M=sla.splu(sp.csc_matrix((D,(R,C)),shape=(nc,len(free))))
    for it in range(12):
        r=con(x); m=max(abs(q) for q in r)
        if m<mp.mpf(10)**-38: break
        s=mp.mpf(10)**int(mp.log10(m)); d=M.solve(np.array([float(q/s) for q in r]))
        for j,i in pos.items(): x[j]-=s*mp.mpf(float(d[i]))
    return x,m
g0=[.692,.80768,.46535,.47108,.48217,.64376,.54229]; m0=[.27431,.10251,.24818,.10718,.00141,.01,.31998,.43919]; ok=True
from fractions import Fraction
def Ys():
    d=np.load(sys.argv[3] if len(sys.argv)>3 else 'B1200.npz')['Y']; return [[arb(round(float(q)*1e4))/10000 for q in w] for w in d]
Y=Ys(); assert all(abs(float(a)-b)<1e-15 for w,z in zip(Y,np.load(sys.argv[3] if len(sys.argv)>3 else 'B1200.npz')['Y']) for a,b in zip(w,z))
for q in range(NP):
    big=q%2; rate=[mp.mpf(float(v*np.exp(rng.normal(0,.7)+(big*rng.integers(0,2)*5)))) for v in g0+m0]; c0=[mp.mpf(float(round(rng.uniform(2e3,2e4),3))) for _ in range(8)]; x,m=solve(rate,c0); obj=ev(seg[('O',0)],x)+sum(c_*x[i] for i,c_ in G)
    A_=lambda v: arb(mp.nstr(v,50)); h=arb(1)/20; tot=arb(0); inn=[[arb(0)]*2 for _ in range(NE)]
    it=[(10*i,0) for i in range(20)]+[(199,2)]
    for s in range(8):
        g=A_(rate[s]) if s<7 else arb(0); k=g+A_(rate[7+s]); t=k*h/(1+k*h); R,al,be,ga,ov,oU=B.scalars(t,h,arb(1)); v=A_(c0[s])/10000; o=[]; out=[]
        for e in range(NE):
            w=inn[e]
            for ee,hh in it:
                if ee==e: o.append(ov[hh]*v+oU[hh][0]*w[0]+oU[hh][1]*w[1])
            z=[al[i]*v+ga[i][0]*w[0]+ga[i][1]*w[1] for i in (0,1)]; v=R*v+be[0]*w[0]+be[1]*w[1]; out.append(z)
        # the outflow of the maps is k*state in the units of boxw (checked through the objective); the next inflow is theta times it
        tot+=sum((a-Y[i][s])**2 for i,a in enumerate(o)); inn=[[g/k*y for y in z] for z in out]
    d=abs(A_(obj)-100000*tot)/A_(obj); good=float(d.abs_upper())<1e-28; ok&=good; print('point',q,'largest rate %.3g'%max(rate),'row residual',mp.nstr(m,3),'objective',mp.nstr(obj,12),'relative difference %.1e'%float(d.abs_upper()),'OK' if good else 'PROBLEM',flush=True)
print('ALL OK' if ok else 'PROBLEM')
