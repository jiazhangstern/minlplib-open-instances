"""find which step of the tightening loses a feasible point"""
from byd import *; from fractions import Fraction as Fr; from decimal import Decimal; OLD=os.environ.get('OLD')=='1'; nm=sys.argv[1]; sd=int(sys.argv[2]); s=Box3(nm,0.); g=np.random.default_rng(sd); t=time.time(); n=cut=0
def F(x): E=s.AI@x; v=s.o[s.I]/E; gg=s.t-s.AI.T@v; return float(abs(x*gg).sum()),v,gg
k1=np.arange(1,11); M=[np.array(a) for a,lo,hi in s.cons if np.isfinite(lo) and not np.isfinite(hi)]; LO=[lo for a,lo,hi in s.cons if np.isfinite(lo) and not np.isfinite(hi)]
def inside(nd,x,v,gg): 
    T=lambda a,b,y,nme:[(nme,k,float(a[k]),float(y[k]),float(b[k])) for k in range(len(y)) if y[k]<a[k]-1e-9*(abs(a[k])+1e-3) or y[k]>b[k]+1e-9*(abs(b[k])+1e-3)]
    return T(nd[0],nd[1],x,'x')+T(nd[2],nd[3],v,'v')+T(nd[4],nd[5],gg,'g')
while time.time()-t<45 and cut<4:
    if g.random()<.3: x=s.x0*np.exp(g.normal(0,10.**-g.integers(1,9),10))+(g.random(10)<.3)*10.**g.uniform(-9,1,10)
    else: x=g.dirichlet(np.ones(10)*.3)*1e4/k1
    x*=1e4/(k1@x)
    if any(a@x<lo for a,lo in zip(M,LO)): continue
    f,v,gg=F(x); s.fm=f*(1+1e-7)+1e-12; w=10.**-g.integers(0,8); r=lambda:g.random(10)*w; l=np.maximum(x*(1-r())-(g.random(10)<.3)*w,0); u=x*(1+r())+(g.random(10)<.3)*w; r7=lambda:g.random(s.m)*w; vl=v*(1-r7()); vu=v*(1+r7()); q=1e-3 if g.random()<.5 else 1; mg=1e-13 if OLD else 1e-11*(1+abs(gg)); gl=gg-r()*q-mg; gu=gg+r()*q+mg; nd=[l,u,vl,vu,gl,gu]; n0=[q.copy() for q in nd]; n+=1; s.gb=None
    def exact():
        X=[Fr(float(q)) for q in x]; T=data.text; C=[Fr(Decimal(repr(float(q)))) for q in data.c]; Ei={i:sum(Fr(Decimal(T[i,k]))*X[k] for k in range(10) if (i,k) in T) for i in s.I}; V=[Fr(int(s.o[i]))/Ei[i] for i in s.I]; G=[C[k]-sum(Fr(Decimal(T[i,k]))*V[j] for j,i in enumerate(s.I) if (i,k) in T) for k in range(10)]
        o=[('g',k) for k in range(10) if not Fr(float(n0[4][k]))<=G[k]<=Fr(float(n0[5][k]))]+[('v',j) for j in range(s.m) if not Fr(float(n0[2][j]))<=V[j]<=Fr(float(n0[3][j]))]+[('x',k) for k in range(10) if not Fr(float(n0[0][k]))<=X[k]<=Fr(float(n0[1][k]))]; e=sum((k+1)*X[k] for k in range(10))-10000; val=float(sum(abs(X[k]*G[k]) for k in range(10))); return o,float(e),val<=s.fm
    ok=s.tight3(nd,1); z=inside(nd,x,v,gg)
    if ok and not z: 
        s.gb=(nd[4],nd[5]); st,b,xx=s.lp(*nd[:4],s.fm); s.gb=None
        if b*s.sw>f*(1+1e-9)+1e-12: cut+=1; print('exact: outside the box',exact()[0],'row error %.1e value ok %s'%exact()[1:],end=' | '); print('LP step',st,b*s.sw,'value',f,'w',w)
    else:
        cut+=1; print('exact: outside the box',exact()[0],'row error %.1e value ok %s'%exact()[1:],end=' | '); print('TIGHTEN step ok',ok,'lost',z[:3],'w',w,'f',f); nd=[q.copy() for q in n0]; print('   after fbbt alone',s.fbbt(*nd[:4],1),inside(nd,x,v,gg)[:3]); print('   row activity',k1@x-1e4,'E*v-o',float(abs((s.AI@x)*v-s.o[s.I]).max()))
print(nm,'boxes',n,'problems',cut)

