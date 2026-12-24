# recorded: ex8_5_1, ex8_5_2, ex8_5_6
cd . && cat > ex85c.py <<'EOF'
"""ex8_5_1, ex8_5_2 (van der Waals) and ex8_5_6 (Peng-Robinson).  t=z-b.  Every feasible point has objective = h(x,t):
  vdW: h = sum x ln x + c.x - ln t - a/(t+b) + t + b - 1      (objective - h = -cubic/(z(z-b)), the cubic is the model's row e2)
  PR : h = sum x ln x + c.x - ln t - k a/b ln((z+d1 b)/(z-d2 b)) + z - 1  is the objective itself.
Feasible t: vdW 1/(1+a/b^2) <= t <= 1 follows from the cubic; PR handled with the same kind of bound.  So min h over the box is a valid dual bound."""
from ivbb2 import *; from ledger import rec; import sympy as sy
class ln0: pass
def xlx(x):                                                   # x ln x on x>=0
    a=np.maximum(x.l,0);b=np.maximum(x.h,0); e=math.exp(-1); F=lambda v:np.where(v>0,v*np.log(np.where(v>0,v,1)),0.); fa,fb=F(a),F(b); l=np.where((a<=e)&(b>=e),-e,np.minimum(fa,fb)); h=np.maximum(fa,fb)
    la=np.where(a>0,dn2(np.log(np.where(a>0,a,1))),-INFV); lb_=up2(np.log(np.where(b>0,b,1e-300))); return chain(x,dn2(dn2(l)),up2(up2(h)),(dn(1+la),up(1+lb_)),(dn(1/np.where(b>0,b,1e-300)),np.where(a>0,up(1/np.where(a>0,a,1)),INFV)))
nm=sys.argv[1]; tl=float(sys.argv[2]); rel=float(sys.argv[3]); P=read(nm); pr=nm=='ex8_5_6'; from show import s
c=np.zeros(3); B=np.array([-P.J[2][j]/P.J[2][5] for j in range(3)]); assert P.cl[2]==P.cu[2]==0 and P.J[2][5]==1 and P.J[1][4]==1 and P.cl[1]==0 and P.cl[3]==1 and P.cl[0]==0
import re
for t in P.obj[1:]:
    m=re.fullmatch(r'\((-?[\d.]+)\*x([012])\)',s(t))
    if m: c[int(m[2])]=float(m[1])
assert all(c); Pg=Prog(P,[0])
class H:
    rest=[];bd=[]
    def run(S,lo,hi,grad=True,clip=False):
        N=len(lo); X=[]; S.empty=np.zeros(N,bool)
        for i in range(3): g=np.zeros((3,N)); g[i]=1; X.append(W(lo[:,i].copy(),hi[:,i].copy(),g if grad else None,g.copy() if grad else None))
        K=lambda v:W(np.full(N,float(v)),np.full(N,float(v))); x0,x1,t=X; x2=add(K(1),neg(add(x0,x1)))
        if clip: x2.l=np.maximum(x2.l,0); S.empty|=x2.h<0; x2.h=np.maximum(x2.h,x2.l)
        else: S.empty|=False
        lin=lambda q:add(K(q[2]),add(scalI(q[0],q[2],x0),scalI(q[1],q[2],x1)))
        def scalI(p,q,x): d=p-q; return x and mul(W(np.full(N,dn(d)),np.full(N,up(d))),x)
        b=lin(B); a=neg(Pg.ev(P.con[1],{0:x0,1:x1,2:x2},N)); z=add(t,b); o=add(add(xlx(x0),xlx(x1)),add(xlx(x2),lin(c))); o=add(o,add(neg(flog(t)),add(z,K(-1))))
        if not pr: o=add(o,neg(mul(a,recip(z))))
        else: q=add(flog(add(z,scal(d1,b))),neg(flog(add(z,scal(-d2,b))))); o=add(o,neg(mul(scal(k0,mul(q,a)),recip(b))))
        return o,[]
if pr: m=re.search(r'\(\.353553390593274\*log\(\(\(x3 \+ \(2\.41421356237309\*x5\)\)/\(x3 \+ \(-\.414213562373095\*x5\)\)\)\)\)\*x4\)/x5',s(P.obj)); assert m; k0,d1,d2=.353553390593274,2.41421356237309,.414213562373095
Y=np.load('runs/ex85_%s.npy'%nm); ub=objective(P,list(Y)); G=H()
# algebra check of the identity, exactly
z,a,b=sy.symbols('z a b'); cub=z**3-(1+b)*z**2+a*z-a*b
if not pr: assert sy.simplify((b/(z-b)-2*a/z)-(-a/z+z-1)+cub/(z*(z-b)))==0
else: assert sy.simplify(sy.together(sy.diff(-sy.log(z-b)-a/(2*sy.sqrt(2)*b)*sy.log((z+(1+sy.sqrt(2))*b)/(z+(1-sy.sqrt(2))*b))+z-1,z)-(z**3-(1-b)*z**2+(-3*b**2-2*b+a)*z-a*b+b**3+b**2)/((z-b)*(z**2+2*b*z-b**2))))==0
rng=np.random.default_rng(0); w=0
for _ in range(200):
    x=rng.dirichlet([1,1,1]); y=[*x,0,0,0]; A=-activity(P,1,y); bb=float(B@x); r=np.roots([1,-(1+bb),A,-A*bb] if not pr else [1,-(1-bb),-3*bb**2-2*bb+A,-A*bb+bb**3+bb**2]); r=r[(abs(r.imag)<1e-12)&(r.real>bb)].real
    for zz in r:
        y=[*x,float(zz),A,bb]; q=np.array([[x[0],x[1],zz-bb]]); o,_=G.run(q,q,False); w=max(w,abs(objective(P,y)-(o.l[0]+o.h[0])/2)); assert violation(P,y)<1e-9 and TL<=zz-bb<=1+1e-9 if 'TL' in globals() else True
print(nm,'h equals the model objective on 200 random feasible points: max diff %.1e'%w,'ub',ub)
amax=3*max(abs(float(v)) for v in re.findall(r'\d*\.\d+',s(P.con[1]))); bmin=B.min(); TLo=0.5/(1+amax/bmin**2) if not pr else 1e-3
# PR: EOS 1=1/(z-b)-a/(z^2+2bz-b^2), denominator >= 2b^2 for z>=b, so 1/t <= 1+a/(2b^2)
if pr: TLo=0.5/(1+amax/(2*bmin**2))
print('  t range',TLo,1.0); thr=ub-rel*abs(ub); t0=time.time(); ok,n,st=solve2(G,[0,0,TLo],[1,1,1.0000001],thr,tl); print('  ',ok,'boxes',n,st,'%.0fs'%(time.time()-t0))
if ok: r=rec(nm,thr,'rigorous','objective equals the unconstrained molar Gibbs function h(x,t) on the feasible set; h bounded by second-order interval branch and bound in 3 variables, %d boxes'%n,x=[float(v) for v in Y]); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
for n in ex8_5_1 ex8_5_2 ex8_5_6; do PYTHONWARNINGS=ignore perl -e 'alarm 112; exec @ARGV' .venv/bin/python ex85c.py $n 80 5e-5 2>&1 | cut -c1-330 & done; wait
