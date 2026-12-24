# recorded: fct, worst
cd . && cat > worst.py <<'EOF'
"""worst (min): objective separates: 20682900 + 2*95.54 exp(.09167 x31) + F1(x32,x34) + F2(x33,x35); errorf = standard normal cdf.
F1 = 2S -30000 a -30000 b +5000 c +15000 d ,  S=93.27 exp(.33889 x32)  (futures price), a=e^{-r32}(N(d1)S-95N(d1-s)) etc. All 2-D, bounded with outward-rounded interval gradients and Hessians."""
from ivbb2 import *; from scipy.special import ndtr; from ledger import rec; from scipy.optimize import minimize
S2PI=1/math.sqrt(2*math.pi)
def Phi(x):
    e=4e-15; l=np.maximum(ndtr(x.l)*(1-e)-1e-300,0);h=np.minimum(ndtr(x.h)*(1+e)+1e-300,1); p=lambda t:S2PI*np.exp(-t*t/2); m=np.where((x.l<=0)&(x.h>=0),0,np.minimum(abs(x.l),abs(x.h))); M=np.maximum(abs(x.l),abs(x.h)); d=(p(M)*(1-e)-1e-300,p(m)*(1+e)+1e-300); q=imul(-x.h,-x.l,*d); return chain(x,l,h,d,q)
def F(which):
    class G:
        rest=[];bd=[]
        def run(s,lo,hi,grad=True,clip=False):
            N=len(lo); s.empty=np.zeros(N,bool); X=[]
            for i in (0,1): g=np.zeros((2,N)); g[i]=1; X.append(W(lo[:,i].copy(),hi[:,i].copy(),g if grad else None,g.copy() if grad else None))
            K=lambda v:W(np.full(N,float(v)),np.full(N,float(v))); r,v=X; c=lambda a,x:scal(a,x); iv=recip(v)
            if which==1: S0,T,k1,k2,sq=93.27,.33889,1.71779218689115,.169445,.582142594215541; legs=[(-30000,'c',95,.0105263157894737),(-30000,'c',97,.0103092783505155),(5000,'p',95,.0105263157894737),(15000,'p',97,.0103092783505155)]; m=2
            else: S0,T,k1,k2,sq=91.03,.58889,1.30311549893554,.294445,.767391686168152; legs=[(25000,'c',95,.0105263157894737),(-50000,'c',97,.0103092783505155),(25000,'c',99,.0101010101010101),(50000,'p',99,.0101010101010101)]; m=1
            S=scal(S0,fexp(scal(T,r))); D=fexp(scal(-T,r)); o=scal(m,S)
            for w,ty,Kk,ik in legs:
                d1=scal(k1,mul(add(flog(scal(ik,S)),scal(k2,sqr(v))),iv)); d2=add(d1,scal(-sq,v))
                q=add(mul(Phi(d1),S),scal(-Kk,Phi(d2))) if ty=='c' else add(scal(Kk,Phi(neg(d2))),neg(mul(Phi(neg(d1)),S))); o=add(o,scal(w,mul(D,q)))
            return o,[]
    return G()
d={}
for l in open('data/minlplib/x_sol/minlplib/sol/worst.p1.sol'): s=l.split(); d[s[0]]=float(s[1])
BX={1:([.06175,.0368],[.095,.0768]),2:([.0619,.0368],[.0939,.0768])}; one=2*95.54*math.exp(.09167*.05245); tot=20682900+one; ub=tot; val=lambda G,x:(lambda o:float(o.l[0]+o.h[0])/2)(G.run(np.array([x]),np.array([x]),False)[0])
with second(): v=20682900+2*95.54*math.exp(.09167*d['x31'])+val(F(1),[d['x32'],d['x34']])+val(F(2),[d['x33'],d['x35']]); print('listed point: model',d['objvar'],'mine',v,'x31',d['x31'],[d[k] for k in ('x32','x34','x33','x35')])
assert abs(v-d['objvar'])<1e-3; lb=tot*(1-1e-15); eps=100.; good=True
for w in (1,2):
    G=F(w); lo,hi=BX[w]
    with second(): r=min((minimize(lambda x:val(G,np.clip(x,lo,hi)),[lo[0]+a*(hi[0]-lo[0]),lo[1]+b*(hi[1]-lo[1])],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-7)) for a in (.02,.5,.98) for b in (.02,.5,.98)),key=lambda r:r.fun)
    ok,n,s=solve2(G,lo,hi,r.fun-eps,40); print('F%d min'%w,r.fun,np.clip(r.x,lo,hi),ok,'boxes',n,s); ub+=r.fun; lb+=r.fun-eps; good&=ok
print('best',ub,'bound',lb,'listed',d['objvar'])
if good: print(rec('worst',lb,'rigorous','objective separates into a monotone 1-D term and two 2-D functions, each bounded by interval branch and bound'))
EOF
PYTHONWARNINGS=ignore perl -e 'alarm 110; exec @ARGV' .venv/bin/python worst.py 2>&1 | cut -c1-420
.venv/bin/python - <<'EOF'
from ledger import rec
# fct: objvar=2*x6+x7, x6=|sin|+|sin|>=0, x7=sum of squares>=0; x8..x12=0 satisfies e8,e9,e10 -> optimum exactly 0
r=rec('fct',0.0,'exact','objective is 2(|sin|+|sin|)+sum of squares >= 0, attained at the zero vector',optimal=True); print(r['name'],r['new_dual'],r['closed'])
EOF
