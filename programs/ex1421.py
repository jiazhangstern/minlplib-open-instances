"""ex14_2_1: t>=0 is a bound, so the optimum is 0 iff g_k=u_k (k=0,1,2), sum x=1 has a solution in the box.  Newton (mpmath) + Krawczyk existence test in Arb ball arithmetic."""
import mpmath as mp, flint; from flint import arb; from nl import *; from ledger import rec
mp.mp.dps=50; flint.ctx.dps=45; P=read('ex14_2_1'); C=lambda t:arb(str(t))
class D:                                      # dual numbers over arb
    def __init__(s,v,d): s.v=v;s.d=d
def E(e,x):
    o=e[0]
    if o=='n': return D(C(e[1]),[arb(0)]*4)
    if o=='v': return x[e[1]] if e[1]<P.n else E(P.ce[e[1]-P.n],x)
    a=[E(b,x) for b in e[1:]]
    if o=='+': return D(sum((b.v for b in a),arb(0)),[sum((b.d[i] for b in a),arb(0)) for i in range(4)])
    if o=='-': return D(a[0].v-a[1].v,[p-q for p,q in zip(a[0].d,a[1].d)])
    if o=='neg': return D(-a[0].v,[-p for p in a[0].d])
    if o=='*': return D(a[0].v*a[1].v,[p*a[1].v+q*a[0].v for p,q in zip(a[0].d,a[1].d)])
    if o=='/': return D(a[0].v/a[1].v,[(p*a[1].v-q*a[0].v)/(a[1].v*a[1].v) for p,q in zip(a[0].d,a[1].d)])
    if o=='log': return D(a[0].v.log(),[p/a[0].v for p in a[0].d])
    raise ValueError(o)
def F(v):
    x=[D(v[i],[arb(int(i==j)) for j in range(4)]) for i in range(4)]; r=[E(P.con[k],x) for k in range(3)]; return [r[k].v-C(repr(float(P.cu[k]))) for k in range(3)]+[v[0]+v[1]+v[2]-1],[r[k].d for k in range(3)]+[[arb(1)]*3+[arb(0)]]
X=[solx(P,d) for d in readsol('ex14_2_1').values()]; x=min(X,key=lambda x:objective(P,x)); v=[arb(t) for t in x[:4]]; mid=lambda a:arb(a.mid())
for _ in range(9):
    f,J=F(v); A=flint.arb_mat(4,4,[mid(q) for r in J for q in r]); b=flint.arb_mat(4,1,[mid(q) for q in f]); s=A.solve(b); v=[mid(v[i]-s[i,0]) for i in range(4)]
f,J=F(v); Y=flint.arb_mat(4,4,[mid(q) for r in J for q in r]).inv(); r=arb('1e-12'); box=[arb(v[i].mid(),1e-12) for i in range(4)]; _,JB=F(box); ok=True
for i in range(4):
    q=arb(0)
    for k in range(4): q-=Y[i,k]*f[k]
    for j in range(4):
        m=arb(int(i==j))
        for k in range(4): m-=Y[i,k]*JB[k][j]
        q+=m*arb(0,1e-12)
    ok&=bool(abs(q)<arb('0.99e-12'))
inb=all(arb(float(P.lb[j]))<box[j]<arb(float(P.ub[j])) for j in range(4)); y=[float(t.mid()) for t in v]+[0.]; print('root',[t.str(15) for t in v],'Krawczyk existence',ok,'inside box',inb,'| point obj',objective(P,y),'viol %.1e'%violation(P,y))
if ok and inb: r=rec('ex14_2_1',0.,'rigorous','t>=0; a root of the equations with t=0 exists in the box (Krawczyk test in ball arithmetic)',x=y,optimal=True); print({k:r[k] for k in ('new_dual','new_primal','viol','closed')})
P=read('ex14_1_5'); y=[1.]*5+[0.]; print('ex14_1_5 ones',objective(P,y),violation(P,y)); rec('ex14_1_5',0.,'exact','rows come in pairs so t>=0; the all-ones vector attains 0 exactly',x=y,optimal=True)
