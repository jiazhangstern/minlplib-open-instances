# recorded: knp5-40, knp5-41, knp5-42, knp5-43, knp5-44
cd . && .venv/bin/python - <<'EOF'
s=open('ledger.py').read()
s=s.replace("    r['improved_dual']=bool(","    r['closed']=bool(optimal or (r['relgap'] is not None and r['relgap']<=1e-4)); r['relgap']=None if r['relgap'] is None else float(r['relgap'])\n    r['improved_dual']=bool(")
open('ledger.py','w').write(s)
s=open('catmix.py').read(); s=s.replace("r['optimal']=r['relgap']<1e-4; json.dump(r,open(RES+nm+'.json','w'),indent=1)","")
open('catmix.py','w').write(s)
EOF
rm -f results/catmix100.json
cat > knp5.py <<'EOF'
"""knp5-N: N points on the sphere |x|^2=4 in R^5, maximise t. Delsarte: f=sum f_k P_k, f_k>=0, f<=0 on [-1,s], f(1)<N f_0  =>  some pair has cosine > s."""
from ledger import *; from fractions import Fraction as F; from flint import fmpq_poly,fmpq; import highspy; from scipy.optimize import linprog
def geg(n,d):
    P=[fmpq_poly([1]),fmpq_poly([0,1])]; t=fmpq_poly([0,1])
    for k in range(1,d): P.append((t*P[k]*fmpq(2*k+n-2)-P[k-1]*fmpq(k))*fmpq(1,k+n-2))
    return P
def structure(nm):
    P=read(nm); tv=[v for v in P.g if P.g[v]][0]; N=(P.n-1)//5; assert P.sense=='max' and P.g[tv]==1; co=set(); pairs=set()
    for k in range(P.m):
        p=full_poly(P,k)
        if (tv,) in p:
            c=p.pop((tv,)); sq={t for t in p if len(set(t))==1}; vs=sorted({v for t in p for v in t}); assert len(vs)==10 and all(p[(v,v)]==1 for v in vs) and P.cl[k]==0 and P.cu[k]>1e300
            bl={v//5 for v in vs}; assert len(bl)==2; i,j=sorted(bl); assert all(p[(5*i+r,5*j+r)]==-2 for r in range(5)) and len(p)==15; pairs.add((i,j)); co.add(c)
        else: assert P.cl[k]==P.cu[k]==4 and len(p)==5 and all(c==1 for c in p.values())
    assert len(co)==1 and len(pairs)==N*(N-1)//2; return P,N,co.pop(),tv     # |x-y|^2 + co*t >=0, |x-y|^2=8(1-cos)
def lp(N,s,d,Pf,marg=0.):
    t=np.concatenate([-1+(s+1)*(1-np.cos(np.linspace(0,np.pi,900)))/2]); V=np.array([np.polyval(p,t) for p in Pf]).T   # f_0=1; min f(1)
    r=linprog(np.ones(d),A_ub=V[:,1:],b_ub=-V[:,0]-marg,bounds=[(0,None)]*d,method='highs'); return (1+r.fun,r.x) if r.status==0 else (np.inf,None)
def cert(N,s,x,PP):
    f=PP[0]*fmpq(1); 
    for k,c in enumerate(x,1):
        q=F(max(c,0)).limit_denominator(10**9); f+=PP[k]*fmpq(q.numerator,q.denominator)
    if not f(fmpq(1))<N: return False
    S=fmpq(s.numerator,s.denominator)
    # exact: f<0 on [-1,s] iff f(-1)<0 and no real root there; count roots of g(u)=(1+u)^d f((s u -1)/(1+u))... use Descartes/Vincent bisection in exact arithmetic
    def neg(a,b,dep=0):
        # f(a+(b-a)x), x in[0,1]: Bernstein coefficients all negative => f<0
        g=f(fmpq_poly([a,b-a])); n=g.degree(); c=[g[i] for i in range(n+1)]
        from math import comb
        B=[sum((c[i]*fmpq(comb(j,i),comb(n,i)) for i in range(j+1)),fmpq(0)) for j in range(n+1)]
        if all(v<0 for v in B): return True
        if B[0]>=0 or B[-1]>=0 or dep>40: return False
        m=(a+b)/2; return neg(a,m,dep+1) and neg(m,b,dep+1)
    return neg(fmpq(-1),S)
if __name__=='__main__':
    d=16; PP=geg(5,d); Pf=[np.array([float(F(int(p[i].p),int(p[i].q))) for i in range(p.degree(),-1,-1)]) for p in PP]
    for nm in sys.argv[1:] or ['knp5-40','knp5-41','knp5-42','knp5-43','knp5-44']:
        P,N,c,tv=structure(nm); lo,hi=0.2,0.6
        for _ in range(32):
            m=(lo+hi)/2; v,_x=lp(N,m,d,Pf)
            if v<N: lo=m
            else: hi=m
        ok=False
        for back in (1e-7,1e-6,1e-5,1e-4,1e-3):
            s=F(lo-back).limit_denominator(10**8)
            for mg in (back*.3,back*.03,back*3):
                v,x=lp(N,float(s),d,Pf,mg)
                if x is not None and v<N and cert(N,s,x,PP): ok=True;break
            if ok: break
        assert ok; ub=float((8*(1-s))/F(-c))*(1+1e-15); xb=None
        if N==40:                                # D5 roots: 40 vectors (+-1,+-1,0,0,0), scaled to radius 2
            import itertools
            pts=[[ (a if i==p else b if i==q else 0)*math.sqrt(2) for i in range(5)] for p,q in itertools.combinations(range(5),2) for a in(1,-1) for b in(1,-1)]; xb=np.zeros(P.n); xb[:200]=np.array(pts).ravel(); xb[tv]=4/(-c)*(1-1e-15)
        r=rec(nm,ub,'rigorous','Delsarte linear-programming bound, exact rational certificate (degree %d)'%d,x=xb); print(nm,'cos>',float(s),'dual %.8f'%ub,'listed',r['listed_dual'],r['listed_primal'],'best primal',r['best_primal'],r.get('viol'),'gap %.3f'%r['relgap'],flush=True)
EOF
(.venv/bin/python catmix.py > runs/catmix.log 2>&1 & .venv/bin/python knp5.py > runs/knp5.log 2>&1 & wait); tail -5 runs/catmix.log; tail -8 runs/knp5.log
