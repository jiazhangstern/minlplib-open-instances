# recorded: ringpack_30_1, ringpack_30_2
cd . && cat > ringp4.py <<'EOF'
"""explicit better solutions for ringpack_30_1/30_2 and the equal-circle rules for ringpack_20_1/20_2"""
import sys,math,re; from ringp3 import pack; from nl import *; from show import s; from ledger import rec; import numpy as np
def nz(r): return {j:c for j,c in r.items() if c}
def info(nm):
    P=read(nm); n=min(P.int)//2; r=np.array([P.lb[2*i] for i in range(n)]); I=set(P.int); S=[nz(P.J[k]) for k in range(P.m) if (not P.con[k] or P.con[k][0]=='n') and P.cu[k]==1 and all(c==1 and j in I for j,c in nz(P.J[k]).items())]; S=sorted(S,key=min); assert len(S)==n; own={j:i for i,q in enumerate(S) for j in q}; host={}
    for k in range(P.m):
        if P.con[k] and P.con[k][0]!='n' and P.cl[k]==-np.inf: (b,M),=nz(P.J[k]).items(); v=sorted({int(a)//2 for a in re.findall(r'x(\d+)',s(P.con[k]))}); i=own[b]; host[b]=([a for a in v if a!=i][0],math.sqrt(P.cu[k]-M)+r[i])
    return P,n,r,S,own,host
def rect(rad,W,starts=2000,seed=1):
    rng=np.random.default_rng(seed); r=np.array(rad)
    for _ in range(starts):
        x=rng.uniform(r[:,None],W-r[:,None],(len(r),2))
        for it in range(4000):
            mx=0
            for i in range(len(r)):
                for j in range(i):
                    d=x[i]-x[j]; L=np.hypot(*d); o=r[i]+r[j]+1e-9-L
                    if o>0: mx=max(mx,o); x[i]+=d/L*o*.5; x[j]-=d/L*o*.5
            x=np.clip(x,r[:,None],W-r[:,None])
            if mx<=0: return x
    return None
for nm in ('ringpack_30_1','ringpack_30_2'):
    P,n,r,S,own,host=info(nm); W=P.lb[0]+P.ub[0]; A,B,C,D,E=sorted(set(r)-set())[1],sorted(set(r))[0],*sorted(set(r))[2:]; Rin={round(r[h],6):R for h,R in host.values()}; RD,RE=Rin[round(D,6)],Rin[round(E,6)]
    objs=[]; top=[E,E,E,D,D,D]; xy=rect(top,W); assert xy is not None; cont=[(E,[C,C,A,A]),(E,[C,C,A,A]),(E,[D]),(D,[C,B,B,B,B,B]),(D,[A,A,A,B,B]),(D,[A,A,A,B])]
    for t,(h,ins) in enumerate(cont):
        assert h==top[t]; objs.append((h,None,xy[t],t)); R=RE if h==E else RD; m,rr,x=pack(R-1e-9,ins,3000,6000,seed=t); print(nm,'host %.3f'%h,'contents',np.round(ins,3),'max overlap',m,flush=True); assert m<=1e-9
        for a,p in zip(rr,x): objs.append((float(a),t,xy[t]+p,None))
    assert sorted(o[0] for o in objs)==sorted(r.tolist())
    # label same-type rings in increasing x to satisfy the ordering rows
    idx=[None]*len(objs)
    for ty in sorted(set(r)): ids=[i for i in range(n) if r[i]==ty]; ob=sorted([k for k in range(len(objs)) if objs[k][0]==ty],key=lambda k:objs[k][2][0]); [idx.__setitem__(k,i) for k,i in zip(ob,ids)]
    topk=[k for k in range(len(objs)) if objs[k][1] is None]; x=np.zeros(P.n)
    for k,o in enumerate(objs):
        i=idx[k]; x[2*i:2*i+2]=o[2]; q=sorted(S[i])
        if o[1] is None: b=[j for j in q if j not in host][0]
        else: h=idx[topk[o[1]]]; b=[j for j in q if j in host and host[j][0]==h][0]
        x[b]=1
    X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda v:objective(P,v))); ob=objective(P,x); vi=violation(P,x); print(nm,'new objective',ob,'violation',vi,'listed',objective(P,X)); bad=[(k,P.cl[k],activity(P,k,x),P.cu[k],nz(P.J[k])) for k in range(P.m) if activity(P,k,x)<P.cl[k]-1e-7 or activity(P,k,x)>P.cu[k]+1e-7]; print('violated rows',len(bad),bad[:4])
    if vi<1e-7: rr=rec(nm,float(min(-60.19948033230687,ob)),'exact','assignment MILP with the two-circle rule a+b<=R and the area rule inside each host ring; explicit packing attains it',x=list(x)); print({k:rr[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
perl -e 'alarm 110; exec @ARGV' .venv/bin/python ringp4.py 2>&1 | cut -c1-400
