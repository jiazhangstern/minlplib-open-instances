from show import *; import numpy as np, re, math
def nz(r): return {j:c for j,c in r.items() if c}
def load(nm):
    P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); g={j:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; n=min(P.int)//2; r=np.array([P.lb[2*i] for i in range(n)])
    own={}; sums={}
    for k in range(P.m):
        rr=nz(P.J[k])
        if (not P.con[k] or P.con[k][0]=='n') and P.cu[k]==1 and all(c==1 for c in rr.values()) and all(j in P.int for j in rr):
            i=min(rr)-2*n; own.update({j:i for j in rr}); sums[i]=rr
    host={}; pre={}; other=[]
    for k in range(P.m):
        rr=nz(P.J[k])
        if P.con[k] and P.con[k][0]!='n':
            if P.cl[k]==-np.inf:           # nesting: d^2 + M b <= M + (Rin-r)^2
                (b,M),=rr.items(); v=sorted({int(a)//2 for a in re.findall(r'x(\d+)',s(P.con[k]))}); i=own[b]; j=[a for a in v if a!=i][0]; host[b]=(j,math.sqrt(P.cu[k]-M))
        elif P.cu[k]==0 and len(rr)==2 and all(j in P.int for j in rr): b=[j for j,c in rr.items() if c>0]; a=[j for j,c in rr.items() if c<0]; pre.setdefault(b[0],[]).append(a[0])
        elif P.cu[k]!=1: other.append((k,P.cl[k],rr,P.cu[k]))
    return P,X,g,n,r,own,sums,host,pre,other
if __name__=='__main__':
    import sys
    for nm in sys.argv[1:]:
        P,X,g,n,r,own,sums,host,pre,other=load(nm); print('==',nm,'r',r.round(6)); print(' profits by ring: own option -> coef'); types=sorted(set(r.round(9)))
        seen=set()
        for b in P.int:
            i=own[b]; h=host.get(b); key=(round(r[i],6),round(r[h[0]],6) if h else None,round(-g.get(b,0),5),len(pre.get(b,[])))
            if key in seen: continue
            seen.add(key); print('  ring r=%.4f'%r[i],'in host r=%.4f Rin=%.6f'%(r[h[0]],h[1]+r[i]) if h else 'no nesting row','profit',round(-g.get(b,0),5),'needs',[(own[a],'direct' if a<3*n else a) for a in pre.get(b,[])][:3])
        print(' other rows',len(other),other[:3]); print(' listed choice',[(own[b],round(r[own[b]],3),'in',host[b][0] if b in host else 'cont',round(-g[b],3)) for b in P.int if X[b]>.5]); print(' ub each at best',sum(max(-g[b] for b in sums[i]) for i in sums))
