"""water networks with fixed loads: rows F*(Cout-Cin)=L give, after dividing by F>0, Cout-Cin=L*t with t=1/F: linear, one t per unit for all contaminants. level 2: inflow shares t*inflow, summing to one."""
import numpy as np, collections
def rec(lb,ub,rows,ob,X,n0,level):
    lb,ub,X=list(lb),list(ub),list(X); units=collections.defaultdict(list)
    for r,a,b in rows:
        if a==b and a!=0 and len(r)==2 and all(len(m)==2 for m in r):
            m1,m2=r; c1,c2=r[m1],r[m2]
            if abs(c1+c2)<1e-12:
                F=set(m1)&set(m2)
                if len(F)==1: F=F.pop(); o=lambda m:m[0]+m[1]-F; (p,q)=(o(m1),o(m2)) if c1*a>0 else (o(m2),o(m1)); units[F].append((p,q,abs(a/c1)))       # F*(p-q)=L>0
    new=[]; nt=0; SH={}
    # linear propagation of inflow bounds is left to the caller; flow bounds from the loads
    for F,L in units.items():
        fl=max([lb[F]]+[l/(ub[p]-lb[q]) for p,q,l in L]); lb[F]=max(lb[F],fl*(1-1e-9)); fu=ub[F]
        if not np.isfinite(fu): fu=1e5
        lb.append(1/fu*(1-1e-9)); ub.append(1/lb[F]*(1+1e-9)); X.append(1/X[F]); t=len(lb)-1; nt+=1
        for p,q,l in L: new.append(({(p,):1.,(q,):-1.,(t,):-l},0.,0.))
        new.append(({tuple(sorted((F,t))):1.},1.,1.))
        for f0 in np.geomspace(lb[F],fu,9): new.append(({(t,):1.,(F,):1/f0**2},2/f0,np.inf))
        if level>=2:
            for r,a,b in rows:
                if a==b==0 and r.get((F,),0)==1. and all(len(m)==1 for m in r) and all(c==-1. for m,c in r.items() if m!=(F,)): new.append(({(tuple(sorted((m[0],t))) if m!=(F,) else ()):c for m,c in r.items()},0.,0.))
    if level>=3:
        T={}; 
        for F in units: T[F]=n0+list(units).index(F)
        lin=[(r,a) for r,a,b in rows if a==b and all(len(m)==1 for m in r)]; pr=lambda *m:tuple(sorted(m)); prods=collections.defaultdict(set)
        for r,_,_ in rows:
            for m in r:
                if len(m)==2: prods[m[0]].add(m[1]); prods[m[1]].add(m[0])
        for F,L in units.items():
            t=T[F]; bal=[]
            for r,a in lin:
                if r.get((F,),0)==1. and a==0 and all(c==-1. for m,c in r.items() if m!=(F,)): bal.append([m[0] for m in r if m!=(F,)])
            Cout=[p for p,q,l in L]; out=[d for d in bal if sum(any(c in prods[x] for c in Cout) for x in d)>=2 and all(sum(c in prods[x] for c in Cout)==len(Cout) for x in d if any(c in prods[x] for c in Cout))]
            if not out: print('no outflow row found for',F); continue
            D=max(out,key=lambda d:sum(any(c in prods[x] for c in Cout) for x in d))
            new.append(({**{pr(d,t):1. for d in D}},1.,1.))                                   # split shares F_d*t sum to one
            for p,q,l in L:
                new.append(({**{pr(d,q):1. for d in D},pr(F,q):-1.},0.,0.)); new.append(({**{pr(d,p):1. for d in D},pr(F,p):-1.},0.,0.))
                for d in D: new.append(({pr(d,p):1.,pr(d,q):-1.,pr(d,t):-l},0.,0.))           # F_d*(Cout-Cin)=L*share
            if level>=4:
                for r,a,b in rows:                                                            # inlet mass balance times t: Cin = sum share_in * conc
                    q_=[q for p,q,l in L if pr(F,q) in r and len(r)>2]
                    if a==b==0 and q_ and r[pr(F,q_[0])]==1.:
                        row={}
                        for m,c in r.items():
                            if m==pr(F,q_[0]): row[(q_[0],)]=row.get((q_[0],),0)+c
                            elif len(m)==1: row[pr(m[0],t)]=row.get(pr(m[0],t),0)+c
                            else:
                                x,y=m; f=x if ub[x]<=ub[y] and x in [z for d in bal for z in d] else y; f=f if f in [z for d in bal for z in d] else (x if f==y else y); cu=x+y-f; key=('sh',f,t)
                                if key not in SH: lb.append(0.); ub.append(1.); X.append(X[f]*X[t]); SH[key]=len(lb)-1; new.append(({pr(f,t):1.,(SH[key],):-1.},0.,0.))
                                row[pr(SH[key],cu)]=row.get(pr(SH[key],cu),0)+c
                        new.append((row,0.,0.))
    out=[]
    for r,a,b in new:
        c=r.pop((),0.); out.append((r,a-c,b-c))
    print('units with fixed loads',len(units),'contaminant rows',sum(map(len,units.values())),'level',level); return np.array(lb,float),np.array(ub,float),list(rows)+out,ob,np.array(X,float),len(lb)
