"""stronger relaxation for water networks. unit q: concentrations C_qk, throughput F_q, outflows r_qd, share s_qd=r_qd/F_q.
level 1: M_qk=F_q*C_qk ; C_qk*r_qd = s_qd*M_qk ; r_qd = s_qd*F_q ; sum_d s_qd = 1  (two different McCormick envelopes for the same product)
level 2: every inflow i of q is followed through the split: z_iqd=f_iq*s_qd ; amount of k: C_qk*r_qd = sum_i (amount of k in inflow i)*s_qd + load_qk*s_qd,
         for reuse inflow from p the amount C_pk*f_pq is the product column, its share u=C_pk*z_pqd."""
import numpy as np, collections
def ext(P,lb,ub,rows,ob,X,level):
    INF=np.inf; pr={m for r,_,_ in rows for m in r if len(m)==2}; nb=collections.defaultdict(set); [ (nb[i].add(j),nb[j].add(i)) for i,j in pr ]
    lb,ub=list(lb),list(ub); X=list(X); names=[P.vn[j] for j in range(P.n)]; new=[]; eq=[(r,a) for r,a,b in rows if a==b and all(len(m)==1 for m in r)]
    def var(l,u,x,n): lb.append(l);ub.append(u);X.append(x);names.append(n); return len(lb)-1
    pair=lambda i,j: tuple(sorted((i,j)))
    units=[]; seen=set()
    for r,a in eq:                                             # outflow balance: F - sum r_qd (- surplus) = 0
        if a!=0: continue
        pos=[m[0] for m,c in r.items() if c>0]; neg=[m[0] for m,c in r.items() if c<0]
        if len(pos)!=1 or any(abs(abs(c)-1)>1e-12 for c in r.values()): continue
        F=pos[0]; Cs=[v for v in nb[F] if sum(d in nb[v] for d in neg)>=2]
        if Cs and F not in seen: seen.add(F); units.append((F,neg,sorted(Cs)))
    inb={}
    for r,a in eq:
        if a!=0: continue
        pos=[m[0] for m,c in r.items() if c>0]; neg=[m[0] for m,c in r.items() if c<0]
        if len(pos)==1 and any(pos[0]==F for F,_,_ in units) and not any(set(neg)==set(D) for F,D,_ in units if F==pos[0]): inb[pos[0]]=neg
    own={d:(q,F) for q,(F,D,_) in enumerate(units) for d in D}; S={}; cols=collections.Counter()
    for q,(F,D,Cs) in enumerate(units):
        x=X[F]
        for t,d in enumerate(D): S[q,d]=var(0.,1.,X[d]/x if x>1e-9 else float(t==0),'s_%s_%s'%(names[d],q)); new.append(({pair(S[q,d],F):1.,(d,):-1.},0.,0.)); cols['share*F']+=1
        new.append(({(S[q,d],):1. for d in D},1.,1.))
        for C in Cs:
            M=var(0.,ub[F]*ub[C],X[F]*X[C],'M_%s'%names[C]); new.append(({pair(F,C):1.,(M,):-1.},0.,0.)); new.append(({**{pair(S[q,d],M):1. for d in D},(M,):-1.},0.,0.))
            for d in D: new.append(({pair(S[q,d],M):1.,pair(C,d):-1.},0.,0.)); cols['share*M']+=1
    if level>=2:
        amount={}                                              # rows  F*Cin = sum over inflows ;  F*Cout - F*Cin = load  ->  C_q*F = sum inflow amounts + load
        for q,(F,D,Cs) in enumerate(units):
            If=inb[F]
            for C in Cs:
                lk=[(r,a) for r,a,b in rows if a==b and pair(F,C) in r and len(r)==2 and all(len(m)==2 for m in r)]; r,a=lk[0]; sg=r[pair(F,C)]; oth=[m for m in r if m!=pair(F,C)][0]; load=a/sg; assert abs(r[oth]/sg+1)<1e-12
                mx=[r for r,a,b in rows if a==b==0 and oth in r and len(r)>2 and any(len(m)==1 for m in r)][0]; g=mx[oth]; amount[q,C]=(load,{m:-c/g for m,c in mx.items() if m!=oth})
            Z={}
            for i in If:
                for d in D: Z[i,d]=pair(i,S[q,d]); cols['z']+=1
                new.append(({**{Z[i,d]:1. for d in D},(i,):-1.},0.,0.))
            for d in D: new.append(({**{Z[i,d]:1. for i in If},(d,):-1.},0.,0.))
            zv={}
            for i in If:
                if any(len(m)==2 and i in m for C in Cs for m in amount[q,C][1]):
                    for d in D: zv[i,d]=var(0.,min(ub[i],ub[d]),X[i]*X[S[q,d]],'z_%s_%s'%(names[i],names[d])); new.append(({Z[i,d]:1.,(zv[i,d],):-1.},0.,0.))
            for C in Cs:
                load,am=amount[q,C]
                for d in D:
                    row={pair(C,d):-1.,(S[q,d],):load}
                    for m,c in am.items():
                        if len(m)==1: row[Z[m[0],d]]=row.get(Z[m[0],d],0)+c
                        else: i=m[0] if m[0] in If else m[1]; Cp=m[0]+m[1]-i; key=pair(Cp,zv[i,d]); row[key]=row.get(key,0)+c; cols['u']+=1
                    new.append((row,0.,0.))
                for m,c in am.items():
                    if len(m)==2: i=m[0] if m[0] in If else m[1]; Cp=m[0]+m[1]-i; new.append(({**{pair(Cp,zv[i,d]):1. for d in D},m:-1.},0.,0.))
    print('water units',len(units),'level',level,dict(cols)); return np.array(lb,float),np.array(ub,float),list(rows)+new,ob,np.array(X,float),len(lb),names
