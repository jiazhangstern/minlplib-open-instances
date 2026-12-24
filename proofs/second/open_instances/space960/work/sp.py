import sys; sys.path[:0]=['work','.']
from show import *; import numpy as np
P=read('space960'); B=P.int; bi={j:i for i,j in enumerate(B)}; nE=len(B)
def lin(e,sg,acc):
    o=e[0]
    if o=='+': [lin(a,sg,acc) for a in e[1:]]
    elif o=='-': lin(e[1],sg,acc); lin(e[2],-sg,acc)
    elif o=='neg': lin(e[1],-sg,acc)
    elif o=='v': acc[e[1]]=acc.get(e[1],0)+sg
    elif o=='*' and e[1][0]=='n': lin(e[2],sg*float(e[1][1]),acc)
    else: raise ValueError(e)
ar={}      # area-type variable -> (element, factor)
rest=[]
for k in range(P.m):
    r={j:c for j,c in P.J[k].items() if c}
    if P.con[k] and P.con[k][0]!='n': continue
    ib=[j for j in r if j in bi]
    if len(r)==2 and len(ib)==1: j=[a for a in r if a not in bi][0]; assert P.cl[k]==P.cu[k]==0; ar[j]=(bi[ib[0]],-r[ib[0]]/r[j])
    else: rest.append(k)
fo={}      # force variable -> (element area var, elongation dict)
for k in range(P.m):
    if not(P.con[k] and P.con[k][0]!='n'): continue
    e=P.con[k]; sg=1
    if e[0]=='neg': e=e[1]; sg=-1
    assert e[0]=='*' and e[1][0]=='v' and P.cl[k]==P.cu[k]==0; a={}; lin(e[2],sg,a); r={j:c for j,c in P.J[k].items() if c}; assert len(r)==1; (fj,c),=r.items(); assert ar[e[1][1]]; fo[fj]=(e[1][1],{j:-v/c for j,v in a.items()})
eq=[];cap=[]
for k in rest:
    r={j:c for j,c in P.J[k].items() if c}
    if P.cl[k]==P.cu[k]: assert all(j in fo for j in r); eq.append((r,P.cl[k]))
    else: cap.append((r,P.cl[k],P.cu[k]))
print('area vars',len(ar),'factors',{round(v,6) for e,v in ar.values()},'force vars',len(fo),'eq',len(eq),'nonzero loads',{(round(c,6)) for r,c in eq},'cap',len(cap),{tuple(sorted(r.values()))+(l,u) for r,l,u in cap}); us=sorted({j for a,d in fo.values() for j in d}); ui={j:i for i,j in enumerate(us)}; print('u vars',len(us),{(P.lb[j],P.ub[j]) for j in us},'costs',{P.g[j] for j in B},'bounds',{(P.lb[j],P.ub[j]) for j in B}); print('bounds of area vars',{(P.lb[j],P.ub[j]) for j in ar},'force',{(P.lb[j],P.ub[j]) for j in fo})
W=np.zeros((nE,len(us))); Q=np.zeros((len(eq),nE)); ef={}
for f,(a,d) in fo.items():
    e=ar[a][0]; ef[f]=e
    for j,v in d.items(): W[e,ui[j]]+=v*ar[a][1]      # force = i_e * W[e] u
F=np.array([c for r,c in eq])
for k,(r,c) in enumerate(eq):
    for j,v in r.items(): Q[k,ef[j]]=v
capf={}
for r,l,u in cap:
    fj=[j for j in r if j in fo]; aj=[j for j in r if j in ar]; assert len(fj)==1 and len(aj)==1,r; e=ef[fj[0]]; assert ar[aj[0]][0]==e; capf.setdefault(e,set()).add((round(r[fj[0]],6),round(-r[aj[0]]*ar[aj[0]][1],6) if u==0 else ('low',round(r[aj[0]]*ar[aj[0]][1],6))))
print('cap patterns',{tuple(sorted(map(str,v))) for v in capf.values()},len(capf)); K=Q@(W); print('Q W shape',K.shape,'symmetric up to scaling?',np.abs(Q.T-W*(Q.T[abs(Q.T)>0][0]/W[abs(Q.T)>0][0])).max() if Q.T.shape==W.shape else None); np.savez('work/sp.npz',W=W,Q=Q,F=F)
X=[solx(P,d) for d in readsol(P.name).values()]; X.sort(key=lambda x:objective(P,x)); print([ (objective(P,x),violation(P,x)) for x in X]); a=np.array([round(X[0][j]) for j in B]); np.save('work/sp_a0.npy',a); print(np.bincount(a)); u=np.linalg.solve(Q@(a[:,None]*W),F); w=W@u; print('max |stress|',abs(w).max(),'share near max',(abs(w)>.9*abs(w).max()).sum(),'nonzero loads',(F!=0).sum(),F[F!=0][:5])
