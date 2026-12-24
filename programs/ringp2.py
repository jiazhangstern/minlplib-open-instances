"""ring packing: assignment MILP over the model's own linear rows + valid packing conditions
   (two circles a,b fit in a circle R only if a+b<=R; area: sum r^2<=R^2; three circles: triangle test).  Upper bound for a max / lower for min."""
import sys,math,itertools,re; from show import *; from ledger import rec; import numpy as np, highspy
def nz(r): return {j:c for j,c in r.items() if c}
for nm in sys.argv[1:]:
    P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); g={j:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; n=min(P.int)//2; r=np.array([P.lb[2*i] for i in range(n)]); I=list(P.int); W=P.lb[0]+P.ub[0]; assert P.sense=='min'
    S=[nz(P.J[k]) for k in range(P.m) if (not P.con[k] or P.con[k][0]=='n') and P.cu[k]==1 and all(c==1 for c in nz(P.J[k]).values())]; S=sorted([q for q in S if min(q)<max(P.int)+1],key=min); S=[q for q in S if len(q)>=1]; assert len(S)==n and sum(map(len,S))==len(I),(len(S),n); own={j:i for i,q in enumerate(S) for j in q}
    host={}
    for k in range(P.m):
        if P.con[k] and P.con[k][0]!='n' and P.cl[k]==-np.inf:
            (b,M),=nz(P.J[k]).items(); v=sorted({int(a)//2 for a in re.findall(r'x(\d+)',s(P.con[k]))}); i=own[b]; j=[a for a in v if a!=i][0]; host[b]=(j,math.sqrt(P.cu[k]-M)+r[i])
    # identify which option pairs share a place: a separation row  d^2 >= D(b+b'-1)
    share={}
    for k in range(P.m):
        if P.con[k] and P.con[k][0]!='n' and P.cu[k]==np.inf:
            q=nz(P.J[k]); assert len(q)==2; a,b=q; D=-q[a]; assert abs(P.cl[k]+D)<1e-9 and abs(math.sqrt(D)-r[own[a]]-r[own[b]])<1e-6,(D,r[own[a]],r[own[b]]); share[a,b]=share[b,a]=1
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('mip_rel_gap',0.); H.setOptionValue('threads',3); inf=highspy.kHighsInf; idx={j:t for t,j in enumerate(I)}
    for j in I: H.addVar(0,1); H.changeColCost(idx[j],g.get(j,0.)); H.changeColIntegrality(idx[j],highspy.HighsVarType.kInteger)
    def row(q,l,u): H.addRow(max(l,-inf),min(u,inf),len(q),np.array([idx[j] for j in q],dtype=np.int32),np.array(list(q.values()),float))
    nl=0
    for k in range(P.m):
        q=nz(P.J[k])
        if (not P.con[k] or P.con[k][0]=='n') and all(j in idx for j in q): row(q,P.cl[k],P.cu[k]); nl+=1
    # same host -> list of options
    hs={}; [hs.setdefault(h,[]).append(b) for b,(h,R) in host.items()]; conf=0
    for h,bs in hs.items():
        R=host[bs[0]][1]; assert all(abs(host[b][1]-R)<1e-6 for b in bs); assert all((a,b) in share for a in bs for b in bs if own[a]!=own[b])
        for a,b in itertools.combinations(bs,2):
            if own[a]!=own[b] and r[own[a]]+r[own[b]]>R+1e-6: row({a:1.,b:1.},-inf,1); conf+=1
        row({b:r[own[b]]**2 for b in bs},-inf,R*R*(1+1e-9))
        for rho in sorted(set(r.round(9))):              # three circles of radius >= rho need R>=(1+2/sqrt3) rho
            if (1+2/math.sqrt(3))*rho>R+1e-6:
                q={b:1. for b in bs if r[own[b]]>=rho-1e-9}
                if len(q)>2: row(q,-inf,2)
    H.run(); v=H.getInfo().objective_function_value; z=np.array(H.getSolution().col_value); print('==',nm,'rings',n,'containers',len([j for j in S[0] if j not in host]),'conflicts',conf,'linear rows',nl,'MILP bound',v,'listed',objective(P,X),'viol',violation(P,X),flush=True)
    pat={}
    for j in I:
        if z[idx[j]]>.5: pat.setdefault(('in',round(r[host[j][0]],3),host[j][0],'R=%.3f'%host[j][1]) if j in host else 'direct',[]).append(round(float(r[own[j]]),3))
    for k,vv in pat.items(): print('   ',k,vv)
    if v>=objective(P,X)-1e-6: rr=rec(nm,float(min(v,objective(P,X))),'exact','assignment MILP with the two-circle rule a+b<=R the three-circle rule R>=(1+2/sqrt3)r and the area rule inside each host ring',x=list(X)); print({k:rr[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
