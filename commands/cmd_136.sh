# recorded: tln12
cd . && cat > tln.py <<'EOF'
"""tln12: patterns n (<=5 items, width 2000..2100), multiplicity m, cost sum m + 0.1*j for the j-th used pattern.  Cost M + 0.05k(k+1) with M rolls and k distinct patterns.
For each M with total width slack, all usable patterns are enumerated; HiGHS minimises the number of distinct patterns."""
import sys,itertools,math,time,numpy as np,highspy; from nl import *; from ledger import rec
P=read('tln12'); lin_=lambda k:{j:c for j,c in P.J[k].items() if c}; w=[lin_(12)[12+12*i] for i in range(12)]; d=[-P.cu[i] for i in range(12)]
# structure checks
from show import full_poly
for i in range(12): assert full_poly(P,i)=={**{(j,12+12*i+j):-1. for j in range(12)}} or {tuple(sorted(k)):v for k,v in full_poly(P,i).items() if v}=={(j,12+12*i+j):-1. for j in range(12)},i
for j in range(12):
    assert lin_(12+j)=={12+12*i+j:w[i] for i in range(12)} and P.cu[12+j]==2100 and lin_(24+j)=={12+12*i+j:-w[i] for i in range(12)} and P.cu[24+j]==-2000 and lin_(36+j)=={12+12*i+j:1. for i in range(12)} and P.cu[36+j]==5
    assert lin_(48+j)=={j:-1.,156+j:1.} and P.cu[48+j]==0 and lin_(60+j)=={j:1.,156+j:-48.} and P.cu[60+j]==0
g={j:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; assert all(g[j]==1 for j in range(12)) and all(abs(g[156+j]-.1*(j+1))<1e-12 for j in range(12)) and len(g)==24
tot=sum(a*b for a,b in zip(w,d)); print('demand',d,'width',w,'total width',tot,'min rolls',math.ceil(tot/2100),flush=True)
pat=[]
def go(i,n,c,W):
    if i==12:
        if 2000<=W<=2100: pat.append(tuple(n))
        return
    for a in range(0,5-c+1):
        if W+a*w[i]>2100: break
        go(i+1,n+[a],c+a,W+a*w[i])
go(0,[],0,0); print('patterns',len(pat),flush=True); N=np.array(pat); wid=N@np.array(w)
def solve(M,kmax,TL,thr):
    S=2100*M-tot; assert S>=0                    # total waste incl. overproduction
    ov=[int(S//w[i]) for i in range(12)]; U=[]; keep=[]
    for p in range(len(pat)):
        u=min((int(d[i])+ov[i])//N[p,i] for i in range(12) if N[p,i]); t=2100-wid[p]; u=min(u,int(S//t)) if t>0 else u; u=min(u,M,48)
        if u>=1: keep.append(p); U.append(int(u))
    H=highspy.Highs(); H.setOptionValue('output_flag',True); H.setOptionValue('log_to_console',False); H.setOptionValue('log_file','runs/tln_%d.hlog'%M); H.setOptionValue('time_limit',float(TL)); H.setOptionValue('threads',thr); inf=highspy.kHighsInf; n=len(keep)
    for q in range(n): H.addCol(0.,0.,float(U[q]),0,[],[]); 
    for q in range(n): H.addCol(1.,0.,1.,0,[],[])
    for q in range(2*n): H.changeColIntegrality(q,highspy.HighsVarType.kInteger)
    row=lambda lo,up,R:H.addRow(float(lo),float(up),len(R),list(R),[float(v) for v in R.values()])
    row(M,M,{q:1 for q in range(n)}); row(-inf,S,{q:2100-wid[keep[q]] for q in range(n) if 2100-wid[keep[q]]>0}); row(0,kmax,{n+q:1 for q in range(n)})
    for i in range(12):
        R={q:int(N[keep[q],i]) for q in range(n) if N[keep[q],i]}; row(d[i],d[i]+ov[i],R)
        row(d[i],inf,{n+q:min(a*U[q],int(d[i])) for q,a in R.items()})             # cover form
    for q in range(n): row(-inf,0,{q:1,n+q:-U[q]}); row(0,inf,{q:1,n+q:-1})
    t0=time.time(); H.run(); st=H.modelStatusToString(H.getModelStatus()); inf_=H.getInfo(); print('M',M,'slack',S,'usable patterns',n,'need <=',kmax,'->',st,'bound',inf_.mip_dual_bound,'obj',inf_.objective_function_value,'nodes',inf_.mip_node_count,'%.0fs'%(time.time()-t0),flush=True); return st
if __name__=='__main__':
    ub=min(objective(P,solx(P,q)) for q in readsol('tln12').values()); print('listed',ub); TL=float(sys.argv[1]); thr=int(sys.argv[2]); res={}
    for M in sorted(range(math.ceil(tot/2100),91),reverse=True):
        k=max([k for k in range(0,13) if round(M+.05*k*(k+1),6)<ub-.05],default=0)
        if k<3: print('M',M,'k<=',k,'impossible: 12 item types need >=3 patterns of <=5 items'); res[M]='Infeasible'; continue
        res[M]=solve(M,k,TL,thr)
    print(res)
    if all(v=='Infeasible' for v in res.values()): X=min([solx(P,q) for q in readsol('tln12').values()],key=lambda x:objective(P,x)); r=rec('tln12',float(ub),'numeric','pattern enumeration; for every roll count M the MILP over all usable patterns with too few distinct patterns is infeasible (HiGHS)',x=list(map(float,np.round(X)))); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
perl -e 'alarm 100; exec @ARGV' .venv/bin/python tln.py 40 4 2>&1 | cut -c1-260; pkill -f "coneoa2.py topopt-zhou"; uptime | sed 's/.*load/load/'
