"""heatexch_gen*: feasible points near the pole of the log-mean formula. MILP (linear rows) with margins, isothermal mixing, approach temperatures at the pole; every row then re-evaluated with 60 digits"""
from nl import *; import highspy,numpy as np,mpmath as mp,math
mp.mp.dps=60; nm=sys.argv[1]; TL=float(sys.argv[2]) if len(sys.argv)>2 else 1e8; P=read(nm); inf=highspy.kHighsInf; I=set(P.int)
def show(e):
    o=e[0]; return (o,)+tuple(show(a) if isinstance(a,(tuple,list)) else a for a in e[1:])
def vars_(e,S):
    if e[0]=='v': S.append(e[1]); return S
    for a in e[1:]:
        if isinstance(a,(tuple,list)): vars_(a,S)
    return S
def has(e,op): return e[0]==op or any(has(a,op) for a in e[1:] if isinstance(a,(tuple,list)))
lin=[k for k in range(P.m) if not P.con[k] or P.con[k][0]=='n']; nlr=[k for k in range(P.m) if k not in set(lin)]
logr=[k for k in nlr if has(P.con[k],'log')]; proc=[k for k in logr if len(set(vars_(P.con[k],[])))==2]; util=[k for k in logr if len(set(vars_(P.con[k],[])))==1]
def F(k,x): return -ev(P.con[k],x,P)      # L = F
def logarg(e):
    if e[0]=='log': return e[1]
    for a in e[1:]:
        if isinstance(a,(tuple,list)):
            r=logarg(a)
            if r is not None: return r
def pole(k):                                # single-variable rows: log argument is k*x, pole at 1/k
    v=vars_(P.con[k],[])[0]; x=[0.]*P.n; x[v]=1.; g=logarg(P.con[k]); c=ev(g,x,P); x[v]=2.; assert abs(ev(g,x,P)-2*c)<1e-15; return v,1/c
dts=set(); [dts.update(vars_(P.con[k],[])) for k in proc]; po={k:pole(k) for k in util}; print(nm,'process LMTD rows',len(proc),'utility rows',len(util),'poles',sorted(round(p,2) for _,p in po.values()))
lb=list(P.lb); 
for v in dts: lb[v]=max(lb[v],10.)+1e-3
def solve(mar):
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('mip_rel_gap',1e-9); h.setOptionValue('threads',2); h.setOptionValue('primal_feasibility_tolerance',1e-9); h.setOptionValue('mip_feasibility_tolerance',1e-9)
    for j in range(P.n): h.addVar(max(lb[j],-inf),min(P.ub[j],inf)); h.changeColCost(j,P.g.get(j,0.)); (j in I) and h.changeColIntegrality(j,highspy.HighsVarType.kInteger)
    for k in lin: ix=[j for j,c in P.J[k].items() if c]; h.addRow(max(P.cl[k],-inf),min(P.cu[k],inf),len(ix),np.array(ix,dtype=np.int32),np.array([P.J[k][j] for j in ix],float))
    # exchanger duty rows Q<=M*bin and area rows give the binary of each utility LMTD: L var -> area row -> Q var -> binary
    for k in util:
        Lv=[j for j in P.J[k] if P.J[k][j] and j not in vars_(P.con[k],[])][0]; ar=[r for r in nlr if Lv in vars_(P.con[r],[])][0]; Q=[v for v in vars_(P.con[ar],[]) if v!=Lv][0]
        b=[(j,r) for r in lin for j in P.J[r] if j in I and P.J[r].get(Q,0) and P.J[r][j]][0][0]; v,p=po[k]; h.addRow(p+mar-(p+mar-P.lb[v]),inf,2,np.array([v,b],dtype=np.int32),np.array([1.,-(p+mar-P.lb[v])]))
        U[k]=(v,p,Q,b)
    h.run(); return np.array(h.getSolution().col_value),h.getInfo().objective_function_value
U={}; x,val=solve(1e-2); c0=ev(P.obj,[0.]*P.n,P) if P.obj else 0.; print('MILP with pole margins %.9g'%(val+c0)); x=[float(t) for t in x]
for j in I: x[j]=float(round(x[j]))
np.save('runs/op/hxm_%s.npy'%nm,x); import pickle; pickle.dump((proc,util,U,logr,nlr,lin),open('runs/op/hxm_%s.pkl'%nm,'wb'))

if __name__=='__main__' and np.isfinite(val):
    xs=list(x); eta=lambda a:a*1e-6/TL*1.0      # L ~ a*(1e-6/eta)
    act={}
    # approach temperatures: chains share boundaries; set them from the coldest index upwards, each one a pole distance above the next
    pr=[]
    for k in proc:
        g=logarg(P.con[k]); num=vars_(g,[]); pr.append((k,num[0],num[1]))
    nxt={a:b for _,a,b in pr}
    def val_(v,memo={}):
        if v not in memo: memo[v]=mp.mpf(10) if v not in nxt else val_(nxt[v])+mp.mpf(1e-6)+mp.mpf(10)*mp.mpf(1e-6)/TL
        return memo[v]
    X=[mp.mpf(t) for t in xs]
    for v in dts: X[v]=val_(v)
    def E(e,x):
        o=e[0]
        if o=='n': return mp.mpf(float(e[1]))
        if o=='v': return x[e[1]]
        if o=='+': return mp.fsum(E(a,x) for a in e[1:])
        if o=='neg': return -E(e[1],x)
        if o=='-': return E(e[1],x)-E(e[2],x)
        if o=='*': return E(e[1],x)*E(e[2],x)
        if o=='/': return E(e[1],x)/E(e[2],x)
        if o=='^': return E(e[1],x)**E(e[2],x)
        if o=='log': return mp.log(E(e[1],x))
        raise ValueError(o)
    for k in util:
        v,p,Q,b=U[k]; g=logarg(P.con[k]); one=[mp.mpf(0)]*P.n; one[v]=mp.mpf(1); pk=1/E(g,one)
        X[v]=pk*(1+mp.mpf(1)/TL) if x[b]>.5 else mp.mpf(max(P.lb[v],10.))
    pickle.dump([mp.nstr(t,50) for t in X],open('runs/op/hxX_%s.pkl'%nm,'wb'))
