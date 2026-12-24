"""hxbuild.py N [TL]: full feasible point of heatexch_genN near the pole; all rows evaluated with 60 digits and in double precision"""
import sys,os; n=sys.argv[1]; nm='heatexch_gen'+n; TL_=float(sys.argv[2]) if len(sys.argv)>2 else 1e8; mar=float(os.environ.get('MAR','1e-4'))
sys.argv=['hxpt.py',nm,str(TL_)]
import hxpt as H; from hxpt import *
TL=TL_; mpf=mp.mpf
if n=='2': x=[float(t) for t in np.load('runs/op/hx2_bestm.npy')]
else: x=list(H.x)
for j in I: x[j]=float(round(x[j]))
# LP with the binaries fixed, margins on the process approach temperatures
h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',2); h.setOptionValue('primal_feasibility_tolerance',1e-10)
on={k:(x[H.U[k][2]]>1e-7) for k in util}; keep=(n=='2')
for j in range(P.n):
    l,u=max(P.lb[j],-inf),min(P.ub[j],inf)
    if j in I: l=u=x[j]
    if j in dts: l=max(l,10.)+mar
    h.addVar(l,u); h.changeColCost(j,P.g.get(j,0.))
for k in lin: ix=[j for j,c in P.J[k].items() if c]; h.addRow(max(P.cl[k],-inf),min(P.cu[k],inf),len(ix),np.array(ix,dtype=np.int32),np.array([P.J[k][j] for j in ix],float))
for k in util:
    v,p,Q,b=H.U[k]
    if not on[k]: h.changeColBounds(Q,0.,0.)
    elif n!='2' or x[v]>p+1e-3 or P.cn[k] in('e113','e118'): h.changeColBounds(v,p+1e-3,inf)
    else: h.changeColBounds(Q,x[Q],x[Q])
h.run(); x=[float(t) for t in h.getSolution().col_value]; print('LP',h.modelStatusToString(h.getModelStatus()))
X=[mpf(t) for t in x]; e6=mpf(1e-6)
nxt={}; 
for k in proc: a,b=vars_(logarg(P.con[k]),[]); nxt[a]=b
def dv(v): return mpf(10) if v not in nxt else (lambda w: w+e6+w*e6/TL)(dv(nxt[v]))
for v in dts: X[v]=dv(v)
for k in util:
    v,p,Q,b=H.U[k]; g=logarg(P.con[k]); one=[mpf(0)]*P.n; one[v]=mpf(1); pk=1/(mpf(float(g[1][1])) if g[1][0]=='n' else mpf(float(g[2][1]))); vm=[r for r in lin if P.J[r].get(v,0)][0]; o=[j for j,c in P.J[vm].items() if c and j!=v][0]
    ub=(mpf(P.cu[vm])-mpf(P.J[vm][o])*X[o])/mpf(P.J[vm][v]) if P.cu[vm]<1e29 else mpf('inf'); X[v]=pk*(1+e6/TL) if ub>pk*(1+e6) else (ub if on[k] else mpf(10))
def E(e,x):
    o=e[0]
    if o=='n': return mpf(float(e[1]))
    if o=='v': return x[e[1]]
    if o=='+': return mp.fsum(E(a,x) for a in e[1:])
    if o=='neg': return -E(e[1],x)
    if o=='-': return E(e[1],x)-E(e[2],x)
    if o=='*': return E(e[1],x)*E(e[2],x)
    if o=='/': return E(e[1],x)/E(e[2],x)
    if o=='^': return E(e[1],x)**E(e[2],x)
    if o=='log': return mp.log(E(e[1],x))
    raise ValueError(o)
def lv(k): return [j for j,c in P.J[k].items() if c]
for k in logr: l=[j for j in lv(k)][0]; X[l]=-E(P.con[k],X)/mpf(P.J[k][l])
Ls={lv(k)[0] for k in logr}; ar=[k for k in nlr if k not in logr and Ls&set(vars_(P.con[k],[]))]
for k in ar: a=lv(k)[0]; X[a]=-E(P.con[k],X)/mpf(P.J[k][a])
mix=[k for k in nlr if k not in logr and k not in ar and not has(P.con[k],'-') and len(vars_(P.con[k],[]))!=3]; split=[k for k in nlr if k not in logr and k not in ar and k not in mix]; print('rows: linear',len(lin),'log',len(logr),'area',len(ar),'mixing',len(mix),'split',len(split),'total',P.m)
byf={}
for k in split: vs=vars_(P.con[k],[]); byf[vs[0]]=(k,vs[1],vs[2],lv(k)[0])
for k in mix:
    vs=vars_(P.con[k],[]); To=lv(k)[0]; Fc=mpf(P.J[k][To]); fs=vs[0::2]; Ts=vs[1::2]; tot=mpf(0)
    for f,T in zip(fs,Ts): X[T]=X[To]
    kk,a,b,q=byf[fs[0]]; Tin=[v for v in (a,b) if v not in Ts][0]; dT=abs(X[Tin]-X[To]); 
    for f in fs: X[f]=X[byf[f][3]]/dT if dT>1e-7 else mpf(0)
    s_=mp.fsum(X[f] for f in fs); i=max(fs,key=lambda f:X[f]) if dT>1e-7 else fs[0]; X[i]+=Fc-s_
def viol(x,E_,cv):
    w=cv(0); wh=None
    for k in range(P.m):
        a=(E_(P.con[k],x) if P.con[k] else cv(0))+sum(cv(c)*x[j] for j,c in P.J[k].items()); 
        for d in ((cv(P.cl[k])-a) if P.cl[k]>-1e29 else cv(0),(a-cv(P.cu[k])) if P.cu[k]<1e29 else cv(0)):
            if d>w: w,wh=d,P.cn[k]
    for j in range(P.n):
        for d in ((cv(P.lb[j])-x[j]) if P.lb[j]>-1e29 else cv(0),(x[j]-cv(P.ub[j])) if P.ub[j]<1e29 else cv(0)):
            if d>w: w,wh=d,'bound x%d'%j
    return w,wh
ob=(E(P.obj,X) if P.obj else mpf(0))+mp.fsum(mpf(c)*X[j] for j,c in P.g.items()); w,wh=viol(X,E,mpf); print(nm,'TL %.0e'%TL,'objective %s'%mp.nstr(ob,14),'largest violation (60 digits) %s at %s'%(mp.nstr(w,3),wh),'integers',all(X[j]==int(X[j]) for j in I))
Y=[float(t) for t in X]
for k in logr: l=lv(k)[0]; Y[l]=-ev(P.con[k],Y,P)/P.J[k][l]
for k in ar: a=lv(k)[0]; Y[a]=-ev(P.con[k],Y,P)/P.J[k][a]
print('  double precision: objective',objective(P,Y),'violation',violation(P,Y),'largest LMTD %.3g'%max(Y[lv(k)[0]] for k in logr)); np.save('runs/op/hxpoint_%s.npy'%nm,np.array(Y)); json_=[mp.nstr(t,60) for t in X]; import json; json.dump(dict(name=nm,x=json_,names=P.vn),open('runs/op/hxpoint_%s.json'%nm,'w'))
