"""infeas1 reduced to its 64 prices: every other variable follows by substitution"""
from wno import *; import casadi as ca
P=read('infeas1'); X=np.array(max([solx(P,z) for z in readsol('infeas1').values()],key=lambda x:objective(P,x)),float); NP_=64
p=ca.SX.sym('p',NP_); val={j:p[j] for j in range(NP_)}
def cv(e):
    o=e[0]
    if o=='n': return float(e[1])
    if o=='v': return val[e[1]]
    a=[cv(b) for b in e[1:]]
    if o=='+': return sum(a)
    if o=='-': return a[0]-a[1]
    if o=='neg': return -a[0]
    if o=='*':
        r=a[0]
        for b in a[1:]: r=r*b
        return r
    if o=='/': return a[0]/a[1]
    if o=='^': return a[0]**a[1]
    return {'exp':ca.exp,'log':ca.log}[o](a[0])
def nlv(t,o):
    if t[0]=='v': o.add(t[1])
    elif t[0]!='n': [nlv(q,o) for q in t[1:]]
    return o
NLV=[nlv(P.con[k],set()) if P.con[k] else set() for k in range(P.m)]; todo=[k for k in range(P.m) if P.cl[k]==P.cu[k]]; used=[]; left=[]
def exps(t):   # x_v sitting inside a single log: log(c+x_v)
    return t[0]=='log'
while todo:
    rest=[]; prog=False
    for k in todo:
        un=[j for j in set(j for j,c in P.J[k].items() if c)|NLV[k] if j not in val]
        if len(un)==1:
            j=un[0]; c=float(P.J[k].get(j,0)); lin=sum(float(a)*val[i] for i,a in P.J[k].items() if a and i!=j)
            if j not in NLV[k]: val[j]=(P.cl[k]-lin-(cv(P.con[k]) if P.con[k] else 0))/c
            elif P.con[k][0]=='log' and not c: q=P.con[k][1]; assert q[0]=='+' and len(q)==3 and q[2]==('v',j),q; val[j]=ca.exp(P.cl[k]-lin)-float(q[1][1])
            else: rest.append(k); continue
            used.append(k); prog=True
        else: rest.append(k)
    todo=rest
    if not prog: break
eqp=[k for k in todo if all(j<NP_ for j in P.J[k]) or not NLV[k]]
if __name__=='__main__':
    print('defined',len(val)-NP_,'of',P.n-NP_,'equality rows left',len(todo),[(k,{j:float(c) for j,c in P.J[k].items() if c}) for k in todo[:3]]); f=cv(P.obj)+sum(float(c)*val[j] for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c); H,gr=ca.hessian(f,p); F=ca.Function('F',[p],[f,gr,H]); print('objective through prices',float(F(X[:64])[0]),objective(P,X))
    lb=np.array(P.lb[:64],float); ub=np.array(P.ub[:64],float); other=[]
    for k in range(P.m):
        if k in used: continue
        js=[(j,float(c)) for j,c in P.J[k].items() if c]
        if len(js)==1 and not NLV[k] and js[0][0]<64:
            j,c=js[0]; a,b=(P.cl[k]/c if P.cl[k]>-1e19 else -1e30),(P.cu[k]/c if P.cu[k]<1e19 else 1e30); 
            if c<0: a,b=(P.cu[k]/c if P.cu[k]<1e19 else -1e30),(P.cl[k]/c if P.cl[k]>-1e19 else 1e30)
            lb[j]=max(lb[j],a); ub[j]=min(ub[j],b)
        elif P.cl[k]!=P.cu[k]: other.append(k)
    print('price widths relative',np.round((ub-lb)/X[:64],3)[:20],'other inequality rows',len(other),[({j:round(float(c),3) for j,c in list(P.J[k].items())[:6] if c},P.cl[k],P.cu[k]) for k in other[::40]][:5])
    A=np.zeros((len(todo),64)); 
    for i,k in enumerate(todo): 
        for j,c in P.J[k].items():
            if c and j<64: A[i,j]=float(c)
    u,sv,vt=np.linalg.svd(A) if len(todo) else (0,np.zeros(0),np.eye(64)); N=vt[(sv>1e-9).sum():].T; print('free directions',N.shape[1]); rng=np.random.default_rng(0); ev=[]
    for q in range(300): x=lb+(ub-lb)*rng.random(64); hh=np.array(F(x)[2]); ev.append(np.linalg.eigvalsh(N.T@hh@N)[-1])
    print('largest Hessian eigenvalue over random price boxes: max %.3g median %.3g min %.3g'%(max(ev),np.median(ev),min(ev)),'at the listed point',np.linalg.eigvalsh(N.T@np.array(F(X[:64])[2])@N)[[0,-1]])
