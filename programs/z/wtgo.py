"""python wtgo.py name seconds workers [resume] : range tightening for the tracer form under cost <= UB(1-1e-4); every new range is re-derived from the LP multipliers (safe bound)"""
from wtg import *; import multiprocessing as mp, pickle, os
NT={}
def net(nm):
    if nm not in NT: NT[nm]=Net(nm)
    return NT[nm]
CAP=1000.
def safe(m,A,c,h):
    """lower bound of min c.x from the row multipliers, valid for any multipliers"""
    y=np.array(h.getSolution().row_dual); lo=np.array([r[1] for r in m.R]); hi=np.array([r[2] for r in m.R]); y=np.where((y>0)&(lo<=-INF),0,y); y=np.where((y<0)&(hi>=INF),0,y); r=c-A.T@y; l,u=np.array(m.lo),np.array(m.hi)
    b=np.where(y>0,y*np.where(lo<=-INF,0,lo),y*np.where(hi>=INF,0,hi)).sum(); bad=(np.abs(r)>0)&(((r>0)&(l<=-INF))|((r<0)&(u>=INF))); 
    if bad.any(): 
        r2=np.where(bad,r,0); u=np.where(u>=INF,2e7,u); l=np.where(l<=-INF,-2e7,l)            # every carried mass is below 2e7 (flow<=1000, concentration below 2e4)
    return b+np.where(r>0,r*l,r*u).sum()
def mat(m):
    I=[];J=[];V=[]
    for i,(d,_,_) in enumerate(m.R): I+=[i]*len(d);J+=list(d);V+=list(d.values())
    return sp.csr_matrix((V,(I,J)),shape=(len(m.R),len(m.lo)))
def hull(nm,N):
    """ranges proved by the earlier product-form search (qbb.py, same cost limit, flows starting from the model's own 100000): hull of its open boxes"""
    H,done,nd=pickle.load(open('runs/qbb_%s.pkl'%nm,'rb')); l=np.min([h[2][:N.P.n] for h in H],0); u=np.max([h[3][:N.P.n] for h in H],0); assert max(u[x] for x in N.org)<CAP; box={}
    for (o,d),xs in N.arc.items():
        l_=N.D.index(d); k=('F',o[1],l_) if o[0]=='u' else ('f',o[1]+(N.nf if o[0]=='q' else 0),l_); box[k]=(max(0,sum(l[x] for x in xs)-1e-6),sum(u[x] for x in xs)+1e-6)
    for x,(j,k) in N.cout.items(): box['C',j,k]=(max(0,l[x]*(1-1e-9)-1e-6),u[x]*(1+1e-9)+1e-6)
    return box
def work(a):
    nm,box,names=a; N_=net(nm); T_=N_.UB*(1-1e-4); m=build(N_,True,box=box,cap=CAP); m.row({i:c for i,c in enumerate(m.c) if c},-INF,T_); A=mat(m); h=m.lp(); n=len(m.lo); c0=np.zeros(n); h.changeColsCost(n,np.arange(n,dtype=np.int32),c0); out={}; h.setOptionValue('time_limit',1e9)
    for k in names:
        i=m.n[k]; lo,hi=m.lo[i],m.hi[i]
        if hi-lo<1e-6*(1+abs(hi)): continue
        for sg in (1,-1):
            c=c0.copy(); c[i]=sg; h.changeColCost(i,float(sg)); h.run(); st=h.modelStatusToString(h.getModelStatus())
            if st=='Infeasible': return 'INF'
            if st=='Optimal':
                b=safe(m,A,c,h); mg=1e-7*(1+abs(b))
                if sg>0: lo=max(lo,b-mg)
                else: hi=min(hi,-b+mg)
            else: h.clearSolver()
        h.changeColCost(i,0.); out[k]=(min(lo,hi),max(lo,hi))
    return out
def start(nm):
    """ranges proved earlier for the same cost limit, if any; else only the limits in the model file"""
    f='runs/w2/wtg_%s_box.pkl'%nm; return pickle.load(open(f,'rb')) if os.path.exists(f) else {}
