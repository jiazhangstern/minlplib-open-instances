"""finish the convex-Lagrangian bound: finite ranges for the directions without a bound, by interval propagation through all rows (linear terms and nonlinear parts)"""
from kktcert import *; nm=sys.argv[1]; P=read(nm); Z=np.load('runs/kktcert_%s.npz'%nm); d=Z['d']; inf=Z['inf']; y=Z['y']; lb=np.array(P.lb,float); ub=np.array(P.ub,float); lb[lb<-1e19]=-np.inf; ub[ub>1e19]=np.inf; I=np.inf
def mul(a,b,c,e):
    q=[0. if (u==0 or v==0) else u*v for u in(a,b) for v in(c,e)]; return min(q),max(q)
def powi(a,b,p):
    a=max(a,0.)
    f=lambda u: (0. if p>0 else I) if u==0 else (I if p>0 else 0.) if u==I else u**p
    return (f(a),f(b)) if p>0 else (f(b),f(a))
def rg(t):
    o=t[0]
    if o=='n': return float(t[1]),float(t[1])
    if o=='v': return lb[t[1]],ub[t[1]]
    a=[rg(b) for b in t[1:]]
    if o=='+': return sum(q[0] for q in a),sum(q[1] for q in a)
    if o=='-': return a[0][0]-a[1][1],a[0][1]-a[1][0]
    if o=='neg': return -a[0][1],-a[0][0]
    if o=='*':
        r=a[0]
        for q in a[1:]: r=mul(*r,*q)
        return r
    if o=='^': return powi(*a[0],a[1][0]) if a[0][0]>=0 else (-I,I)
    if o=='log': u,v=a[0]; return (-I if u<=0 else np.log(u)),(I if v==I else np.log(v) if v>0 else -I)
    return -I,I
con=[(k,[(j,float(c)) for j,c in P.J[k].items() if c]) for k in range(P.m)]
for it in range(60):
    old=(np.isinf(lb).sum()+np.isinf(ub).sum(),np.where(np.isinf(ub),0,ub).sum())
    for k,L in con:
        nl=rg(P.con[k]) if P.con[k] and P.con[k][0]!='n' else ((float(P.con[k][1]),)*2 if P.con[k] else (0.,0.)); lo=[(c*lb[j] if c>0 else c*ub[j]) if c else 0 for j,c in L]; hi=[(c*ub[j] if c>0 else c*lb[j]) for j,c in L]; cl=P.cl[k] if P.cl[k]>-1e19 else -I; cu=P.cu[k] if P.cu[k]<1e19 else I
        nlo=sum(np.isinf(v) for v in lo)+np.isinf(nl[0]); nhi=sum(np.isinf(v) for v in hi)+np.isinf(nl[1]); slo=sum(v for v in lo if not np.isinf(v))+(nl[0] if not np.isinf(nl[0]) else 0); shi=sum(v for v in hi if not np.isinf(v))+(nl[1] if not np.isinf(nl[1]) else 0)
        for (j,c),a,b in zip(L,lo,hi):
            # c x_j <= cu - (others min);  c x_j >= cl - (others max)
            if cu<I and (nlo==0 or (nlo==1 and np.isinf(a))): v=cu-(slo-(0 if np.isinf(a) else a)); w=v/c; w=w+1e-7*(1+abs(w)) if c>0 else w-1e-7*(1+abs(w)); 
            else: v=None
            if v is not None:
                if c>0: ub[j]=min(ub[j],w)
                else: lb[j]=max(lb[j],w)
            if cl>-I and (nhi==0 or (nhi==1 and np.isinf(b))):
                v=cl-(shi-(0 if np.isinf(b) else b)); w=v/c
                if c>0: lb[j]=max(lb[j],w-1e-7*(1+abs(w)))
                else: ub[j]=min(ub[j],w+1e-7*(1+abs(w)))
    if (np.isinf(lb).sum()+np.isinf(ub).sum(),np.where(np.isinf(ub),0,ub).sum())==old: break
extra=0.; left=[]
for j in inf:
    b=lb[j] if d[j]>0 else ub[j]
    if np.isinf(b): left.append(P.vn[j]); continue
    extra+=min(0,d[j]*(b-y[j]))
print(nm,'rounds',it+1,'needed bounds still infinite',len(left),left[:8],'cost of the finite ones %.3e'%extra,'largest finite range used %.3g'%max([abs(lb[j] if d[j]>0 else ub[j]) for j in inf if np.isfinite(lb[j] if d[j]>0 else ub[j])],default=0),'bound',float(Z['tot'])+extra); print('listed point inside the ranges',bool(((y>=lb-1e-6*(1+abs(y)))&(y<=ub+1e-6*(1+abs(y)))).all()),'max slope on the rest %.2e'%max([abs(d[P.vn.index(q)]) for q in left],default=0))
if left:
    q=[P.vn.index(v) for v in left[:3]]
    for j in q: print(P.vn[j],y[j],P.lb[j],P.ub[j],[(k,str({P.vn[i]:round(float(c),4) for i,c in list(P.J[k].items())[:6] if c}),P.cl[k],P.cu[k]) for k in range(P.m) if P.J[k].get(j)][:3])
if left and len(sys.argv)>2:
    import highspy
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('time_limit',1e4); hi_=highspy.kHighsInf
    for j in range(P.n): h.addVar(max(lb[j],-hi_),min(ub[j],hi_))
    for k,L in con:
        nl=rg(P.con[k]) if P.con[k] and P.con[k][0]!='n' else ((float(P.con[k][1]),)*2 if P.con[k] else (0.,0.)); lo_=P.cl[k]-nl[1] if P.cl[k]>-1e19 else -I; up_=P.cu[k]-nl[0] if P.cu[k]<1e19 else I
        if L and (np.isfinite(lo_) or np.isfinite(up_)): h.addRow(max(lo_,-hi_),min(up_,hi_),len(L),np.array([j for j,_ in L],dtype=np.int32),np.array([c for _,c in L]))
    tot=float(Z['tot'])+extra; mxr=0; bad=[]
    for v in left:
        j=P.vn.index(v); h.changeObjectiveSense(highspy.ObjSense.kMinimize if d[j]>0 else highspy.ObjSense.kMaximize); h.changeColCost(j,1.); h.run(); st=h.getModelStatus(); val=h.getInfo().objective_function_value; h.changeColCost(j,0.)
        if st!=highspy.HighsModelStatus.kOptimal: bad.append((v,str(st))); continue
        mxr=max(mxr,abs(val)); tot+=min(0,d[j]*(val-y[j]))*1.001
    print(nm,'ranges by linear programs',len(left)-len(bad),'largest %.3g'%mxr,'unresolved',bad[:4],'FINAL BOUND',tot)
