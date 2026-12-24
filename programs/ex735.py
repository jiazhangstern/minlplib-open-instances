"""ex7_3_5: x10 enters only through |x_i-c_i|<=w_i*x10, so if the model is infeasible for x10=T it is infeasible for every x10<=T.  Free: x0,x1,w=x2 (3-D), two equalities."""
from ivbb import *; from ledger import rec
P=read('ex7_3_5'); S=[solx(P,d) for d in readsol('ex7_3_5').values()]
for x in S: print('listed',objective(P,x),'viol %.1e'%violation(P,x),np.array(x)[[0,1,2]])
ub=min(objective(P,x) for x in S if violation(P,x)<=1e-9); rel=float(sys.argv[1]); thr=ub*(1-rel); lin=[k for k in range(P.m) if P.J[k].get(10)]; B={0:[-np.inf,np.inf],1:[-np.inf,np.inf]}
for k in lin:
    (j,c),=[(j,c) for j,c in P.J[k].items() if j!=10 and c]; w=P.J[k][10]; assert w<0 and np.isfinite(P.cu[k]) and not np.isfinite(P.cl[k]) and abs(c)==1 or print('row',k,P.J[k],P.cl[k],P.cu[k]); r=P.cu[k]-w*thr
    if c>0: B[j][1]=min(B[j][1],up(up(r/c)))
    else: B[j][0]=max(B[j][0],dn(dn(r/c)))
print('threshold',thr,'boxes',B,'x2',P.lb[2],P.ub[2]); P.lb=list(P.lb);P.ub=list(P.ub); P.lb[10]=P.ub[10]=thr; G=Prog(P,[0,1,2,10]); G.rest=[k for k in G.rest if k not in lin]
L=[(np.array([[B[0][0],B[1][0],P.lb[2]]]),np.array([[B[0][1],B[1][1],P.ub[2]]]))]; n=0; t0=time.time(); tl=float(sys.argv[2]); W0=(L[0][1]-L[0][0])[0]; pad=lambda a:np.concatenate([a,np.full((len(a),1),thr)],1)
while L and time.time()-t0<tl:
    l,h=L.pop()
    if len(l)>20000: L.append((l[20000:],h[20000:])); l,h=l[:20000],h[:20000]
    n+=len(l); c=(l+h)/2; rad=pad(up(np.maximum(h-c,c-l))); rad[:,3]=0; _,R=G.run(pad(l),pad(h)); _,Rc=G.run(pad(c),pad(c),False); k=np.ones(len(l),bool)
    for (r,a,b),(rc,_,_) in zip(R,Rc): p,q=tight(r,rc,rad); k&=~((q<a)|(p>b))
    l,h=l[k],h[k]
    if len(l):
        w=(h-l)/W0; i=w.argmax(1); r=np.arange(len(l)); m=(l[r,i]+h[r,i])/2; h1=h.copy();h1[r,i]=m; l2=l.copy();l2[r,i]=m; L.append((np.concatenate([l,l2]),np.concatenate([h1,h])))
        if w.max()<1e-12: print('stuck',l[0],h[0]); break
print('boxes',n,'infeasible at threshold:',not L,'%.0fs'%(time.time()-t0), '' if not L else (L[-1][0][0],L[-1][1][0]))
if not L: x=min((x for x in S if violation(P,x)<=1 ),key=lambda x:violation(P,x)); r=rec('ex7_3_5',thr,'rigorous','model proved infeasible with the objective variable fixed at the bound; 3-D interval branch and bound, %d boxes'%n); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','relgap','closed')})
