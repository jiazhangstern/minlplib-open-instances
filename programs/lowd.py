"""usage: lowd.py tl releps name[:i,j,k] ...   generic low-dimensional proof; free inputs given or guessed (variables with finite boxes that let every equality be solved forward)"""
from ivbb import *; from ledger import rec; from scipy.optimize import minimize; import itertools
def guess(P):
    fin=[j for j in range(P.n) if P.lb[j]>-1e30 and P.ub[j]<1e30 and P.lb[j]<P.ub[j]]; d=P.n-sum(P.cl[k]==P.cu[k] for k in range(P.m))
    if len(fin)==d: return fin
    for c in itertools.islice(itertools.combinations(fin,d),3000):
        if not Prog(P,c).un: return list(c)
def polish(P,G,F,x,lo,hi):
    pen=lambda v:0 if v<=0 else 1e6*v
    def f(x): y=point(P,G,np.clip(x,lo,hi)); return objective(P,y)+pen(violation(P,y)-1e-12)
    for _ in range(4):
        r=minimize(f,x,method='Nelder-Mead',options=dict(xatol=1e-12,fatol=1e-15,maxiter=800,initial_simplex=np.array([x]+[np.clip(x+e*(np.array(hi)-lo)*1e-4,lo,hi) for e in np.eye(len(x))]))); x=np.clip(r.x,lo,hi) if r.fun<=f(x) else x
    return x
if __name__=='__main__':
    tl,re_=float(sys.argv[1]),float(sys.argv[2])
    for a in sys.argv[3:]:
        nm,_,q=a.partition(':'); P=read(nm); F=[int(i) for i in q.split(',')] if q else guess(P)
        if not F: print(nm,'no free set'); continue
        G=Prog(P,F); print(nm,'free',F,'undefined',G.un[:5],'rest',len(G.rest),'bounded defs',len(G.bd))
        if G.un: continue
        lo=[float(P.lb[j]) for j in F];hi=[float(P.ub[j]) for j in F]; C=[]
        for f_,d in readsol(nm).items(): x=np.array(solx(P,d)); y=point(P,G,x[F]); C.append((objective(P,y),violation(P,y),tuple(x[F]))); print('  listed point obj %.12g viol %.1e | re-evaluated obj %.12g viol %.1e'%(objective(P,x),violation(P,x),*C[-1][:2]))
        x=polish(P,G,F,np.array(min(C)[2]),lo,hi); y=point(P,G,x); ub=objective(P,y); v=violation(P,y); print('  my point obj %.14g viol %.1e'%(ub,v),x)
        if v>1e-9: ub=max(ub,min(C)[0])
        t=time.time(); b,n,s=solve(G,lo,hi,ub,re_*abs(ub),tl); print('  bound',b,'boxes',n,s,'%.0fs'%(time.time()-t),flush=True)
        if b is not None: r=rec(nm,b,'rigorous','interval branch and bound on %d free inputs, %d boxes, outward rounding'%(len(F),n),x=list(y)); print('  ',{k:r[k] for k in ('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')},flush=True)
