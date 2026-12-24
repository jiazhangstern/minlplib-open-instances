from ivbb import *; from ledger import rec; from scipy.optimize import minimize
FREE={'ann_fermentation_tanh':[2,4,5],'ann_peaks_tanh':[47,48],'ann_compressor_tanh':[40]}
for nm in sys.argv[2:]:
    P=read(nm); G=Prog(P,FREE[nm]); print(nm,'defined',len(G.defs),'undefined',G.un[:5],'rest rows',len(G.rest),'bounded defs',len(G.bd)); assert not G.un
    lo=[P.lb[j] for j in FREE[nm]];hi=[P.ub[j] for j in FREE[nm]]
    def f(x): return objective(P,point(P,G,np.clip(x,lo,hi)))
    best=None
    for f_,d in readsol(nm).items(): x=np.array(solx(P,d)); best=min(best or (1e99,None),(f(x[FREE[nm]]),tuple(x[FREE[nm]]))); print('  listed point',objective(P,x),'viol %.1e'%violation(P,x),'re-evaluated',best[0])
    x=np.array(best[1])
    if not G.rest and not G.bd:
        for _ in range(3): r=minimize(f,x,method='Nelder-Mead',options=dict(xatol=1e-11,fatol=1e-13,maxiter=600)); x=np.clip(r.x,lo,hi) if r.fun<=f(x) else x
    y=point(P,G,x); print('  my point',objective(P,y),'viol %.1e'%violation(P,y),x); ub=objective(P,y); e=2e-5*abs(ub); t=time.time(); b,n,s=solve(G,lo,hi,ub,e,float(sys.argv[1])); print('  bound',b,'nodes',n,s,'%.0fs'%(time.time()-t))
    if b is not None: r=rec(nm,b,'rigorous','interval branch and bound on the %d network inputs, %d boxes, outward rounding'%(len(lo),n),x=list(y)); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
