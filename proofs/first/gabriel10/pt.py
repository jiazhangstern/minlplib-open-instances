"""pt.py FLOWS.npy...: complete the point of the original model, report value and violation, keep the best in best10.npy"""
from exact import *
b0=np.load('../gab/best10.npy') if os.path.exists('../gab/best10.npy') else None; best=objective(P,b0) if b0 is not None else 0
for fn in sys.argv[1:]:
    xs=np.load(fn)
    if len(xs)==0: continue
    V={j:xs[ix[j]] for j in keep} if len(xs)==len(ix) else {j:xs[j] for j in keep}
    for r in (lambda v:v,lambda v:round(v,9)):
        W_={j:r(float(v)) for j,v in V.items()}; x,bad=full(W_); o,vi=objective(P,x),violation(P,x); print(fn,'%.8f'%o,'violation %.1e'%vi)
        if vi<=1.2e-9 and o>best: best=o; np.save('../gab/best10.npy',x); print('   new best')
