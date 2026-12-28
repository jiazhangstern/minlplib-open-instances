"""checkplans.py PLANS.npz...: every plan against the original model with violation() (all rows and bounds of the .nl file, qualities from the simulation)"""
from gbm import *
for f in sys.argv[1:]:
    D=np.load(f); w=[]
    for x in D['plans']: y,_=full({j:float(v) for j,v in zip(keep,x)}); w.append(float(violation(P,y)))
    print(f,len(w),'plans, largest violation %.1e'%max(w),'above 1e-6:',sum(v>1e-6 for v in w),flush=True)
