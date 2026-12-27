"""true compositions of a flow plan; limits at the deliveries"""
from show10 import *
q=np.array(g.comp); SW=swi(); Nm=names(); order=sorted(g.nodes,key=lambda r:root(r[0])[1]); LIM={}
for k in g.cb:
    r={j:v for j,v in P.J[k].items() if v}; c=[j for j in r if j in g.cloc][0]; b=[j for j in r if j!=c][0]; z,kq=g.cloc[c]; LIM.setdefault(b,[]).append((z,kq,r[c],P.cl[k]-r[b] if P.cl[k]>-1e19 else -9e9,P.cu[k]-r[b] if P.cu[k]<1e19 else 9e9))
def simulate(V):
    st={}; ns=len(q)
    for z,L,c0,It,up,init,C in order:
        A=np.zeros(ns)
        if init: A[g.ci[init]]+=c0
        for f,(k,v) in up.items():
            if k=='const': A[g.ci[v]]-=L[f]*V[f]
            else: A-=L[f]*V[f]*st[v]
        A=np.maximum(A,0); pv=prev[z]; st[z]=A/A.sum() if A.sum()>1e-9 else (st[pv] if pv is not None else np.eye(ns)[g.ci[init]])
    bad=[]
    for f in dl:
        if V[f]>1e-7:
            w=0
            for z,kq,a,lo,hi in LIM[SW[f]]: v=a*(st[z]@q[:,kq]); w=max(w,lo-v,v-hi)
            bad.append((Nm[f],round(float(V[f]),3),round(float(w),4)))
    return st,sorted(bad,key=lambda b:(b[0][0],b[0][1]))
if __name__=='__main__':
    for fn in sys.argv[1:]:
        xs=np.load(fn); V={j:xs[ix[j]] for j in keep} if len(xs)==len(ix) else xs; print(fn,simulate(V)[1])
