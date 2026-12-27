"""points10.py MPS POINT.npy ... : the known feasible points, written in the columns of the relaxation, satisfy all its rows (largest violation), with the same objective value"""
import sys; sys.path[:0]=['.','../..']
from gabm import *; from dual import arrays; import highspy
g=G('gabriel10'); P=g.P; h=highspy.Highs(); h.setOptionValue('output_flag',False); h.readModel(sys.argv[1]); A,c,off,lo,hi,l,u,sg,nm=arrays(h); q=np.array(g.comp); ns=len(q)
X=[('listed',solx(P,d)) for d in readsol('gabriel10').values()]+[(f,np.load(f)) for f in sys.argv[2:]]
for lab,x in X:
    st={}; todo=list(g.nodes); x=x.copy()
    if violation(P,x)>1e-6: print(lab,'not feasible, left out'); continue
    while todo:
        for r in list(todo):
            z,L,c0,It,up,init,C=r; need={v for f,(k,v) in up.items() if k=='node'}
            if not need<=set(st): continue
            B=np.zeros(ns)
            if init: B[g.ci[init]]+=c0
            for f,(k,v) in up.items():
                if k=='const': B[g.ci[v]]-=L[f]*x[f]
                else: B-=L[f]*x[f]*st[v]
            B=np.maximum(B,0); st[z]=B/B.sum() if B.sum()>1e-9 else np.eye(ns)[0]; todo.remove(r)
    on={j:x[j] for j in range(P.n)}
    for k in g.rest:                      # a switch whose flow is zero is turned off (step 3 of the README)
        r={j:v for j,v in P.J[k].items() if v}; b=[j for j in r if j in g.B]; f=[j for j in r if j not in g.B]
        if len(b)==1 and len(f)==1 and P.cu[k]==0 and r[f[0]]>0 and x[f[0]]<=1e-9: on[b[0]]=0.
    v=np.zeros(len(nm))
    for i,n in enumerate(nm):
        if n[0]=='v': v[i]=on[int(n[1:])]
        elif n[0]=='p': z,i_=map(int,n[1:].split('_')); v[i]=st[z][i_]
        else: f,z,i_=map(int,n[1:].split('_')); v[i]=st[z][i_]*x[f]
    s=A@v; print(lab,'value',round(objective(P,x),6),'value in the relaxation',round(float(c@v+off),6),'largest violation of a row',float(max((lo-s).max(),(s-hi).max(),(l-v).max(),(v-u).max())))
