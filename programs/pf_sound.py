"""soundness: lift known feasible points into the relaxation; every constraint must hold (else the 'relaxation' would be cutting feasible points)"""
from pf2 import *
def lift(P,K,x):
    X=np.zeros(K.n); X[:P.n]=x
    if any(isinstance(a,tuple) for k in range(P.m) if P.con[k] for t in texp(P.con[k],P) for a in t):
        th={}
        for k in range(P.m):
            for t in texp(P.con[k],P):
                tr=[a for a in t if isinstance(a,tuple)]
                if tr:
                    vs={a for a in t if not isinstance(a,tuple) and a not in K.z}
                    for q in tr[0][1:]: th[q]=th[q]&vs if q in th else vs
        for _ in range(60):
            one={next(iter(s)) for s in th.values() if len(s)==1}
            for q in th:
                if len(th[q])>1: th[q]=th[q]-one
        iv={next(iter(s)):q for q,s in th.items()}; V={b:x[b]*complex(math.cos(x[iv[b]]),math.sin(x[iv[b]])) for b in K.bus}
    else:
        K0=canon(P); V={k:complex(x[s[0]],x[s[1]]) for k,s in enumerate(sorted(K0.bus))}
    for b,w in K.bus.items(): X[w]=abs(V[b])**2
    for (a,b),(r,q) in K.W.items(): u=V[a].conjugate()*V[b]; X[r],X[q]=u.real,u.imag
    for z,((a,b),on,off) in K.sw.items():
        base=[X[K.bus[a]],X[K.bus[b]],*(X[v] for v in K.W[a,b])]
        for o,f,u in zip(on,off,base): X[o]=u*x[z]; X[f]=u*(1-x[z])
    return X
def viol(K,X):
    lo,hi=tighten(K); v=[0.]; tag=['']
    def add(t,a): v.append(a); tag.append(t)
    for j in range(K.n):
        if j not in K.volt: add('box%d'%j,max(lo[j]-X[j],X[j]-hi[j])/(1+abs(X[j])))
    for l,a,z in K.L: s=sum(c*X[j] for j,c in l.items()); add('row',max(a-s,s-z)/(1+max(abs(c*X[j]) for j,c in l.items())))
    for vs,S in K.disc: add('disc',(math.sqrt(sum(X[j]**2 for j in vs))-S)/(1+S))
    for vs,i,j in K.cones: add('cone',sum(X[k]**2 for k in vs)-X[i]*X[j])
    for d,M in K.psd:
        S=np.zeros((d,d))
        for (p,q),(j,s) in M.items(): S[p,q]=S[q,p]=s*X[j]
        add('psd',-np.linalg.eigvalsh(S)[0])
    k=int(np.argmax(v)); return v[k],tag[k]
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P=read(nm); S=readsol(nm)
        for f,d in S.items():
            x=np.array(solx(P,d)) if 'solx' in globals() else None
            for mode in ('soc','sdp'):
                K=canon2(P); (sdp if mode=='sdp' else soc)(K); X=lift(P,K,x); print(nm,f,mode,'model viol %.1e'%violation(P,x),'relaxation viol %.1e (%s)'%viol(K,X),'obj',objective(P,x),flush=True)
