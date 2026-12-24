# decompose the spin polynomial of autocorr_bernN-N : f = K + a*(E - const) + extras, E = sum_k C_k^2
import sys,collections; import numpy as np
N,R=int(sys.argv[1]),int(sys.argv[2]); F=open('autocorr/autocorr_bern%d-%d.txt'%(N,R)).read().split('\n'); n,w,m=map(int,F[0].split()); f={}
for l in F[1:]:
    q=list(map(int,l.split()))
    if q: f[tuple(sorted(q[2:2+q[1]]))]=f.get(tuple(sorted(q[2:2+q[1]])),0)+q[0]
b={}
for i in range(N-R+1):
    for k in range(1,R):
        pr=[(j,j+k) for j in range(i,i+R-k)]
        for a in range(len(pr)):
            for c in range(a,len(pr)):
                t=tuple(sorted(q for q in set(pr[a]+pr[c]) if (pr[a]+pr[c]).count(q)%2)); b[t]=b.get(t,0)+(1 if a==c else 2)
K,B=f.get((),0),b.get((),0); r=collections.Counter(round(f[t]/b[t],4) if t in b else 'absent' for t in f if t); print('N',N,'R',R,'terms',len(f),len(b),'constant',K,'E const',B,'ratios',r,'in E but not in f',sum(t not in f for t in b if t))
a=r.most_common(1)[0][0]; ex={t:f.get(t,0)-a*b.get(t,0) for t in set(f)|set(b) if t and f.get(t,0)!=a*b.get(t,0)}; print('scale',a,'extra terms',len(ex),'sizes',collections.Counter(len(t) for t in ex),'coefs',collections.Counter(ex.values()),'sum|c|',sum(map(abs,ex.values()))); print(sorted(ex.items())[:14])
