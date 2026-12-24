import os; os.environ['CT']='1'; from wfad import *
r_=np.random.default_rng(3); XS=[np.array(solx(P,d),float) for d in readsol('waterful2').values()]; HCP=[15.25+UBEST/10.2/TD+.1]*8; w=[0,0]; n=0; short=0
for it in range(40):
    qr={int(a):[0.]+sorted(float(v) for v in r_.uniform(0,qm[a].max(),r_.integers(1,5)))+[float(qm[a].max())] for a in r_.choice(56,r_.integers(3,40),replace=False)}; tx={a:list(r_.uniform(0,2,4)) for a in range(56)}
    for X in XS:
        s=X[114]; d=r_.uniform(0,.1,2); M=model((max(0,s-d[0]),min(2.5,s+d[1])),qr,.01*1.5**np.arange(14),HCP if objective(P,X)<=UBEST*1.0001 else None,tx=tx); x=embed(M,X)
        q=M[5]@x; v=max((M[6]-q).max(),(q-M[7]).max(),(M[1]-x).max(),(x-M[2]).max()); w[0]=max(w[0],v); w[1]=max(w[1],abs(M[3]@x-objective(P,X))); n+=1
print('EMBED checks',n,'worst violation %.1e'%w[0],'worst cost difference %.1e'%w[1])
