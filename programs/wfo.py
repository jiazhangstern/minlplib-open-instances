"""waterful2 with ONE diameter per pipe (the library's SOS1 sets). Binary x[a,e]; v=q*x; loss g_a>=sum_e r_e(2t v_e-t^2 x_e), loss<=secants on flow pieces;
pump cost from the energy balance: s1*H1+s2*H2 = sum_a r q_a^3 + sum_i D_i H_i, with q^3 by tangents 3t^2 v-2t^3 x (convex, no error from products), plus the product planes."""
from wful import *
H0_=(6.5,3.25); HX=np.minimum(qm,np.sqrt(12/r)); UB0=min(objective(P,np.array(solx(P,d),float)) for d in readsol('waterful2').values()); FAC=-9e-5; LIM=UB0*(1+FAC); HC=15.25+UB0/10.2/TD+.1
def omodel(s1=(0.,2.5),fix=(),qr=None,TG=None,lim=LIM,integer=True):
    L=[];U=[];C=[];I=[];idx={};rows=[]
    def var(k,l,u,c0=0.,it=False): idx[k]=len(L); L.append(float(l));U.append(float(u));C.append(float(c0));I.append(it and integer); return idx[k]
    row=lambda d,a,b: rows.append((d,a,b)); qr=qr or {}; fx=dict(fix)
    s=[var('s1',max(s1[0],Q1[0]),min(s1[1],Q1[1]),2.),var('s2',max(Q2[0],TD-s1[1]),min(Q2[1],TD-s1[0]),1.7)]; row({s[0]:1.,s[1]:1.},TD,TD); H=[var(('H',i),LB[HI(i)],HC) for i in range(8)]; w=[var(('p',i),0,INF,10.2) for i in (0,1)]; en={}
    for i in (0,1):
        a,b=L[s[i]],U[s[i]]; hm=HC-H0_[i]; row({w[i]:1.,H[i]:-a},-a*H0_[i],INF); row({w[i]:1.,H[i]:-b,s[i]:-hm},-b*H0_[i]-b*hm,INF); row({w[i]:1.,H[i]:-a,s[i]:-hm},-INF,-a*H0_[i]-a*hm); row({w[i]:1.,H[i]:-b},-INF,-b*H0_[i])
    for a,(i,j) in enumerate(ARC):
        lo,hi=(0,1) if a not in fx else (fx[a],fx[a]); z=var(('z',a),lo,hi); g=var(('g',a),0,12); E=var(('E',a),0,INF); en[E]=1.; br=qr.get(a,[0.,2.]); X=[];sx={z:-1.}; sec={g:1.}
        for p in range(len(br)-1):
            for e in range(7):
                l,u=br[p],min(br[p+1],HX[a,e]*(1+1e-9))
                if u<=l+1e-12: continue
                x=var(('x',a,p,e),0,1,c[a,e],True); v=var(('v',a,p,e),0,u); row({v:1.,x:-u},-INF,0.); (row({v:1.,x:-l},0.,INF) if l>0 else 0); X.append((x,v,e)); sx[x]=1.; sec[v]=-r[a,e]*(l+u); sec[x]=r[a,e]*l*u
        row(sx,0.,0.); row(sec,-INF,0.); idx['X',a]=X; T=sorted(set(list(TG if TG is not None else np.r_[.01,.03,.07,.12,.2,.3,.42,.56,.72,.9,1.1,1.35,1.65,2.])+[b for b in br if b>0]+list(qr.get(('t',a),[]))))
        for t in T: d={g:1.}; d2={E:1.}; [(d.update({v:-2*t*r[a,e],x:t*t*r[a,e]}),d2.update({v:-3*t*t*r[a,e],x:2*t**3*r[a,e]})) for x,v,e in X]; row(d,0.,INF); row(d2,0.,INF)
        row({H[i]:1.,H[j]:-1.,g:-1.,z:-12.},-12.,INF); row({H[i]:1.,H[j]:-1.,g:-1.,z:12.},-INF,12.); row({g:1.,z:-12.},-INF,0.)
        if i<j: row({H[i]:1.,H[j]:-1.},-12.,12.)
    d={w[0]:1.,w[1]:1.,s[0]:H0_[0],s[1]:H0_[1]}; [d.update({E:-1.}) for E in en]; [d.__setitem__(H[i],-D[i]) for i in range(8) if D[i]]; row(d,0.,INF)                       # energy balance
    for a,(i,j) in enumerate(ARC):
        if i<j: row({idx['z',a]:1.,idx['z',ARC.index((j,i))]:1.},-INF,1.)
    for i in range(8):
        d={}
        for a,(u,q) in enumerate(ARC):
            if i in (u,q):
                for x,v,e in idx['X',a]: d[v]=1. if q==i else -1.
        if i<2: d[s[i]]=1.
        row(d,D[i],D[i])
    for i in range(2,8): row({idx['z',a]:1. for a,(u,q) in enumerate(ARC) if q==i},1.,INF)
    for S in MN: row({idx['z',a]:1. for a in S},2.,INF)
    for b in range(1,64):
        for ex in ((),(0,),(1,)):
            T_=set(i+2 for i in range(6) if b>>i&1)|set(ex); D_=sum(D[i] for i in T_ if i>1)-(U[s[0]] if 0 in ex else 0)-(U[s[1]] if 1 in ex else 0)
            if D_>1e-9: row({idx['z',a]:1. for a,(u,q) in enumerate(ARC) if q in T_ and u not in T_},float(np.ceil(D_/2-1e-9)),INF)
    if lim is not None: row({j:C[j] for j in range(len(L)) if C[j]},-INF,lim)
    A=sp.csr_matrix((np.array([v for d,_,_ in rows for v in d.values()]),np.array([k for d,_,_ in rows for k in d]),np.cumsum([0]+[len(d) for d,_,_ in rows])),shape=(len(rows),len(L)))
    return idx,np.array(L),np.array(U),np.array(C),np.array(I),A,np.array([q[1] for q in rows],float),np.array([q[2] for q in rows],float)
def embed1(M,X):
    idx=M[0]; x=np.zeros(len(M[1])); x[idx['s1']],x[idx['s2']]=X[114:116]
    for i in range(8): x[idx['H',i]]=X[HI(i)]
    for i in (0,1): x[idx['p',i]]=X[114+i]*(X[112+i]-H0_[i])
    for a in range(56):
        if X[573+a]<.5: continue
        e=int(np.argmax(X[181+7*a:188+7*a])); q=X[a]; x[idx['z',a]]=1; x[idx['g',a]]=r[a,e]*q*q; x[idx['E',a]]=r[a,e]*q**3; K=[(k,j) for k,j in idx.items() if k[0]=='x' and k[1]==a and k[3]==e and M[2][idx['v',a,k[2],e]]>=q-1e-9]; k,j=min(K,key=lambda z:z[0][2]); x[j]=1; x[idx['v',a,k[2],e]]=q
    return x
if __name__=='__main__':
    M=omodel(lim=None); print('limit %.6f'%LIM,'columns',len(M[1]),'binaries',int(M[4].sum()),'rows',len(M[6]))
    for qr in (None,{a:[0.,.1,.3,.6,1.,1.5,2.] for a in range(56)}):
        M=omodel(lim=None,qr=qr)
        for k,d in readsol('waterful2').items(): X=np.array(solx(P,d),float); x=embed1(M,X); q=M[5]@x; print(k,'%.6f'%objective(P,X),'here %.6f'%(M[3]@x),'violation %.1e'%max((M[6]-q).max(),(q-M[7]).max(),(M[1]-x).max(),(x-M[2]).max()))
    for a,b in ((0,2.5),(2.4,2.5),(2.4,2.42)): h=highs(omodel((a,b),lim=None),False); h.run(); print('LP',(a,b),'%.3f'%h.getInfo().objective_function_value,flush=True)
