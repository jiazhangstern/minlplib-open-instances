"""level certificates for the autocorr search: for the set F of already fixed spins (mirror symmetric), find g and q with f(s) >= g + sum over monomials inside F of q_m m(s) for ALL s, chosen to be best on average for given sample prefixes"""
import sys,time,math,functools; import numpy as np, scipy.sparse as sp, clarabel
s2=math.sqrt(2)
class Inst:
    def __init__(s,nm):
        F=open('autocorr/%s.txt'%nm).read().split('\n'); s.nm=nm; s.N=N=int(F[0].split()[0]); f={}
        for l in F[1:]:
            q=list(map(int,l.split()))
            if q: t=tuple(sorted(q[2:2+q[1]])); f[t]=f.get(t,0)+q[0]
        s.K=f.pop((),0); s.f=f; rev=lambda t:tuple(sorted(N-1-i for i in t)); s.rev=rev; assert all(f.get(rev(t),0)==c for t,c in f.items()); s.B=[]
        for d in range(1,N):
            lab=[(a,a+d) for a in range(N-d)]
            if d%2==0: lab=[()]+lab
            pos={l:i for i,l in enumerate(lab)}; S=[];A=[]
            for l,i in pos.items():
                j=pos[rev(l)]
                if j==i: S.append({i:1.})
                elif i<j: S.append({i:1/s2,j:1/s2}); A.append({i:1/s2,j:-1/s2})
            M=[[tuple(sorted(set(p)^set(q))) for q in lab] for p in lab]; s.B.append((d,lab,[Q for Q in (S,A) if Q],M))
        s.gd=functools.reduce(math.gcd,[abs(int(v)) for v in f.values()]); s.step=2*s.gd
    def solve(s,F=frozenset(),samp=None,tl=2000.):
        """samp: array of +-1 rows over all spins (only the columns in F are read)"""
        N=s.N; F=frozenset(F); assert all(N-1-i in F for i in F); ix={}; can=lambda t:min(t,s.rev(t)); avg={}
        def mean(t):
            if t not in avg: avg[t]=.5*(float(samp[:,list(t)].prod(axis=1,dtype=float).mean())+float(samp[:,list(s.rev(t))].prod(axis=1,dtype=float).mean()))
            return avg[t]
        I,J,V,b,cone,info=[],[],[],[],[],[]; r=0
        for d,lab,QQ,M in s.B:
            for Q in QQ:
                k=len(Q)
                for c in range(k):
                    for p in range(c+1):
                        co={}; const=0.
                        for i,wi in Q[p].items():
                            for j,wj in Q[c].items():
                                t=M[i][j]
                                if not t: const+=wi*wj
                                else: u=can(t); co[u]=co.get(u,0.)+wi*wj
                        sc=1. if p==c else s2
                        for u,w in co.items():
                            if abs(w)<1e-14: continue
                            if F and all(i in F for i in u): const+=w*mean(u)
                            else: I.append(r);J.append(ix.setdefault(u,len(ix)));V.append(-sc*w)
                        b.append(sc*const); r+=1
                cone.append(clarabel.PSDTriangleConeT(k)); info.append((d,lab,Q))
        c=np.zeros(len(ix)); inside=0.
        for t,v in s.f.items():
            if F and all(i in F for i in t): inside+=v*mean(can(t))
            else: c[ix[can(t)]]+=v
        sc=np.abs(c).max(); st=clarabel.DefaultSettings(); st.verbose=False; st.time_limit=tl; st.chordal_decomposition_enable=False
        sol=clarabel.DefaultSolver(sp.csc_matrix((len(ix),len(ix))),c/sc,sp.csc_matrix((V,(I,J)),shape=(r,len(ix))),np.array(b),cone,st).solve(); z=np.array(sol.z)*sc
        res={t:float(v) for t,v in s.f.items()}; tr=0.; o=0
        for (d,lab,Q) in info:
            k=len(Q); X=np.zeros((k,k))
            for c_ in range(k):
                for p in range(c_+1): X[p,c_]=X[c_,p]=z[o]/(1. if p==c_ else s2); o+=1
            w,U=np.linalg.eigh(X); w=np.clip(w,0,None); X=(U*w)@U.T; X=(X+X.T)/2; X[np.diag_indices(k)]+=1e-13*max(1.,w.max())*k
            P=np.zeros((k,len(lab))); [P.__setitem__((a,i),x) for a,q in enumerate(Q) for i,x in q.items()]; Mf=P.T@X@P; Mf=(Mf+Mf.T)/2; tr+=float(np.trace(Mf)); M=[B for B in s.B if B[0]==d][0][3]
            for i in range(len(lab)):
                for j in range(i+1,len(lab)): t=M[i][j]; res[t]=res.get(t,0.)-2*Mf[i,j]
        q={t:v for t,v in res.items() if F and all(i in F for i in t)}; er=sum(abs(v) for t,v in res.items() if t not in q)
        return dict(status=str(sol.status),g=s.K-tr-er*(1+1e-9)-1e-9*abs(s.K),q=q,er=er,value=s.K+inside+sc*sol.obj_val)
def ev(cert,S):
    v=np.full(len(S),cert['g']); T=[(t,c) for t,c in cert['q'].items() if c]; Sf=S.astype(np.float32)
    for t,c in T:
        p=Sf[:,t[0]].copy()
        for i in t[1:]: p*=Sf[:,i]
        v+=c*p
    return v
if __name__=='__main__':
    nm,UB,pop=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); L=[int(x) for x in sys.argv[4].split(',')]; s=Inst(nm); N=s.N; O=sorted(range(N),key=lambda i:(abs(i-(N-1)/2),i)); T=UB-s.step+1e-3; rng=np.random.default_rng(0); S=np.ones((1,N),np.int8); w=1.; tot=0.; m=1; t0=time.time(); print(nm,'target',T,flush=True)
    for m in range(2,N+1):
        S=np.repeat(S,2,axis=0); S[1::2,O[m-1]]=-1; tot+=w*len(S)
        if len(S)>pop: q=rng.choice(len(S),pop,replace=False); w*=len(S)/pop; S=S[q]
        if m in L:
            for it in range(2):           # second pass aims at the survivors of the first
                c=s.solve(O[:m],S if it==0 else S[ev(c,S)<=T] if (ev(c,S)<=T).sum()>20 else S); v=ev(c,S)
                if (v<=T).sum()<=20: break
            k=v<=T; S=S[k]; print('  level',m,c['status'],'root-relative median %.2f'%float((np.median(v)-c['g'])),'mean bound %.0f'%v.mean(),'kept %.3f'%k.mean(),'nodes so far %.2e'%tot,'open %.2e'%(w*len(S)),'%.0fs'%(time.time()-t0),flush=True)
            if len(S)==0: break
    print(nm,'estimated nodes %.2e'%tot,flush=True)
