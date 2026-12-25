"""exact certificate of the burn-up level bound.  python nbcert.py NAME [k]   (rational arithmetic; logarithms by interval arithmetic)"""
import sys,json; sys.path[:0]=['prior/scripts','work','.']
import nuclear as N, networkx as nx, mpmath; from fractions import Fraction as Fr; from nb4 import *
base={'nuclear14b':'nuclear14a','nuclear25a':'nuclear25','nuclear25b':'nuclear25','nuclear49a':'nuclear49','nuclear49b':'nuclear49'}
def facts(nm):
    """read everything from the .nl file and assert the structure the proof uses"""
    A=N.analyse(nm,False); P=A['P']; R=A['R']; pr=A['pr']; I=set(P.int); n=len(A['last']); T=len(A['steps']); assert all(v==1 for v in A['w'].values()); G=A['G']; f=Fr(P.cu[0]) if False else None
    cap={c for _,_,c in N.parse(nm)[6-0]} if False else None
    P_,kT,nrm,bal,burn,cp,rest=N.parse(nm); f={c/abs(t[0][0]) for _,t,c in cp}; assert len(f)==1; f=f.pop(); al={max(c for c,v in t) for _,t,nz in burn}; assert len(al)==1 and all(sorted(c for c,v in t)[0]==-1 and list(nz.values())==[1.] for _,t,nz in burn); al=al.pop(); assert len(burn)==n*(T-1) and len(cp)==n*T
    H=nx.DiGraph([(i,j) for i in range(n) for j in range(n) if G[i][j]>0]); assert nx.is_strongly_connected(H) and H.number_of_nodes()==n
    prod={j for _,t,nz in burn for j in nz}; K1={pr[r] for r in R}-prod; KT={pr[r] for r in A['last']}; assert len(K1)==n
    alias={}      # continuous copy of a binary
    for k,t,nz in rest:
        if not t and len(nz)==2 and P.cl[k]==P.cu[k]==0 and set(nz.values())=={1.,-1.}:
            a,b=nz; 
            if (a in I)!=(b in I): alias[b if a in I else a]=a if a in I else b
    isb=lambda j:j in I or j in alias; one=[]; atm=[]; cnt=[]; init=[]; zc={}; zk={}; theta={}
    for k,t,nz in rest:
        L=set(nz); lo,up=P.cl[k],P.cu[k]
        if L&K1: init.append((k,t,nz)); assert lo==up==0; continue
        if not t and L<=I and set(nz.values())=={1.}:
            (one if lo==up==1 else cnt if lo==up else atm).append((L,up)); assert up in(1,cnt[0][1] if cnt else up); continue
        if not t and len(nz)==2 and lo==up==0: continue      # alias
        if not t and len(nz)==2 and up==0 and lo<-1e300:
            z=[j for j in nz if nz[j]==1 and not isb(j)][0]; o=[j for j in nz if j!=z][0]
            if o in KT and nz[o]==-1: zk.setdefault(z,[]).append(o)
            else: assert o in I and nz[o]==-1.2; zc[z]=o
            continue
        if t and lo==up==0 and len(nz)==1:
            th=list(nz)[0]; assert nz[th]==1; d={}
            for c,v in t: a=[q for q in v if q in KT]; b=[q for q in v if q not in KT]; assert c==-1 and len(a)==len(b)==1 and isb(b[0]); d[a[0]]=alias.get(b[0],b[0])
            theta[th]=d; continue
        raise AssertionError((k,t,nz,lo,up))
    assert len(init)==n
    if theta:      # trajectory form
        assert len(one)==2*n and all(len(L)==n for L,_ in one) and not atm and not cnt; fresh=[]; lk={}
        for k,t,nz in init:
            fr=[j for j in nz if j not in K1]; assert all(j in I and nz[j]==-1.2 for j in fr); fresh+=fr; nf=len(fr); u={alias.get(q,q) for q in fr}
            for c,v in t: a=[q for q in v if q in theta]; b=[alias.get(q,q) for q in v if q not in theta]; assert c==-1 and len(a)==len(b)==1; u.add(b[0]); lk.setdefault(a[0],[]).append(b[0])
            assert any(u==L for L,_ in one)          # exactly one source for this node
        S=[frozenset(L) for L,_ in one]; own={frozenset(d.values()) for d in theta.values()}; assert all(o in S for o in own) and len(own)==len(theta)==n-nf        # theta = K_T of the node in one slot; each slot holds one node, slots distinct
        fs={}; [fs.setdefault(next(s for s in S if j in s and len(s&set(fresh))==n),0) for j in fresh]; assert len(fs)==nf
        assert all(frozenset(v) in S for v in lk.values()) and len({frozenset(v) for v in lk.values()})==n-nf
        kind='trajectory'
    else:
        assert len(one)==n and len(atm)==n and len(cnt)==1; nf=int(cnt[0][1]); fresh=set(cnt[0][0]); assert len(fresh)==n; use={}
        for k,t,nz in init:
            fr=[j for j in nz if j in I]; assert len(fr)==1 and nz[fr[0]]==-1.2 and fr[0] in fresh; src={fr[0]}
            for j in nz:
                if j in K1 or j in I: continue
                assert nz[j]==-1 and len(zk[j])==1; src.add(zc[j]); use.setdefault(zk[j][0],set()).add(zc[j])
            for c,v in t: a=[q for q in v if q in KT]; b=[q for q in v if q in I]; assert c==-1 and len(a)==len(b)==1; src.add(b[0]); use.setdefault(a[0],set()).add(b[0])
            assert any(src==L for L,_ in one)
        assert len(use)==n and all(any(u==L for L,_ in atm) for u in use.values()); kind='assignment'
    Kpos=all(P.lb[pr[r]]>0 for r in R)
    if not Kpos:      # chain of n/nf nodes, each losing at most al*f per step
        assert kind=='trajectory' and Fr(12,10)-al*f*(T-1)*(n//nf)>0 and n%nf==0
    return dict(G=G,al=al,f=f,T=T,n=n,nf=nf,kind=kind)
def alow(q,K0):
    iv=mpmath.iv; iv.prec=120; I_=lambda x:iv.mpf(x.numerator)/x.denominator; L=I_(Fr(12,10)-K0)
    v=(iv.log(iv.mpf(12)/10/I_(q))+I_((q-K0)/q))/L if q>=K0 else iv.log(iv.mpf(12)/10/I_(K0))/L
    m,e=mpmath.frexp(v.a); return Fr(int(mpmath.floor(m*mpmath.mpf(2)**80)),2**80)*(Fr(2)**int(e))
def cert(F,k,Q=12):
    """k: Fraction.  returns max over the power polytope of the certificate function (negative = k_T<k proved)"""
    G,al,f,T,n,nf=[F[a] for a in('G','al','f','T','n','nf')]; Kf=Fr(12,10); K0=Kf-al*(T-1)/nf; L=Kf-K0; r6=lambda x:Fr(round(float(x)*10**6),10**6); qs=[r6(K0+L*Fr(a,Q)) for a in range(Q)]+[r6(K0*Fr(c,100)) for c in(98,95,90)]; Aq=[alow(q,K0) for q in qs]
    Gf=np.array([[float(v) for v in r] for r in G]); s,P,z=feas(Gf,float(f),float(k),[float(q) for q in qs],[float(a)-float(al*f/(2*q*q)) for a,q in zip(Aq,qs)]); assert s is not None; z=abs(z); m=len(qs); y=z[:n]; lam=np.array([z[n+2*n*a:2*n+2*n*a] for a in range(m)]); nu=z[n+2*n*m:n+2*n*m+m]; R=lambda x:Fr(round(float(x)*10**9),10**9); y=[max(Fr(0),R(v)) for v in y]; nu=[max(Fr(0),R(v)) for v in nu]; lam=[[min(nu[a],max(Fr(0),R(v))) for v in lam[a]] for a in range(m)]
    gc=[sum(lam[a][i] for a in range(m))/k+y[i]*Kf for i in range(n)]; pc=[sum((nu[a]-lam[a][i])/qs[a] for a in range(m))-y[i]*k for i in range(n)]; c=[pc[j]+sum(gc[i]*G[i][j] for i in range(n) if G[i][j]) for j in range(n)]; c0=sum(nu[a]*(al*f/(2*qs[a]**2)-Aq[a]) for a in range(m))
    left=Fr(1); v=c0
    for x in sorted(c,reverse=True): t=min(left,f); v+=t*x; left-=t
    assert left==0; return v,s
if __name__=='__main__':
    nm=sys.argv[1]; F=facts(nm); print(nm,F['kind'],'n',F['n'],'T',F['T'],'fresh',F['nf'],'alpha',float(F['al']),'cap',float(F['f']),flush=True)
    if len(sys.argv)>2: k=[Fr(a) for a in sys.argv[2:]]
    else:
        lo,hi=1.10,1.21
        while hi-lo>2e-6:
            kk=(lo+hi)/2; v,s=cert(F,Fr(round(kk*10**7),10**7)); 
            if v<0: hi=round(kk*10**7)/10**7
            else: lo=kk
        k=[Fr(round(hi*10**7),10**7)]; 
    for q in k: v,s=cert(F,q); print('   k <',float(q),'proved' if v<0 else 'NOT proved','certificate value %.3e'%float(v),'LP slack %.3e'%s,flush=True)
