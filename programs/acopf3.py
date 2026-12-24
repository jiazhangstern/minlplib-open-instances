"""acopf3.py name [tl] : chordal semidefinite relaxation of a rectangular QCQP power-flow model; bound re-evaluated from the multipliers (check2, valid for any multipliers)"""
import acopf; from pf2 import *
def build(nm):
    P,L,disc,diag,cones,volt,obj=acopf.load(nm); L=list(L); lo,hi=acopf.implied(P,L,disc,diag,cones,volt,passes=20); lo,hi=list(lo),list(hi)
    K=C(); K.n=P.n; own={v:s for s in diag for v in s}
    # orient (e,f): e pairs with e in the cosine product
    PR={}
    for k in range(P.m):
        p=full_poly(P,k); q={t:c for t,c in p.items() if len(t)==2}
        if q and P.cl[k]==P.cu[k] and not all(a==b for a,b in q):
            (a,ca),=[(t[0],c) for t,c in p.items() if len(t)==1]; q={tuple(sorted(t)):-c/ca for t,c in q.items()}
            if all(own[i]!=own[j] for i,j in q): PR[a]=q
    G=nx.Graph(); lab={}
    for a,q in PR.items():
        for (i,j),c in q.items():
            assert abs(abs(c)-1)<1e-15
    cosr={a:q for a,q in PR.items() if len(set(q.values()))==1}; sinr={a:q for a,q in PR.items() if a not in cosr}     # cos: same signs; sin: opposite signs
    for a,q in cosr.items():
        for (i,j) in q: G.add_edge(i,j)
    side={}; bad=0
    for cc in nx.connected_components(G):
        v0=min(cc); fl={v0:0}; st=[v0]
        while st:
            v=st.pop()
            for u in G[v]:
                if u not in fl: fl[u]=fl[v]; st.append(u)
        side.update({v:(min(cc)) for v in cc})
    comp=sorted({side[v] for v in side}); ids={}
    # every bus must have its two coordinates in two different classes; the two classes are 'e' and 'f' of an island
    e={}
    for s in diag:
        s_=sorted(s)
        if len(s_)==2 and all(v in side for v in s_): assert side[s_[0]]!=side[s_[1]],'bus coordinates mixed'
    cl_=nx.Graph()
    for s in diag:
        s_=[v for v in s if v in side]
        if len(s_)==2: cl_.add_edge(side[s_[0]],side[s_[1]])
        else: [cl_.add_node(side[v]) for v in s_]
    col=nx.bipartite.color(cl_); iE={v for v in side if col[side[v]]==0}
    bus={s:k for k,s in enumerate(sorted(diag,key=sorted))}; K.bus={bus[s]:a for s,a in diag.items()}; K.W={}; K.edges=[]; K.L=L; K.disc=disc; K.cones=[]; K.psd=[]; K.sw={}; K.z=set(); T={}
    def neg(v): 
        lo.append(-hi[v]); hi.append(-lo[v]); K.n+=1; L.append(({K.n-1:1.,v:1.},0.,0.)); return K.n-1
    for a,q in PR.items():
        (i,j),c=next(iter(q.items())); A,B=sorted((bus[own[i]],bus[own[j]])); T.setdefault((A,B),{}); bs={bus[own[i]]:i,bus[own[j]]:j}
        if a in cosr: T[A,B].setdefault('r',[]).append((a,c))
        else:
            # coefficient of e_A f_B must be +1 for the convention q = e_A f_B - f_A e_B
            s=None
            for (i,j),c in q.items():
                x,y=(i,j) if bus[own[i]]==A else (j,i)
                assert (x in iE)!=(y in iE); t=c if x in iE else -c; assert s is None or s==t; s=t
            T[A,B].setdefault('q',[]).append((a,s))
    for ab,d in T.items():
        rq=[]
        for kk in 'rq':
            v,s=d[kk][0]; v0=v if s==1 else neg(v); rq.append(v0)
            for u,s2 in d[kk][1:]: L.append(({u:1.,v0:-float(s2)},0.,0.))
        K.W[ab]=tuple(rq); K.edges.append(ab)
    K.obj=obj; K.lo,K.hi=lo,hi; return P,K,volt,own,bus,iE
def finish(P,K,volt,mode):
    mc=2
    if mode=='sdp': mc=sdp(K)
    else: soc(K)
    lo,hi=np.array(K.lo),np.array(K.hi); cnt={}
    for l,a,z in K.L:
        for v in l: cnt[v]=cnt.get(v,0)+1
    inn={v for c in K.cones for v in [*c[0],c[1],c[2]]}|{v for d in K.disc for v in d[0]}|{v for t in K.obj for v in t}|{v for d,M in K.psd for v,_ in M.values()}
    free={v for v in cnt if cnt[v]==1 and v not in inn and lo[v]==-INF and hi[v]==INF}; K.L=[r for r in K.L if not any(v in free for v in r[0])]; K.volt=set(volt)|free
    un={v for v in range(K.n) if v not in cnt and v not in inn}; K.volt|=un; return lo,hi,mc
if __name__=='__main__':
    nm=sys.argv[1]; mode=sys.argv[2]; tl=float(sys.argv[3]); t0=time.time(); P,K,volt,own,bus,iE=build(nm); lo,hi,mc=finish(P,K,volt,mode); print(nm,mode,'buses',len(K.bus),'lines',len(K.edges),'clique',mc,'blocks',len(K.psd),'built %.0fs'%(time.time()-t0),flush=True)
    st,val,y,lam,Zs,xs=relax2(K,lo,hi,tl=tl); lb=check2(K,lo,hi,y,lam,Zs); pb=table().set_index('name').primalbound[nm]; np.savez('runs/acopf3_%s_%s.npz'%(nm,mode),xs=xs); print(nm,mode,st,'relax %.6f CHECKED %.6f primal %.6f gap %.3e'%(val,lb,pb,(pb-lb)/abs(pb)),'%.0fs'%(time.time()-t0),flush=True)
