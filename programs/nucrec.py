"""structure check + certified cone bound for all nuclear versions.
Facts used: sum p=1, 0<=p<=cap, k p=K (Gp), K_{t+1}=K_t-a p, K,R>0 ; K_1i = 1.2 on m fresh nodes, else <= K_T of the predecessor, every node is predecessor at most once."""
from nucobbt import *; from ledger import rec
def structure(nm):
    A=analyse(nm,False); P=A['P']; n=len(A['last']); T=len(A['steps']); I=set(P.int); Kf,ty,ok=fresh_and_type(A,nm); K1=set(A['pr'].values())-{j for _,t,nz in A['burn'] for j in nz}; KT={A['pr'][r] for r in A['last']}
    assert nx.is_strongly_connected(nx.from_numpy_array((A['G']>0).astype(int),create_using=nx.DiGraph)),'G reducible'
    lb_ok=all(P.lb[r]>0 and P.lb[A['pr'][r]]>0 for r in A['R']); eq=[(k,t,nz) for k,t,nz in A['rest'] if len(set(nz)&K1)==1 and P.cl[k]==P.cu[k]==0]; fr=[]
    for k,t,nz in eq: fr.append({j for j,c in nz.items() if abs(c+1.2)<1e-12})
    allf=set().union(*fr); ones=[(frozenset(nz),P.cl[k],P.cu[k]) for k,t,nz in A['rest'] if not t and set(nz.values())=={1.}]; alias={}
    m=None
    for S,l,u in ones:                      # one row: sum of all fresh binaries = m
        if S==allf and l==u: m=int(round(u))
    if m is None:                           # trajectory versions: fresh binaries are partitioned by equality rows with right side 1
        cov=[S for S,l,u in ones if l==u==1 and S<=allf]; 
        if cov and sum(len(S) for S in cov)==len(allf) and set().union(*cov)==allf: m=len(cov)
    slots=sum(1 for S,l,u in ones if l==u==1); return dict(n=n,T=T,type=ty,ok=ok,Kf=Kf,m=m,pos=lb_ok,one_rows=slots,binaries=len(I),freshvars=len(allf),freshbin=allf<=I)
def depth(nm):
    """trajectory versions: slots = equality rows sum_i x_(i,slot)=1; theta_slot = sum_j x_(j,pred) K_jT.  Returns the longest chain of slots (cycles in the core)."""
    A=analyse(nm,False); P=A['P']; I=set(P.int); KT={A['pr'][r] for r in A['last']}; K1=set(A['pr'].values())-{j for _,t,nz in A['burn'] for j in nz}; alias={}
    for k,t,nz in A['rest']:
        if not t and len(nz)==2 and P.cl[k]==P.cu[k]==0 and set(nz.values())=={1.,-1.}: a_,b_=sorted(nz); alias[a_]=b_ if a_ not in I and b_ in I else a_; alias[b_]=a_ if b_ not in I and a_ in I else b_
    al=lambda v:v if v in I else alias.get(v,v); tau={}
    for k,t,nz in A['rest']:
        if t and len(nz)==1 and P.cl[k]==P.cu[k]==0 and all(set(v)&KT for _,v in t): tau[list(nz)[0]]=frozenset(al([a_ for a_ in v if a_ not in KT][0]) for _,v in t)
    use={}                                  # theta -> set of x that receive it
    for k,t,nz in A['rest']:
        if len(set(nz)&K1)==1:
            for c,v in t: th=[a_ for a_ in v if a_ in tau]; assert len(th)==1; use.setdefault(th[0],set()).add(al([a_ for a_ in v if a_ not in tau][0]))
    slots=[frozenset(al(j) for j in nz) for k,t,nz in A['rest'] if not t and P.cl[k]==P.cu[k]==1 and set(nz.values())=={1.}]; D=nx.DiGraph()
    for th,X in tau.items():
        assert X in slots and frozenset(use[th]) in slots, 'slot structure'; D.add_edge(X,frozenset(use[th]))
    assert nx.is_directed_acyclic_graph(D) and max(d for _,d in D.in_degree())<=1 and max(d for _,d in D.out_degree())<=1; return nx.dag_longest_path_length(D)+1
def certify(nm,m,kap,caps):                  # returns certified upper bound of S (chain surplus); <0 proves k_T<kap
    s=C2(nm,None,caps); s.m=m; s.kl=np.full(s.T,kap); s.ku=np.full(s.T,1.2*s.rho*(1+1e-9)); s.build(); st=clarabel.DefaultSettings(); st.verbose=False; st.max_threads=1; q=np.zeros(s.nv); q[-1]=-1.; b=s.b.copy(); b[s.srow]=1.
    z=clarabel.DefaultSolver(sparse.csc_matrix((s.nv,s.nv)),q,s.M,b,s.cones,st).solve(); y=np.array(z.z)       # dual: M'y + q = r ; -x.q = ... S = -q.x <= b.y + max(-r.x)
    o=0
    for c in s.cones:                        # project the multipliers on the dual cones
        k=c.dim if hasattr(c,'dim') else None; nmz=type(c).__name__
        if nmz.startswith('Zero'): o+=k
        elif nmz.startswith('Nonneg'): y[o:o+k]=np.maximum(y[o:o+k],0); o+=k
        else: t=np.linalg.norm(y[o+1:o+3]); y[o]=max(y[o],t*(1+1e-15)); o+=3
    r=s.M.T@y+q; n,T=s.n,s.T; hi=np.concatenate([np.full(n,1.08/s.sd),np.full(n*T,2.),np.full(n*T,1.08*2/s.sd),np.full(len(caps)*n*(T-1),max(caps)*s.AA/m*2/s.sd),[10.]]); lo=np.concatenate([np.zeros(n+2*n*T),np.full(len(caps)*n*(T-1),-1e3),[-1.]])
    return float(b@y+np.maximum(-r*hi,-r*lo).sum()),str(z.status),float(np.abs(r).max())
if __name__=='__main__':
    for nm in sys.argv[1:]:
        S=structure(nm); print(nm,S,flush=True); import nuccone; nuccone.fresh=lambda _,m=S['m']:m
        if S['type']=='traj' and not S['pos']:     # K>=1.2-L*a*(T-1)*cap>0 and G irreducible => power vector positive
            try: L=depth(nm)
            except AssertionError as e: print('  chain depth not verified',e); continue
            c0=C2(nm); Km=1.2-L*c0.a*(c0.T-1)*2./c0.n; S['pos']=Km>0; print('  chain depth',L,'=> K >= %.4f'%Km)
        if not (S['ok'] and S['pos'] and S['m'] and abs(S['Kf']-1.2)<1e-12 and S['freshbin']): print('  structure not confirmed'); continue
        good=None
        caps=(1.,.75,.5,.25,1.25); lo,hi=1.1,1.2*max(1,float(analyse(nm,False)['rho'])); t0=time.time()
        while hi-lo>1e-5 and time.time()-t0<90:
            k=(lo+hi)/2; f=certify(nm,S['m'],k,caps)
            if f[0]<-1e-6: hi=k; good=f
            else: lo=k
        if good is None: print('  no improvement'); continue
        r=rec(nm,-hi,'numeric-cert','burn-up chain inequality with capped convex functions + cone program in the power vector (k falls every step); dual certificate checked separately; reload structure checked (%s, %d fresh)'%(S['type'],S['m'])); print('  certified k_T <= %.6f'%hi,good,'live dual',r['listed_dual'],'recorded',r['new_dual'],'%.0fs'%(time.time()-t0),flush=True)
