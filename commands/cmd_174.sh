# recorded: hydroenergy2
cd . && cat > hydro.py <<'EOF'
"""hydroenergy1/2/3 (max): revenue sum pi_t*P, P = q*(a L_up - c L_down + b) appears only in the objective.  Release w=q+spill is linear in the levels, so sum pi*w*(aL-cL') is a quadratic form Q(L);
   head>=0 gives -spill*head <= -spill*head_min.  Q <= [Q-diag(D)] (concave, tangent cuts) + sum D_i L_i^2 (piecewise secants); D from a small SDP.  MILP by HiGHS."""
import sys,time,re; from show import *; from ledger import rec; import numpy as np, highspy, clarabel; from scipy import sparse
nm=sys.argv[1]; TL=float(sys.argv[2]); TH=int(sys.argv[3]); rel=float(sys.argv[4]) if len(sys.argv)>4 else 8e-5
nz=lambda r:{j:c for j,c in r.items() if c}; P=read(nm); X=np.array(max([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-5 else -1e99)); LB=objective(P,X); I=set(P.int); n=P.n
g=np.zeros(n); 
for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)): g[j]=c
assert P.sense=='max' and P.obj[0]=='n'; num=r'([\d.e+-]+)'; prod=[]; lin=[]; rng=np.random.default_rng(0)
for k in range(P.m):
    r=nz(P.J[k])
    if P.con[k] and P.con[k][0]!='n':
        e=s(P.con[k]); a=re.match(r'neg\(\(\(\(%s\*x(\d+)\)\*x(\d+)\) \+ \(%s\*x(\d+)\)( \+ neg\(\(\(%s\*x(\d+)\)\*x(\d+)\)\))?\)\)$'%(num,num,num),e); assert a,e; (p,cc),=r.items(); assert cc==1 and P.cl[k]==P.cu[k]==0
        q=int(a.group(2)); L=int(a.group(3)); assert int(a.group(5))==q; Ld=None; c_=0.
        if a.group(6): u,v=int(a.group(8)),int(a.group(9)); assert q in (u,v); Ld=v if u==q else u; c_=float(a.group(7))
        t=(k,q,L,float(a.group(1)),Ld,c_,float(a.group(4)),p); prod.append(t); x=rng.random(n); assert abs(activity(P,k,x)-(x[p]-x[q]*(t[3]*x[L]-(c_*x[Ld] if Ld is not None else 0)+t[6])))<1e-9
    else: lin.append((r,P.cl[k],P.cu[k]))
qs=[t[1] for t in prod]; Ls=sorted({t[2] for t in prod}); assert len(Ls)==len(qs) and all(t[4] in Ls or t[4] is None for t in prod); posL={j:i for i,j in enumerate(Ls)}; N=len(Ls)
bal=[(r,l) for r,l,u in lin if l==u and any(j in posL for j in r)]; assert len(bal)==N; spill={}
A=np.zeros((N,N)); BL=np.zeros((N,N)); rh=np.zeros(N); pq={j:i for i,j in enumerate(qs)}
for k,(r,l) in enumerate(bal):
    rh[k]=l; oth=[j for j in r if j not in pq and j not in posL]; qq=[j for j in r if j in pq]; assert len(oth)==len(qq)
    for j in qq: A[k,pq[j]]=r[j]
    for j in r: 
        if j in posL: BL[k,posL[j]]=r[j]
    for j in oth: spill.setdefault(j,{})[k]=r[j]
col={}; 
for j,d in spill.items(): v=np.zeros(N); v[list(d)]=list(d.values()); m=[i for i in range(N) if np.array_equal(A[:,i],v)]; assert len(m)==1 and P.lb[j]==0; col[m[0]]=j
assert len(col)==N; Ai=np.linalg.inv(A); W=-Ai@BL; W[abs(W)<1e-12]=0; w0=Ai@rh        # q_j+spill_j = W[j]·L + w0[j]
pi=np.array([g[t[7]] for t in prod]); assert (pi>0).all(); Hc=np.zeros((N,N)); b=np.array([t[6] for t in prod])
for i,t in enumerate(prod): Hc[i,posL[t[2]]]+=t[3]; (t[4] is not None) and Hc.__setitem__((i,posL[t[4]]),Hc[i,posL[t[4]]]-t[5])
used=sum(1 for r,l,u in lin for t in prod if t[7] in r); assert used==0
l=np.array([P.lb[j] for j in Ls]); u=np.array([P.ub[j] for j in Ls]); hmin=b+np.where(Hc>0,Hc*l,Hc*u).sum(1); assert (hmin>0).all()
Q=(W*pi[:,None]).T@Hc; Q=.5*(Q+Q.T); ql=Hc.T@(pi*w0)                                 # sum pi w (h L) = L'QL + ql L
x=X; Lx=x[Ls]; w=W@Lx+w0; assert abs(w-(x[qs]+x[[col[i] for i in range(N)]])).max()<1e-6; lhs=(pi*w*(Hc@Lx)).sum(); assert abs(lhs-(Lx@Q@Lx+ql@Lx))<1e-5*abs(lhs)+1e-3
print(nm,'listed',LB,'viol',violation(P,X),'levels',N,'spill in listed point',x[[col[i] for i in range(N)]].sum(),flush=True)
# ---- D: min sum D_i w_i^2, diag(D)-Q psd
rg=np.maximum(u-l,1e-3); sc=1/rg; Qs=Q/np.outer(sc,sc); iu=[(i,j) for j in range(N) for i in range(j+1)]; r2=np.sqrt(2); sm=abs(Qs).max(); svec=np.array([Qs[i,j]*(1 if i==j else r2) for i,j in iu])/sm
G1=sparse.csc_matrix(([-1.]*N,([k for k,(i,j) in enumerate(iu) if i==j],range(N))),shape=(len(iu),N)); G2=-sparse.identity(N,format='csc'); st=clarabel.DefaultSettings(); st.verbose=False
sol=clarabel.DefaultSolver(sparse.csc_matrix((N,N)),np.ones(N),sparse.vstack([G1,G2]).tocsc(),np.r_[-svec,np.zeros(N)],[clarabel.PSDTriangleConeT(N),clarabel.NonnegativeConeT(N)],st).solve(); D=np.maximum(np.array(sol.x),0)*sm; mm=np.linalg.eigvalsh(np.diag(D)-Qs)[0]; D+=max(0,-mm)*1.01+1e-9*sm; D=D*sc*sc; R=np.diag(D)-Q
ev,U=np.linalg.eigh(R); print('SDP',sol.status,'min eig',ev[0],'separable gap at root (one piece)',(D*rg**2/4).sum(),'largest',np.sort(D*rg**2/4)[-6:].round(1),flush=True); assert ev[0]>-1e-7*ev[-1]
C=np.linalg.cholesky(R+1e-9*ev[-1]*np.eye(N)).T; sh=1e-9*ev[-1]*(np.maximum(abs(l),abs(u))**2).sum(); print('Cholesky shift allowance',sh); assert np.linalg.norm(C.T@C-R)<1e-6*ev[-1]
H=highspy.Highs(); inf=highspy.kHighsInf; H.setOptionValue('output_flag',False); H.setOptionValue('threads',TH); H.setOptionValue('log_file','runs/%s_highs.log'%nm); H.setOptionValue('output_flag',True); H.setOptionValue('log_to_console',False); nv=[0]; ints=[]
def var(a,b_,c=0.,z=False): H.addVar(max(a,-inf),min(b_,inf)); H.changeColCost(nv[0],-c); z and ints.append(nv[0]); nv[0]+=1; return nv[0]-1
def row(r,a,b_): r={j:c for j,c in r.items() if abs(c)>1e-13}; H.addRow(max(a,-inf),min(b_,inf),len(r),np.array(list(r),dtype=np.int32),np.array(list(r.values()),float))
for j in range(n): var(P.lb[j],P.ub[j],g[j],j in I)
for r,a,b_ in lin: row(r,a,b_)
for i,t in enumerate(prod):        # McCormick upper bounds of P = q*head
    _,q,L,a,Ld,c_,bb,p=t; qu=P.ub[q]; hl,hu=hmin[i],b[i]+np.where(Hc[i]>0,Hc[i]*u,Hc[i]*l).sum(); hd={Ls[j]:Hc[i,j] for j in range(N) if Hc[i,j]}
    row({p:1.,q:-hu},-inf,0.); r={p:1.,q:-hl}; [r.__setitem__(j,-qu*c) for j,c in hd.items()]; row(r,-inf,qu*(bb-hl))
def hull(i,k,p,xL,xU):              # e_i with k equal pieces
    pass
seg={}; e=[]
K=int(sys.argv[5]) if len(sys.argv)>5 else 4
for i in range(N):
    ei=var(-inf,inf); e.append(ei); gp=D[i]*rg[i]**2/4; k=1 if u[i]-l[i]<1e-9 else int(np.clip(np.ceil(np.sqrt(gp/(.12*rel*LB*4/N))),1,K)); 
    if k==1: row({ei:1.,Ls[i]:-(l[i]+u[i])},-inf,-l[i]*u[i]); continue
    bp=np.linspace(l[i],u[i],k+1); ys=[]; sx={Ls[i]:1.}; se={ei:1.}
    for a,c in zip(bp[:-1],bp[1:]): y=var(0,1,0,True); z=var(0,c); row({z:1.,y:-c},-inf,0); row({z:1.,y:-a},0,inf); sx[z]=-1.; se[z]=-(a+c); se[y]=a*c; ys.append(y)
    row({y:1. for y in ys},1,1); row(sx,0,0); row(se,-inf,0)
ycc=[var(0,inf) for _ in range(N)]; agg={t[7]:pi[i] for i,t in enumerate(prod)}
for i,t in enumerate(prod): agg[t[1]]=agg.get(t[1],0)-pi[i]*b[i]; agg[col[i]]=agg.get(col[i],0)+pi[i]*(hmin[i]-b[i])
for i in range(N): agg[Ls[i]]=agg.get(Ls[i],0)-ql[i]; agg[e[i]]=-D[i]; agg[ycc[i]]=1.
row(agg,-inf,sh)                    # sum pi P <= sum pi b q - sum pi spill (hmin-b) + ql L + sum D e - sum y
nc=0
def cuts(Lv,yv,tol):
    global nc; k=0; z=C@Lv
    for i in range(N):
        if z[i]**2>yv[i]+tol: r={Ls[j]:-2*z[i]*C[i,j] for j in range(N) if abs(C[i,j])>1e-13}; r[ycc[i]]=1.; row(r,-z[i]**2,inf); k+=1
    nc+=k; return k
for f in (0,.5,1): cuts(l+f*(u-l),-np.ones(N),0)
cuts(Lx,-np.ones(N),0); t0=time.time(); tol=.1*rel*LB/N/4
for it in range(60):
    H.run(); assert H.getModelStatus()==highspy.HighsModelStatus.kOptimal,H.getModelStatus(); v=np.array(H.getSolution().col_value); k=cuts(v[Ls],v[ycc],tol)
    if not k: break
lp=-H.getInfo().objective_function_value; print('LP bound',lp,'gap',(lp-LB)/LB,'cuts',nc,'rounds',it,'%.0fs'%(time.time()-t0),'binaries',len(ints),flush=True); assert lp>=LB-1e-6; bd=lp
for j in ints: H.changeColIntegrality(j,highspy.HighsVarType.kInteger)
while time.time()-t0<TL:
    H.setOptionValue('mip_rel_gap',rel/4); H.setOptionValue('time_limit',H.getRunTime()+max(10,TL-(time.time()-t0))); H.run(); inf_=H.getInfo(); bd=min(bd,-inf_.mip_dual_bound); v=np.array(H.getSolution().col_value); print('MILP bound',bd,'gap',(bd-LB)/LB,'value',-inf_.objective_function_value,H.getModelStatus(),'nodes',inf_.mip_node_count,'%.0fs'%(time.time()-t0),flush=True)
    if (bd-LB)<rel*LB or not len(v): break
    if not cuts(v[Ls],v[ycc],tol/3): break
print('final',bd,'listed',LB,'gap',(bd-LB)/LB)
r=rec(nm,float(bd+1e-7*bd),'numeric','telescoping of flow x level: concave form plus separable squares (diagonal from an SDP), piecewise secants, tangent cuts, MILP by HiGHS',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
(nohup .venv/bin/python hydro.py hydroenergy2 3000 3 > runs/hydro2.log 2>&1 &); sleep 30; cat runs/hydro2.log | cut -c1-400; tail -n +6 runs/trainf.log
