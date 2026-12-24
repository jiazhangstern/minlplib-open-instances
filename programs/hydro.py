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
pass
l=np.array([P.lb[j] for j in Ls],float); u=np.array([P.ub[j] for j in Ls],float)
def headrange(): return b+np.where(Hc>0,Hc*l,Hc*u).sum(1), b+np.where(Hc>0,Hc*u,Hc*l).sum(1)
for rd in range(4):                # bound tightening on the linear part + McCormick caps + objective >= listed value
    B_=highspy.Highs(); B_.setOptionValue('output_flag',False); B_.setOptionValue('threads',TH); w0_=(u-l).sum(); h0,h1=headrange(); assert (h0>0).all(); inf=highspy.kHighsInf
    for j in range(n): lo,hi=(l[posL[j]],u[posL[j]]) if j in posL else (P.lb[j],P.ub[j]); B_.addVar(max(lo,-inf),min(hi,inf))
    def br(r,a,c): B_.addRow(max(a,-inf),min(c,inf),len(r),np.array(list(r),dtype=np.int32),np.array(list(r.values()),float))
    for r,a,c in lin: br(r,a,c)
    br({j:g[j] for j in range(n) if g[j]},LB,inf)
    for i,t in enumerate(prod):
        _,q,L,a,Ld,c_,bb,p=t; qu=P.ub[q]; br({p:1.,q:-h1[i]},-inf,0.); r={p:1.,q:-h0[i]}
        for j in range(N):
            if Hc[i,j]: r[Ls[j]]=-qu*Hc[i,j]
        br(r,-inf,qu*(bb-h0[i])); br({p:1.,q:-h0[i]},0.,inf); r={p:1.,q:-h1[i]}
        for j in range(N):
            if Hc[i,j]: r[Ls[j]]=-qu*Hc[i,j]
        br(r,qu*(bb-h1[i]),inf)
    for i in range(N):
        for sg_ in (1,-1):
            if u[i]-l[i]<1e-7: continue
            B_.changeColCost(Ls[i],float(sg_)); B_.run(); assert B_.getModelStatus()==highspy.HighsModelStatus.kOptimal; z=sg_*B_.getInfo().objective_function_value; B_.changeColCost(Ls[i],0.)
            if sg_>0: l[i]=max(l[i],z-1e-6)
            else: u[i]=min(u[i],z+1e-6)
    assert (X[Ls]>=l-1e-5).all() and (X[Ls]<=u+1e-5).all(); print('  tightening',rd,'total level range',w0_,'->',(u-l).sum(),flush=True)
    if (u-l).sum()>.97*w0_: break
_u=np.array([P.ub[j] for j in Ls]); hmin=b+np.where(Hc>0,Hc*l,Hc*u).sum(1); assert (hmin>0).all()
Q=(W*pi[:,None]).T@Hc; Q=.5*(Q+Q.T); ql=Hc.T@(pi*w0)                                 # sum pi w (h L) = L'QL + ql L
x=X; Lx=x[Ls]; w=W@Lx+w0; assert abs(w-(x[qs]+x[[col[i] for i in range(N)]])).max()<1e-6; lhs=(pi*w*(Hc@Lx)).sum(); assert abs(lhs-(Lx@Q@Lx+ql@Lx))<1e-5*abs(lhs)+1e-3
print(nm,'listed',LB,'viol',violation(P,X),'levels',N,'spill in listed point',x[[col[i] for i in range(N)]].sum(),flush=True)
# ---- D: min sum D_i w_i^2, diag(D)-Q psd
rg=np.maximum(u-l,1e-3); sc=1/rg; Qs=Q/np.outer(sc,sc); iu=[(i,j) for j in range(N) for i in range(j+1)]; r2=np.sqrt(2); sm=abs(Qs).max(); svec=np.array([Qs[i,j]*(1 if i==j else r2) for i,j in iu])/sm
G1=sparse.csc_matrix(([-1.]*N,([k for k,(i,j) in enumerate(iu) if i==j],range(N))),shape=(len(iu),N)); G2=-sparse.identity(N,format='csc'); st=clarabel.DefaultSettings(); st.verbose=False
sol=clarabel.DefaultSolver(sparse.csc_matrix((N,N)),np.ones(N),sparse.vstack([G1,G2]).tocsc(),np.r_[-svec,np.zeros(N)],[clarabel.PSDTriangleConeT(N),clarabel.NonnegativeConeT(N)],st).solve(); D=np.maximum(np.array(sol.x),0)*sm; mm=np.linalg.eigvalsh(np.diag(D)-Qs)[0]; D+=max(0,-mm)*1.01+1e-10*sm; D=D*sc*sc; R=np.diag(D)-Q
ev,U=np.linalg.eigh(R); print('SDP',sol.status,'min eig',ev[0],'separable gap at root (one piece)',(D*rg**2/4).sum(),'largest',np.sort(D*rg**2/4)[-6:].round(1),flush=True); assert ev[0]>-1e-13*ev[-1]
C=np.linalg.cholesky(R+1e-12*ev[-1]*np.eye(N)).T; sh=1e-12*ev[-1]*(np.maximum(abs(l),abs(u))**2).sum(); print('Cholesky shift allowance',sh); assert np.linalg.norm(C.T@C-R)<1e-6*ev[-1]
H=highspy.Highs(); inf=highspy.kHighsInf; H.setOptionValue('output_flag',False); H.setOptionValue('threads',TH); H.setOptionValue('log_file','runs/%s_highs.log'%nm); H.setOptionValue('output_flag',True); H.setOptionValue('log_to_console',False); nv=[0]; ints=[]
def var(a,b_,c=0.,z=False): H.addVar(max(a,-inf),min(b_,inf)); H.changeColCost(nv[0],-c); z and ints.append(nv[0]); nv[0]+=1; return nv[0]-1
def row(r,a,b_): r={j:c for j,c in r.items() if abs(c)>1e-13}; H.addRow(max(a,-inf),min(b_,inf),len(r),np.array(list(r),dtype=np.int32),np.array(list(r.values()),float))
for j in range(n): var(l[posL[j]] if j in posL else P.lb[j],u[posL[j]] if j in posL else P.ub[j],g[j],j in I)
for r,a,b_ in lin: row(r,a,b_)
for i,t in enumerate(prod):        # McCormick upper bounds of P = q*head
    _,q,L,a,Ld,c_,bb,p=t; qu=P.ub[q]; hl,hu=hmin[i],b[i]+np.where(Hc[i]>0,Hc[i]*u,Hc[i]*l).sum(); hd={Ls[j]:Hc[i,j] for j in range(N) if Hc[i,j]}
    row({p:1.,q:-hu},-inf,0.); r={p:1.,q:-hl}; [r.__setitem__(j,-qu*c) for j,c in hd.items()]; row(r,-inf,qu*(bb-hl)); row({p:1.,q:-hl},0.,inf); r={p:1.,q:-hu}; [r.__setitem__(j,-qu*c) for j,c in hd.items()]; row(r,qu*(bb-hu),inf)
def hull(i,k,p,xL,xU):              # e_i with k equal pieces
    pass
seg={}; e=[]
K=int(sys.argv[5]) if len(sys.argv)>5 else 12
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
cuts(Lx,-np.ones(N),0); 
import casadi as ca
def polish(v):                     # fix the on/off plan of the MILP point, optimise flows, levels and spill in the true model
    global LB,X
    y=v[:n].copy(); y[list(I)]=np.round(y[list(I)]); q_=y[qs]; tr=q_*(Hc@y[Ls]+b); y0=y.copy(); y0[[t[7] for t in prod]]=tr; print('   MILP plan evaluated in the true model:',objective(P,list(y0)),'violation',violation(P,list(y0)))
    z=ca.SX.sym('z',n); G=[];gl=[];gu=[]
    for r,a,c in lin: G.append(sum(cc*z[j] for j,cc in r.items())); gl.append(a); gu.append(c)
    for i,t in enumerate(prod): G.append(z[t[7]]-z[t[1]]*(sum(float(Hc[i,j])*z[Ls[j]] for j in range(N) if Hc[i,j])+float(b[i]))); gl.append(0.); gu.append(0.)
    lo=np.array(P.lb,float); hi=np.array(P.ub,float); lo[list(I)]=hi[list(I)]=y[list(I)]
    S=ca.nlpsol('S','ipopt',{'x':z,'f':-ca.dot(ca.DM(g),z)/1e3,'g':ca.vertcat(*G)},{'ipopt.print_level':0,'print_time':0,'ipopt.tol':1e-10,'ipopt.constr_viol_tol':1e-10,'ipopt.bound_relax_factor':0.,'ipopt.fixed_variable_treatment':'make_parameter'}); sol_=S(x0=y0,lbx=lo,ubx=hi,lbg=gl,ubg=gu); x_=np.array(sol_['x']).ravel(); x_[list(I)]=y[list(I)]
    o_,vv=objective(P,list(x_)),violation(P,list(x_)); print('   polished',S.stats()['return_status'],o_,'violation',vv,'listed/best',LB,flush=True)
    if vv<1e-7 and o_>LB+1e-6: LB=o_; X=x_
hu_=headrange()[1]; ns=[1]*N; cap=np.array([P.ub[t_[7]] for t_ in prod])
def chord(i,k):                    # q <= cap/head: chord on k head segments
    q=prod[i][1]; bp=np.linspace(hmin[i],hu_[i],k+1); C_=cap[i]*(1+1e-9)
    if k==1: be=-C_/(bp[0]*bp[1]); r={q:1.}; [r.__setitem__(Ls[j],-be*Hc[i,j]) for j in range(N) if Hc[i,j]]; row(r,-inf,C_/bp[0]-be*bp[0]+be*b[i]); return
    sq={q:1.}; sh_={}; sy={}
    for a,c in zip(bp[:-1],bp[1:]): be=-C_/(a*c); y=var(0,1); H.changeColIntegrality(y,highspy.HighsVarType.kInteger); z=var(0,c); row({z:1.,y:-c},-inf,0); row({z:1.,y:-a},0,inf); sq[z]=-be; sq[y]=-(C_/a-be*a); sh_[z]=-1.; sy[y]=1.
    for j in range(N):
        if Hc[i,j]: sh_[Ls[j]]=Hc[i,j]
    row(sy,1,1); row(sq,-inf,0); row(sh_,-b[i],-b[i])
def headsplit(v):
    k=0
    for i,t in enumerate(prod):
        ex=v[t[1]]*(Hc[i]@v[Ls]+b[i])-cap[i]
        if ex>2e-2 and ns[i]<24 and hu_[i]-hmin[i]>1e-6: ns[i]=3 if ns[i]==1 else 2*ns[i]; chord(i,ns[i]); k+=1
    return k
for i in range(N): chord(i,1)
t0=time.time(); tol=.1*rel*LB/N/4
for it in range(60):
    H.run(); assert H.getModelStatus()==highspy.HighsModelStatus.kOptimal,H.getModelStatus(); v=np.array(H.getSolution().col_value); k=cuts(v[Ls],v[ycc],tol)
    if not k: break
lp=-H.getInfo().objective_function_value; print('LP bound',lp,'gap',(lp-LB)/LB,'cuts',nc,'rounds',it,'%.0fs'%(time.time()-t0),'binaries',len(ints),flush=True); assert lp>=LB-1e-6; bd=lp
for j in ints: H.changeColIntegrality(j,highspy.HighsVarType.kInteger)
while time.time()-t0<TL:
    H.setOptionValue('mip_rel_gap',rel/4); H.setOptionValue('time_limit',H.getRunTime()+max(10,TL-(time.time()-t0))); H.run(); inf_=H.getInfo(); bd=min(bd,-inf_.mip_dual_bound); v=np.array(H.getSolution().col_value); print('MILP bound',bd,'gap',(bd-LB)/LB,'value',-inf_.objective_function_value,H.getModelStatus(),'nodes',inf_.mip_node_count,'%.0fs'%(time.time()-t0),flush=True)
    if len(v): polish(v)
    if (bd-LB)<rel*LB or not len(v): break
    dv=[(round(float(v[q_]*(Hc[i]@v[Ls]+b[i])-v[p_]),2),round(float(v[p_]),2),round(float(v[q_]),3),round(float(P.ub[q_]),3),qs.index(q_)//24,qs.index(q_)%24,round(float(hu_[i]-hmin[i]),2),round(float(hmin[i]),1)) for i,(q_,p_) in enumerate((t_[1],t_[7]) for t_ in prod)]; dv.sort(key=lambda z:-abs(z[0])); print('   true-P minus P, P, q, qmax, res, hour, head range, head min',dv[:7],'sum over',sum(pi[i]*(v[t_[1]]*(Hc[i]@v[Ls]+b[i])-v[t_[7]]) for i,t_ in enumerate(prod)))
    k1=cuts(v[Ls],v[ycc],tol/3); k2=headsplit(v); print('   added cuts',k1,'head splits',k2,flush=True)
    if not k1 and not k2: break
print('final',bd,'listed',LB,'gap',(bd-LB)/LB)
r=rec(nm,float(bd+1e-7*bd),'numeric','telescoping of flow x level: concave form plus separable squares (diagonal from an SDP), piecewise secants, tangent cuts, MILP by HiGHS',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
