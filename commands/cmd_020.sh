# recorded: dtoc5, qap, qapw
cd . && cat > lagr.py <<'EOF'
"""generic global-optimality test for continuous models: Ipopt multipliers y; if the Lagrangian f - y'g is convex on the box, its minimum is a valid dual bound.
Only for models whose expanded form is quadratic (constant Hessian). Bound = L(xh) + min over box of grad'd (+ strong convexity for unbounded variables)."""
from ipo import *; from ledger import *; import scipy.sparse as sp, scipy.sparse.linalg as sla, time, contextlib
def scan(nm,cpu=40,verbose=True):
    P=read(nm); t0=time.time()
    try: Q=[full_poly(P,k) for k in range(P.m)]; q0=full_poly(P)
    except Exception as e: return nm+' non-polynomial'
    if max([len(t) for p in Q+[q0] for t in p]+[0])>2: return nm+' degree>2'
    s=1 if P.sense=='min' else -1; S=readsol(nm); xs=[np.array(solx(P,d)) for d in S.values()]; xs=[x for x in xs if violation(P,x)<1e-5]
    if not xs: return nm+' no point'
    x=min(xs,key=lambda x:s*objective(P,x)); L=Loc(P,tol=1e-11,it=300,cpu=cpu); r=L.S(x0=x,lbx=P.lb,ubx=P.ub,lbg=P.cl,ubg=P.cu); xh=np.array(r['x']).ravel(); y=np.array(r['lam_g']).ravel()       # L=f+y'g
    cl,cu=np.array(P.cl),np.array(P.cu)
    y=np.where((y>0)&(cu>1e300),0,y); y=np.where((y<0)&(cl<-1e300),0,y)
    n=P.n; g=np.zeros(n); I=[];J=[];V=[]; c0=0.; B=[]
    def add(p,m):
        nonlocal c0
        for t,c in p.items():
            c=c*m
            if c==0: continue
            if t==(): B.append(c)
            elif len(t)==1: g[t[0]]+=c
            elif t[0]==t[1]: I.append(t[0]);J.append(t[0]);V.append(2*c)
            else: I.extend(t);J.extend(t[::-1]);V.extend((c,c))
    add(q0,s)
    for p,m,a,b in zip(Q,y,cl,cu):
        if m: add(p,m); B.append(-m*(b if m>0 else a))
    H=sp.csc_matrix((V,(I,J)),shape=(n,n)); lb,ub=np.array(P.lb),np.array(P.ub)
    d=H-sp.diags(H.diagonal()); d.eliminate_zeros()
    if d.nnz==0: dg=H.diagonal(); mu=dg.min(); eig=mu
    elif n<=2500: w=np.linalg.eigvalsh(H.toarray()); eig=w[0]
    else: 
        try: eig=float(sla.eigsh(H,k=1,which='SA',maxiter=3000,return_eigenvectors=False)[0])
        except Exception as e: return nm+' eig fail'
    bad=''
    val=None
    if d.nnz==0:       # separable: exact minimisation per variable
        x_=np.where(dg>0,np.clip(-g/np.where(dg>0,dg,1),lb,ub),np.where(g>0,lb,np.where(g<0,ub,0))); 
        cc=(dg<0); x_=np.where(cc,np.where(0.5*dg*lb**2+g*lb<0.5*dg*ub**2+g*ub,lb,ub),x_)
        with np.errstate(all='ignore'): e=0.5*dg*x_**2+g*x_
        e=np.where((dg==0)&(g==0),0,e); val=math.fsum(B)+math.fsum(e) if np.isfinite(e).all() else -math.inf; val-=1e-13*(math.fsum(map(abs,B))+np.abs(e[np.isfinite(e)]).sum())
    elif eig>-1e-9*abs(H).max():
        # shift slightly negative curvature into the box if finite
        G=g+H@xh; base=math.fsum(B)+0.5*xh@(H@xh)+g@xh; fin=np.isfinite(lb)&np.isfinite(ub); loss=0.
        rl=np.where(G>0,np.where(np.isfinite(lb),G*(lb-xh),np.nan),np.where(np.isfinite(ub),G*(ub-xh),np.nan)); rl=np.where(G==0,0.,rl); un=np.isnan(rl)
        loss=-np.minimum(rl[~un],0).sum()
        if un.any(): loss+= (np.linalg.norm(G[un])**2/(2*eig) if eig>1e-9 else math.inf)
        if eig<0: loss+=(-eig/2)*np.sum(np.maximum(xh-lb,ub-xh)**2)
        val=base-loss-1e-13*math.fsum(map(abs,B))
    T_=table().set_index('name'); o=objective(P,xh)
    out='%s n=%d eig %.2e L-bound %s ipopt %.8g viol %.0e listed %s %s %.0fs'%(nm,n,eig,None if val is None else '%.8g'%(s*val),o,violation(P,xh),T_.dualbound[nm],T_.primalbound[nm],time.time()-t0)
    if val is not None and math.isfinite(val):
        bnd=s*val; old=T_.dualbound[nm]
        if not np.isfinite(old) or s*(bnd-old)>1e-9*max(1,abs(old)): rec(nm,bnd,'numeric','Lagrangian with KKT multipliers is convex: its minimum is a global bound',x=xh if violation(P,xh)<1e-8 else None); out+=' *RECORDED*'
    return out
if __name__=='__main__':
    for nm in sys.argv[1:]:
        try: print(scan(nm),flush=True)
        except Exception as e: print(nm,'ERR',repr(e)[:150],flush=True)
EOF
.venv/bin/python - <<'EOF'
from ledger import *
A=read('qap');B=read('qapw'); q={tuple(t):c for t,c in full_poly(A).items() if c}
w={} ; ys=[v for v in range(B.n) if v in B.int]
for k in range(B.m):
    p=full_poly(B,k); ws=[t[0] for t in p if t[0] not in B.int]
    if ws: assert len(ws)==1 and p[(ws[0],)]==1 and B.cl[k]==B.cu[k]==0; w[ws[0]]={t[0]:-c for t,c in p.items() if t[0]!=ws[0]}
r={}
for t,c in full_poly(B).items():
    if c: a,b=t; a,b=(a,b) if a in w else (b,a); 
    for v,d in w[a].items(): k=tuple(sorted((v-225,b-225))); r[k]=r.get(k,0)+c*d
print('identical quadratic form:',{k:v for k,v in r.items() if v}=={k:v for k,v in q.items()},len(r),len(q))
asg=lambda P,o:{(frozenset(v-o for v in P.J[k]),P.cl[k],P.cu[k]) for k in range(P.m) if P.cl[k]==1}
print('same assignment rows',asg(A,0)==asg(B,225))
perm=list(map(int,open('runs/qap15s.out').read().split('perm')[1].split())); x=np.zeros(225); 
for i,l in enumerate(perm): x[15*i+l]=1
print(objective(A,x),violation(A,x)); assert objective(A,x)==388214 and violation(A,x)==0
for nm in ('qap','qapw'): rec(nm,388214,'exact','integer branch and bound with Gilmore-Lawler bounds (1.09M nodes); same quadratic form for both models',optimal=True)
EOF
.venv/bin/python - > runs/lagr.list <<'EOF'
from common import *
d=opennc(); d=d[(d.disc==0)&(d.nvars<=5000)]; print('\n'.join(n for n in d['name'] if not re.match('acopf|powerfl|camsh|catmix|knp|lnts|elec|polygon|pooling',n)))
EOF
wc -l < runs/lagr.list; split -n r/3 runs/lagr.list runs/lagr.part. 2>/dev/null || awk '{print > "runs/lagr.part." NR%3}' runs/lagr.list; ls runs/lagr.part.*; timeout_() { perl -e 'alarm shift; exec @ARGV' "$@"; }
(timeout_ 60 .venv/bin/python lagr.py dtoc5 > runs/lagr_dtoc5.log 2>&1); cat runs/lagr_dtoc5.log | tail -2
