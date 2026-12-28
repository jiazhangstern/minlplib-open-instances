"""Rigorous check of a storage certificate made by nst.py.   verify.py CERT.pkl TOL THREADS NAME [NAME ...]
 All numbers in the certificate are taken as exact (doubles).  Exact rational arithmetic for psi, spline coefficients, the graph and the final sum; interval branch and bound (chk.cpp) for the node
 functions; ball arithmetic (python-flint) Cholesky for the matrices.  Model data are read from the .nl files and widened by 4 units in the last place."""
import sys,os,pickle,subprocess,struct,time; HERE=os.path.dirname(os.path.abspath(__file__)); W=os.environ.get('WORK',os.path.join(HERE,'deps')); sys.path[:0]=[W+'/work',W+'/prior/scripts',W]
_c=os.getcwd(); cert,tol,thr=sys.argv[1],sys.argv[2],sys.argv[3]; names=sys.argv[4:]; cert=os.path.abspath(cert); os.chdir(W); from nbcert import facts; import numpy as np; from fractions import Fraction as Fr; from flint import arb,arb_mat,ctx
FS=[facts(nm) for nm in names]; os.chdir(_c); ctx.prec=100; t0=time.time(); z=pickle.load(open(cert,'rb')); F=FS[0]; n,T,m=F['n'],F['T'],F['nf']; EPS=Fr(1,2**50)
for X in FS: assert (X['n'],X['T'],X['nf'],X['al'],X['f'])==(n,T,m,F['al'],F['f']) and all(X['G'][i][j]==F['G'][i][j] for i in range(n) for j in range(n))      # same core in all versions
G=[[Fr(v) for v in r] for r in F['G']]; assert all(v>=0 for r in G for v in r) and all((G[i][j]>0)==(G[j][i]>0) for i in range(n) for j in range(n))
wid=lambda v:(v*(1-EPS),v*(1+EPS)); al,cap=F['al'],F['f']; fl,fh=[v*n for v in wid(cap)]; rho=max(Fr(1),max(sum(r) for r in G)*(1+EPS)); fFl,fFh=fl*rho,fh*rho; ah=al*(1+EPS)
def dn(v): x=float(v); return x if Fr(x)<=v else float(np.nextafter(x,-np.inf))
def up(v): x=float(v); return x if Fr(x)>=v else float(np.nextafter(x,np.inf))
kn=[Fr(float(v)) for v in z['kn']]; nb=len(kn)+2; tt=[kn[0]]*4+kn[1:-1]+[kn[-1]]*4; ni=len(kn)-1; assert kn[0]==0 and all(a<b for a,b in zip(kn,kn[1:]))
# exact power form of the cubic B-splines: PB[j][q] = [c3,c2,c1,c0] in u=x-kn[q]
def mul(p,a,b):  # p(u)*(a*u+b), low order first
    r=[Fr(0)]*(len(p)+1)
    for i,c in enumerate(p): r[i]+=c*b; r[i+1]+=c*a
    return r
def basis():
    PB=[[None]*ni for _ in range(nb)]
    for q in range(ni):
        lo,hi=kn[q],kn[q+1]; N={j:[Fr(1)] if tt[j]==lo and tt[j+1]==hi else None for j in range(len(tt)-1)}
        for k in range(1,4):
            M={}
            for j in range(len(tt)-1-k):
                r=[Fr(0)]*(k+1)
                if N[j] is not None and tt[j+k]>tt[j]: d=tt[j+k]-tt[j]; r=[a+b for a,b in zip(r,mul(N[j],1/d,(lo-tt[j])/d))]
                if N[j+1] is not None and tt[j+k+1]>tt[j+1]: d=tt[j+k+1]-tt[j+1]; r=[a+b for a,b in zip(r,mul(N[j+1],-1/d,(tt[j+k+1]-lo)/d))]
                M[j]=r if any(r) else None
            N=M
        for j in range(nb): PB[j][q]=(N[j] or [Fr(0)]*4)[::-1]
    return PB
PB=basis(); g=[Fr(float(v)) for v in z['g']]; U=Fr(1,100); iv=[[Fr(float(v)) for v in e] for e in z['iv']]; vt=[(t,q) for t in range(1,T) for q in range(len(iv[t])-1)]; vid={v:a for a,v in enumerate(vt)}; assert len(g)==1+nb+len(vt)*n*nb
def pw(c): return [[sum((c[j]*PB[j][q][a] for j in range(nb) if PB[j][q][a]),Fr(0)) for a in range(4)] for q in range(ni)]
psi=pw(g[1:1+nb]); blocks=[[psi]*n]+[[pw(g[1+nb+(v*n+i)*nb:1+nb+(v*n+i+1)*nb]) for i in range(n)] for v in range(len(vt))]
def ev(p,x):
    q=max(a for a in range(ni) if kn[a]<=x); u=x-kn[q]; c=p[q]; return ((c[0]*u+c[1])*u+c[2])*u+c[3]
# 1. psi convex on [0,1.2]: psi'' is piecewise linear
for q in range(ni): u=kn[q+1]-kn[q]; assert 2*psi[q][1]>=0 and 6*psi[q][0]*u+2*psi[q][1]>=0,'psi not convex'
# 2. the graph covers every sequence k_1>=...>=k_T with KLO<=k_T<=KTOP and falls of at most a*cap*rho
KLO=iv[-1][0]; drop=ah*cap*(1+EPS)*rho; E={(a['t'],a['q'],a['q2']):a for a in z['act']}; assert len(E)==len(z['act'])
_c=[iv[t][-1]-(T-1-t)*drop for t in range(T) if iv[t][-1]<Fr(12,10)*rho]; KTOP=min(_c) if _c else Fr(12,10)*rho      # the slices hold every sequence with KLO<=k_T<=KTOP (then k_t<=KTOP+(T-t)*drop); KTOP=1.2 rho: all k_T
for t in range(T): assert iv[t][0]<=KLO and iv[t][-1]>=min(Fr(12,10)*rho,KTOP+(T-1-t)*drop) and all(a<b for a,b in zip(iv[t],iv[t][1:]))
assert KTOP>KLO
for t in range(T):
    for q in range(len(iv[t])-1):
        if t==T-1: a=E[t,q,-1]; assert Fr(a['k0'])<=iv[t][q] and Fr(a['k1'])>=iv[t][q+1]; continue
        for q2 in range(len(iv[t+1])-1):
            a0=max(iv[t][q],iv[t+1][q2]); a1=min(iv[t][q+1],iv[t+1][q2+1]+drop)
            if (t,q,q2) in E: a=E[t,q,q2]; assert Fr(a['k0'])<=a0 and Fr(a['k1'])>=a1
            else: assert a1<a0 or (a1==a0 and (a1==iv[t][q+1] and q<len(iv[t])-2 or a1==iv[t+1][q2+1]+drop and q2<len(iv[t+1])-2)),('edge missing',t,q,q2,float(a0),float(a1))      # pieces are half open [lo,hi) except the last, so a common end point alone is no transition
# 3. node functions
ne=len(z['act']); C=np.zeros((len(blocks),n,ni,4,2))
for v,b in enumerate(blocks):
    if v==0: C[0]=np.array([[(dn(c),up(c)) for c in r] for r in psi])[None]; continue
    for i in range(n): C[v,i]=[[(dn(c),up(c)) for c in r] for r in b[i]]
IA,IB=np.triu_indices(4); Q=np.zeros((ne,n,4,4)); ei=[];ek=[]
for e,a in enumerate(z['act']): y=np.asarray(a['x'][:10*n],float).reshape(n,10); Q[e][:,IA,IB]=y; Q[e][:,IB,IA]=y; t=a['t']; ei.append((int(t==T-1),0 if t==0 else 1+vid[t,a['q']],0 if t==T-1 else 1+vid[t+1,a['q2']])); ek.append((a['k0'],a['k1']))
fn=cert+'.bin'; f=open(fn,'wb'); f.write(struct.pack('4i',ne,n,len(blocks),ni)); f.write(np.array([float(v) for v in z['kn']]).tobytes()); f.write(np.array([up(Fr(12,10)),dn(wid(al)[0]/n),up(wid(al)[1]/n),dn(Fr(100,n)),up(Fr(100,n)),dn(fl),up(fh),dn(fFl),up(fFh),0.]).tobytes()); f.write(C.tobytes()); f.write(np.array(ei,np.int32).tobytes()); f.write(np.array(ek,float).tobytes()); f.write(Q.tobytes()); f.close()
r=subprocess.run([os.path.join(HERE,'chk'),fn,fn+'.out',tol,thr],capture_output=True,text=True); print(r.stdout.strip(),r.stderr.strip(),'%.0fs'%(time.time()-t0),flush=True); assert r.returncode==0; v=np.fromfile(fn+'.out').reshape(ne,n); os.remove(fn); os.remove(fn+'.out'); np.save(cert+'.v.npy',v)
# 4. matrices  C*oo - sum U_iQ_iU_i' - mu(oo-hh) + eps*I >= 0;  on the feasible set w'w <= f*n+1
af=lambda x:arb(x.numerator)/arb(x.denominator); Gb=[[arb(af(G[i][j]).mid(),float(G[i][j])*2.**-50) if G[i][j] else arb(0) for j in range(n)] for i in range(n)]; sh=[]
def pd(M):      # ball Cholesky (LDL'), True only if every pivot is certainly positive
    k=M.nrows(); A=[[M[i,j] for j in range(k)] for i in range(k)]
    for a in range(k):
        p=A[a][a]
        if not p>0: return False
        for i in range(a+1,k):
            l=A[i][a]/p
            for j in range(a+1,i+1): A[i][j]-=l*A[j][a]
    return True
Uf=np.array([[None]*(4*n) for _ in range(n+1)],object)
for i in range(n):
    for r_ in range(n): Uf[r_,4*i]=arb(1)/n; Uf[r_,4*i+1]=arb(int(r_==i)); Uf[r_,4*i+2]=10*(Gb[i][r_]-int(r_==i)); Uf[r_,4*i+3]=arb(0)
    Uf[n,4*i]=arb(0); Uf[n,4*i+1]=arb(0); Uf[n,4*i+2]=arb(0); Uf[n,4*i+3]=arb(1)
UM=arb_mat(n+1,4*n,[Uf[a,b] for a in range(n+1) for b in range(4*n)])
for e,a in enumerate(z['act']):
    QM=arb_mat(n+1,4*n)
    QB=arb_mat(4*n,4*n)
    for i in range(n):
        for p in range(4):
            for q in range(4): QB[4*i+p,4*i+q]=arb(float(Q[e,i,p,q]))
    S=UM*QB*UM.transpose(); mu=max(0.,float(a['x'][-1])); c=arb(float(z['g'][0])) if a['t']==0 else arb(0); eps=0.
    while True:
        M=arb_mat(n+1,n+1)
        for i in range(n+1):
            for j in range(n+1):
                x=-(S[i,j]+S[j,i])/2
                if i<n and j<n: x+=(c-arb(mu))/(n*n)
                if i==j==n: x+=arb(mu)
                if i==j: x+=arb(eps)
                M[i,j]=x
        if pd(M): break
        eps=max(1e-9,eps*4); assert eps<1.
    sh.append(Fr(eps)*(fh*n+1))
print('largest matrix shift',float(max(sh)),'%.0fs'%(time.time()-t0),flush=True)
# 5. push the excess backwards and add up
upv={}
for t in range(T-1,-1,-1):
    for e,a in enumerate(z['act']):
        if a['t']==t: k=(t,a['q'] if t else -1); x=sum((Fr(float(q)) for q in v[e]),Fr(0))+sh[e]+(upv[t+1,a['q2']] if t<T-1 else 0); upv[k]=max(upv.get(k,x),x)
D0=al*(T-1)/m; val=min(ev(psi,D0*(1-EPS))-0,ev(psi,D0))   # D0 with its rounding: psi convex, take the smaller end minus a slope term
slope=max(abs(3*psi[q][0]*(kn[q+1]-kn[q])**2+2*psi[q][1]*(kn[q+1]-kn[q])+psi[q][2])+abs(psi[q][2]) for q in range(ni)); val=ev(psi,D0)-slope*D0*EPS
B=U*(g[0]-m*(val-ev(psi,Fr(0)))+upv[0,-1]); R=max(B,KLO); s=up(R*10**9)/10**9; R9=Fr(-((-R.numerator*10**9)//R.denominator),10**9)
print('PROVED (interval arithmetic): k_T <= %.9f'%float(R9),'' if KTOP>=Fr(12,10)*rho else 'or k_T > %.12f'%dn(KTOP),'for',names,'certificate value %.9f KLO %.6f node excess %.3e'%(float(B),float(KLO),float(U*upv[0,-1])),'%.0fs'%(time.time()-t0))
