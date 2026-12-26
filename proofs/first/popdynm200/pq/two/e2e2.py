"""e2e2.py model.nl dir NE [points per case] : for the case split, dir/A_NE.npz and dir/B1..B8 as in dir; random feasible points of the ORIGINAL model file (own small .nl reader): constraint residuals, and objective - bound against the sum of the 8 link forms of the certificate"""
import sys, numpy as np, re
L=[l.split('#')[0].strip() for l in open(sys.argv[1])]; nv,nc=map(int,L[1].split()[:2]); NE=int(sys.argv[3])
seg={}; k=10
while k<len(L):
    m=re.match(r'^([bxrCOkJG])(\d*)',L[k])
    if not m: k+=1; continue
    j=k+1; n={'b':nv,'r':nc,'k':nv-1}.get(m[1]); n=int(L[k][1:].split()[0]) if m[1]=='x' else int(L[k].split()[1]) if m[1] in 'JG' else n
    if n is None:
        while j<len(L) and L[j] and L[j][0] in 'onv0123456789': j+=1
    else: j=k+1+n
    seg[(m[1],int(m[2]) if m[1] in 'COJG' else 0)]=L[k+1:j] if m[1] not in 'O' else L[k+1:j]; k=j
def ev(t,x):
    def go(i):
        c=t[i]
        if c[0]=='n': return float(c[1:]),i+1
        if c[0]=='v': return x[int(c[1:])],i+1
        op=int(c[1:]); 
        if op==16: a,i=go(i+1); return -a,i
        if op==54:
            n=int(t[i+1]); i+=2; s=0.
            for _ in range(n): a,i=go(i); s+=a
            return s,i
        a,i=go(i+1); b,i=go(i); return (a+b if op==0 else a-b if op==1 else a*b if op==2 else a**b if op==5 else 1/0),i
    v,i=go(0); assert i==len(t); return v
J={i:[(int(a),float(b)) for a,b in (q.split() for q in seg[('J',i)])] for i in range(nc)}; G=[(int(a),float(b)) for a,b in (q.split() for q in seg[('G',0)])]; rhs=[float(q.split()[1]) for q in seg[('r',0)]]
f=lambda x:ev(seg[('O',0)],x)+sum(c*x[i] for i,c in G); con=lambda x:np.array([ev(seg[('C',i)],x)+sum(c*x[j] for j,c in J[i])-rhs[i] for i in range(nc)])
sys.path[:0]=['pq','pq/pq']; from pq import maps; import os; from collections import defaultdict
CE={c:np.load(f) for c in ['A']+['B%d'%j for j in range(1,9)] for f in [sys.argv[2]+'/%s_%d.npz'%(c,NE)] if os.path.exists(f)}; print('certificates',list(CE)); d=next(iter(CE.values())); Y=d['Y']; h=10./NE; r=(2*NE)**.5; rng=np.random.default_rng(3); CUT=28/32
def Qf(F,s,x): z=np.r_[1.,x]; return z@F[s-1]@z
import scipy.sparse as sp, scipy.sparse.linalg as sla
# the model file is linear in the states once the 15 rates are fixed: solve it for given rates and initial counts, with the file's own rows
def solve(rate,c0):
    x=np.zeros(nv); x[800*NE//50:800*NE//50+15]=rate; z=8*2*NE; ini=np.arange(z+15,z+23); fixed=np.r_[np.arange(z,z+15),ini]; x[z:z+15]=rate; x[ini]=c0; free=np.setdiff1d(np.arange(nv),fixed); pos=-np.ones(nv,int); pos[free]=np.arange(len(free)); b0=con(x); R=[];C=[];D=[]
    for i in range(nc):
        co=defaultdict(float)
        for j,c in J[i]: co[j]+=c
        t=seg[('C',i)]
        if t!=['n0']:
            vs={int(q[1:]) for q in t if q[0]=='v'}
            for j in vs:
                if pos[j]>=0: y=x.copy(); y[j]=1.; co[j]+=ev(t,y)-ev(t,x)
        for j,c in co.items():
            if pos[j]>=0: R.append(i);C.append(pos[j]);D.append(c)
    A=sp.csc_matrix((D,(R,C)),shape=(nc,len(free))); assert A.shape[0]==A.shape[1],A.shape; x[free]=-sla.spsolve(A,b0); return x
g0=np.array([.692,.80768,.46535,.47108,.48217,.64376,.54229]); m0=np.array([.27431,.10251,.24818,.10718,.00141,0,.31998,.43919])
np_=int(sys.argv[4]) if len(sys.argv)>4 else 3
for case in CE:
    F=CE[case]['F']; v=float(CE[case]['v']); j=int(case[1:]) if case[0]=='B' else 99
    for q in range(np_):
        w=0. if q==0 else 1.; g=g0*np.exp(w*rng.normal(0,.7,7)); m=np.maximum(m0,1e-3*w)*np.exp(w*rng.normal(0,.7,8)); c0=(Y[0]*1e4)*(1+w*rng.normal(0,.5,8))
        if j<9:
            z=np.exp(rng.uniform(np.log(7.01),np.log(3000)))/h; u=rng.random() if j<8 else 0.; 
            if j<8: g[j-1]=z*(1-.1*u*w)
            m[j-1]=z-(g[j-1] if j<8 else 0.)
            if m[j-1]<0: m[j-1]=0
            for i in range(j+1,9):
                if w and rng.random()<.4: z=np.exp(rng.uniform(np.log(1),np.log(3000)))/h; m[i-1]=.05*z; g[i-1:i]=.95*z
        k=np.r_[g,0]+m; tau=k*h/(1+k*h); own='A' if (tau<=CUT).all() else 'B%d'%(1+np.argmax(tau>CUT)); assert own==case,(own,case); x=solve(np.r_[g,m],c0); res=abs(con(x)).max(); obj=f(x); xs=np.zeros(2*NE); s=0.; lo=9.
        for st in range(1,9):
            Cu,Cb,Ou,Ob=maps(tau[st-1],NE); th=g[st-2]/k[st-2] if st>1 else 0.; un=xs*th; cc=c0[st-1]/1e4; out=Cu@un+Cb*cc/r; o=Ou@un*r+Ob*cc-Y[:,st-1]; link=o@o+(Qf(F,st,out) if st<8 else 0.)-(Qf(F,st-1,xs) if st>1 else v); lo=min(lo,link); s+=link; xs=out
        print(case,'point',q,'largest tau %.4f'%tau.max(),'model residual %.1e'%res,'objective %.6g'%obj,'difference to bound + sum of links, relative %.1e'%((obj-1e5*(v+s))/obj),'smallest link %.2e'%lo,'OK' if lo>-1e-10*max(1,obj/1e5) and abs(obj-1e5*(v+s))<1e-7*obj and obj>1e5*v else 'PROBLEM')
