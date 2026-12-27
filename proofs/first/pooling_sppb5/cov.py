"""Lower bound on the number of pools for loss<=EPS.  Relaxation: at most N identical pools, each one rank-one flow x y^T (mix x, deliveries y, sum y<=CAP, x_i*y_t<=h_it), all together satisfy the blending LP with loss<=EPS.
Dantzig-Wolfe master over such columns, plus cover cuts.  For a set of flows with total >= b in every relaxed solution and at most c per pool: with k=ceil(b/c)-1 and r=b-k*c, sum over pools of min(1, flow/r) >= k+1.
Pricing here is heuristic (alternating exact steps from many starts): the printed value is an ESTIMATE from above of the relaxation's value."""
import sys,time,pickle
from agg import *; import numba as nb
CAP=186.; PEN=10.
@nb.njit(cache=True)
def fill(P,Sg,B,w,h,cap,z,Ts,Tr):           # best z>=0, sum z<=cap, for sum_{a,b} [P[a,b] w_a z_b + sum_c Sg_c min(1, w_a z_b/B_c)] with w_a z_b<=h[a,b]; one term per entry (single-pair cuts)
    A,T=P.shape; n=0; W=w.sum(); sl=np.empty(T*(A+2)); ln=np.empty(T*(A+2)); ix=np.empty(T*(A+2),np.int64)
    for b in range(T):
        u=cap; s0=0.; m=0; bp=np.empty(A+1); bs=np.empty(A+1)
        for a in range(A):
            if w[a]>1e-12:
                s0+=P[a,b]*w[a]
                if h[a,b]/w[a]<u: u=h[a,b]/w[a]
                if Sg[a,b]>0: s=Sg[a,b]*w[a]/B[a,b]; s0+=s; bp[m]=B[a,b]/w[a]; bs[m]=s; m+=1
        if Ts[b]>0 and W>1e-9: s0+=Ts[b]*W/Tr[b]; bp[m]=Tr[b]/W; bs[m]=Ts[b]*W/Tr[b]; m+=1
        o=np.argsort(bp[:m]); lo=0.; s=s0
        for q in range(m+1):
            e=min(bp[o[q]],u) if q<m else u
            if e>lo and s>0: sl[n]=s; ln[n]=e-lo; ix[n]=b; n+=1; lo=e
            elif e>lo: break
            if q<m: s-=bs[o[q]]
    o=np.argsort(-sl[:n]); r=cap; z[:]=0; v=0.
    for q in o:
        a=min(ln[q],r); z[ix[q]]+=a; v+=a*sl[q]; r-=a
        if r<=1e-12: break
    return v
@nb.njit(cache=True)
def alt(P,Sg,B,h,cap,x,it,Ts,Tr):
    S,T=P.shape; y=np.zeros(T); Q=P.T.copy(); z0=np.zeros(S); z1=np.ones(S); best=-1.; bx=x.copy(); by=y.copy()
    for k in range(it):
        v=fill(P,Sg,B,x,h,cap,y,Ts,Tr)
        if v<=best+1e-10: break
        best=v; bx[:]=x; by[:]=y
        for t in range(T): Q[t]=P[:,t]+(Ts[t]/Tr[t] if (Ts[t]>0 and y[t]*x.sum()<Tr[t]) else 0.)
        fill(Q,Sg.T,B.T,y,h.T,1.,x,z0,z1)
        if x.sum()<=0: break
    return best,bx,by
@nb.njit(cache=True)
def price(P,Sg,B,h,cap,ns,seed,X0,it,Ts,Tr):
    np.random.seed(seed); S,T=P.shape; n0=X0.shape[0]; V=np.full(n0+ns,-1.); XX=np.zeros((n0+ns,S)); YY=np.zeros((n0+ns,T))
    for k in range(n0+ns):
        if k<n0: x=X0[k].copy()
        else:
            x=np.zeros(S); t=np.random.randint(0,T); u=np.random.random()
            if u<.65:
                for s in range(S):
                    if np.random.random()<.6 and (P[s,t]>-.05 or Sg[s,t]>0): x[s]=h[s,t]*np.random.random()
            else:
                for j in range(np.random.randint(1,5)): x[np.random.randint(0,S)]=np.random.random()
            if x.sum()<=0: x[np.random.randint(0,S)]=1.
            x/=x.sum()
        v,a,b=alt(P,Sg,B,h,cap,x,it,Ts,Tr); V[k]=v; XX[k]=a; YY[k]=b
    return V,XX,YY
class COV:
    def __init__(s,g,R,eps,Tl={},cap=CAP):       # R[k]=(lo,hi) for every flow of the blending LP
        s.g=g; a=s.a=g.a; s.eps=eps; s.cap=cap; s.kf=-np.ones((a.nS,a.nT),int); s.h=np.zeros((a.nS,a.nT)); s.lo=np.zeros((a.nS,a.nT)); zp=set(g.zp)
        for k in range(g.nf): i,t=g.P[k]; s.kf[i,t]=k; s.h[i,t]=R[k][1]+1e-6 if R[k][1]>1e-9 else 0.; s.lo[i,t]=max(R[k][0]-1e-6,0.)
        nM=g.M.shape[0]; M=sp.vstack([g.M,sp.csr_matrix(g.c[None]),sp.hstack([sp.identity(g.nf),sp.csr_matrix((g.nf,g.n-g.nf))])]).tocsc(); H=s.H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=g.n; lp.num_row_=M.shape[0]; lp.col_cost_=np.zeros(g.n); lp.col_lower_=np.array([max(R[k][0]-1e-6,0.) for k in range(g.n)]); lp.col_upper_=np.array([R[k][1]+1e-6 for k in range(g.n)]); lo=np.full(M.shape[0],-1e30); lo[nM+1:]=0.; lp.row_lower_=lo; lp.row_upper_=np.r_[g.u,LB+eps,np.zeros(g.nf)]; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp); s.rl=nM+1
        for k in range(g.nf):
            for sg in (1.,-1.): H.addCol(PEN,0.,1e30,1,np.array([s.rl+k],np.int32),np.array([sg]))
        s.n0=g.n+2*g.nf; s.B=np.ones((a.nS,a.nT)); s.cut=-np.ones((a.nS,a.nT),int); nr=H.getNumRow()
        for i in range(a.nS):
            for t in range(a.nT):
                if s.lo[i,t]>.05: s.B[i,t]=s.lo[i,t]; H.addRow(1.,1e30,1,np.array([s.n0],np.int32) if 0 else np.zeros(0,np.int32),np.zeros(0)) if 0 else None; s.cut[i,t]=nr; nr+=1; H.addRow(1.,1e30,0,np.zeros(0,np.int32),np.zeros(0))
        for i,t in zip(*np.where(s.cut>=0)): H.addCol(PEN,0.,1e30,1,np.array([s.cut[i,t]],np.int32),np.ones(1)); s.n0+=1
        s.Ts=np.zeros(a.nT); s.Tr=np.ones(a.nT); s.tcut=-np.ones(a.nT,int)
        for t,b in Tl.items():          # b = least pooled flow into terminal t
            k=int(np.ceil(b/cap-1e-9))-1; s.Tr[t]=b-k*cap; s.tcut[t]=H.getNumRow(); H.addRow(float(k+1),1e30,0,np.zeros(0,np.int32),np.zeros(0)); H.addCol(PEN,0.,1e30,1,np.array([s.tcut[t]],np.int32),np.ones(1)); s.n0+=1
        s.cols=[]; s.X0=np.eye(a.nS)
        for i in range(a.nS): x=np.eye(a.nS)[i]; v,bx,by=alt(np.ones_like(s.h),np.zeros_like(s.h),s.B,s.h,cap,x.copy(),1,s.Ts,s.Tr); s.add(bx,by)
        for t in range(a.nT):
            c=s.h[:,t]
            if c.sum()>.1: y=np.zeros(a.nT); y[t]=min(cap,c.sum()); s.add(c/c.sum(),y)
    def add(s,x,y):
        w=np.outer(x,y); w=np.minimum(w,s.h); i,t=np.where(w>1e-10); k=s.kf[i,t]; assert (k>=0).all(); r=[*(s.rl+k)]; v=[*(-w[i,t])]
        for i_,t_ in zip(i,t):
            if s.cut[i_,t_]>=0: r.append(s.cut[i_,t_]); v.append(min(1.,w[i_,t_]/s.B[i_,t_]))
        for t_ in np.where(s.tcut>=0)[0]:
            f=w[:,t_].sum()
            if f>1e-10: r.append(s.tcut[t_]); v.append(min(1.,f/s.Tr[t_]))
        o=np.argsort(r); s.H.addCol(1.,0.,1e30,len(r),np.array(r,np.int32)[o],np.array(v,float)[o]); s.cols.append((x,y))
    def solve(s,tl=60.,seed=0,ns=600,log=False,stop=None):
        t0=time.time(); it=0; a=s.a; H=s.H; st=highspy.HighsModelStatus.kOptimal
        while True:
            it+=1; H.run()
            if H.getModelStatus()!=st: H.clearSolver(); H.run()
            if H.getModelStatus()!=st: return None
            v=H.getInfo().objective_function_value; S_=H.getSolution(); d=np.array(S_.row_dual); xx=np.array(S_.col_value); P=np.full((a.nS,a.nT),-1e3); ok=s.kf>=0; P[ok]=-d[s.rl+s.kf[ok]]; Sg=np.zeros((a.nS,a.nT)); c=s.cut>=0; Sg[c]=np.maximum(d[s.cut[c]],0); Ts=np.zeros(a.nT); c=s.tcut>=0; Ts[c]=np.maximum(d[s.tcut[c]],0); V,XX,YY=price(P,Sg,s.B,s.h,s.cap,ns,seed*1000+it,s.X0,40,Ts,s.Tr); o=np.argsort(-V); m=max(V[o[0]],1.); s.lag=v/m; n=0; use=[]
            for k in o[:200]:
                if V[k]<1+1e-6 or n>=30: break
                w=np.outer(XX[k],YY[k])
                if all(abs(w-u).sum()>1e-2*w.sum() for u in use): use.append(w); s.add(XX[k],YY[k]); n+=1
            s.act=[(xx[s.n0+j],*s.cols[j]) for j in range(len(xx)-s.n0) if xx[s.n0+j]>1e-6]; s.X0=np.vstack([np.eye(a.nS)]+[c[1][None] for c in s.act]); s.v=v; s.flow=xx[:s.g.n]; s.pen=xx[s.g.n:s.n0].sum(); s.d=d
            if log and (it%20==1 or n==0): print(it,'pools %.4f'%v,'Lagrangian (heuristic) %.4f'%s.lag,'penalty use %.4f'%s.pen,'new',n,'cols',len(s.cols),'%.0fs'%(time.time()-t0),flush=True)
            if n==0 or time.time()-t0>tl: return v
def ranges(eps):
    R={}; [R.update(pickle.load(open('agr_%g_%d.pkl'%(eps,p),'rb'))) for p in range(2)]; return R
def tmin(g,eps):          # least pooled flow into every terminal (LP)
    H=g.lp(eps); out={}
    for t in range(g.a.nT):
        c=np.array([1. if k<g.nf and g.P[k][1]==t else 0. for k in range(g.n)]); H.changeColsCost(g.n,np.arange(g.n,dtype=np.int32),c); H.run(); v=H.getInfo().objective_function_value
        if v>5: out[t]=v-1e-6
    return out
def roles(act):
    from collections import defaultdict
    W=defaultdict(float); ex={}
    for w,x,y in act:
        t,s=int(y.argmax()),int(x.argmax()); f=y/y.sum(); T=np.argsort(-y); k='pure s%d'%s if x[s]>.9 else 'ded t%d'%t if f[t]>.85 else 'shared t%d+t%d'%tuple(sorted(T[:2])); W[k]+=w
        if k not in ex or ex[k][0]<w: ex[k]=(w,x,y)
    return W,ex
if __name__=='__main__':
    eps=float(sys.argv[1]); g=Agg(); Tl=tmin(g,eps); print({t:round(v,1) for t,v in Tl.items()}); C=COV(g,ranges(eps),eps,Tl); v=C.solve(tl=float(sys.argv[2]),log=True); W,ex=roles(C.act)
    for k in sorted(W,key=lambda k:-W[k]): w,x,y=ex[k]; print('%-16s %.3f'%(k,W[k]),'  %.3f'%w,{int(i):round(float(x[i]),3) for i in np.argsort(-x) if x[i]>.01},'->',{int(t):round(float(y[t]),1) for t in np.argsort(-y) if y[t]>.5})
