"""branch and bound for the one-technology arki0015 model; proves J <= TARGET"""
import sys,time; from a15 import *; import scipy.sparse as sp, heapq, multiprocessing as mp
hm=np.array([[h(.15*Y[r,t],Y[r,t]) for t in range(T)] for r in range(11)]); nE,nK=5*21,5*22
iE=lambda i,t:i*21+t-1; iK=lambda i,t:nE+i*22+t-1; NL=[r for r in range(11) if r not in LD]
def ddg(z): e=30*np.exp(-z); m=1+5/(1+e); m1=5*e/(1+e)**2; m2=5*e*(e-1)/(1+e)**3; return .15*m**(-.85)*m2-.1275*m**(-1.85)*m1**2
_z=np.linspace(0,60,60001); _gg=ddg(_z); _C=np.where(_gg<0,-_gg*g(_z)/np.maximum(dg(_z)**2,1e-300),0.); _C=np.minimum(_C,1e6)
_u=np.linspace(.15,.99999,40001); _p=.15/_u-.85/(1-_u); _Q=np.minimum((.15/_u**2+.85/(1-_u)**2)/np.maximum(_p**2,1e-300)-1,1e6)
_e=np.load('runs/a15_E.npy'); _,ZS,_k=J(_e); ES=_e[LD]
def concave(zl,zh,el,eh,y):
    """g(z)h(e) jointly concave on the box: |g g''|/g'^2 * |h h''|/h'^2 >= 1 (1-D minima on fine grids, 3% margin)"""
    if zh>59 or el<.1499*y or eh>.99998*y: return False
    a=max(int(zl*1000)-1,0); b=int(zh*1000)+3; q=(.99999-.15)/40000; c=max(int((el/y-.15)/q)-1,0); d=int((eh/y-.15)/q)+3
    return bool(_C[a:b].min()*_Q[c:d].min()>=1.03)
def lp(bx,cuts=None):
    cuts=cuts or {}; El,Eh,Kl,Kh=bx; R=[];Cc=[];V=[];up=[];lo_=[]; n=nE+nK; cl=list(np.r_[El.ravel(),Kl.ravel()]); cu=list(np.r_[Eh.ravel(),Kh.ravel()]); cost=[0.]*n; row=0; info=[]; const=V0
    def add(idx,val,lo,hi):
        nonlocal row
        R.extend([row]*len(idx)); Cc.extend(idx); V.extend(val); lo_.append(lo); up.append(hi); row+=1
    def var(u,c):
        nonlocal n
        cl.append(0.); cu.append(u); cost.append(c); n+=1; return n-1
    for i in range(5):
        for t in range(1,22): add([iK(i,t+1),iK(i,t),iE(i,t)],[1.,-.5,-5.],0.,0.)
    for t in range(1,T):
        zl=W[:,t]@Kl[:,t-1]; zh=W[:,t]@Kh[:,t-1]
        for r in range(11):
            gl,gh=g(zl[r]),g(zh[r]); lead=r in LD and t<=21; d=D[r,t]; nz=[i for i in range(5) if W[r,t,i]]
            if t==1 and not lead: const+=d*gh*hm[r,t]; continue
            if lead:
                i=ix[r]; y=Y[r,t]; a,b=El[i,t-1],Eh[i,t-1]
                if concave(zl[r],zh[r],a,b,y):
                    U=var(gh*h(a,y),d); info.append((r,t,None,None,U,0,0)); zc=min(max(ZS[r,t],zl[r]),zh[r]); ec=min(max(ES[i,t],a),b)
                    for p,q in [(p,q) for p in (zl[r],zc,.5*(zl[r]+zh[r]),zh[r]) for q in (a,ec,.5*(a+ec),.5*(b+ec))]+[c for c in cuts.get((r,t),[]) if zl[r]<=c[0]<=zh[r] and a<=c[1]<=b]:
                        gz=dg(p)*h(q,y); he=g(p)*dh(q,y); add([U]+[iK(m,t) for m in nz]+[iE(i,t)],[1.]+[-gz*W[r,t,m] for m in nz]+[-he],-1e30,g(p)*h(q,y)-gz*p-he*q)
                    continue
            G=var(gh,0. if lead else d*hm[r,t])
            for a_,b_ in (envg(zl[r],zh[r]) if zh[r]-zl[r]>1e-9 else [(0.,gh)]):
                if a_: add([G]+[iK(m,t) for m in nz],[1.]+[-a_*W[r,t,m] for m in nz],-1e30,b_)
            if not lead: info.append((r,t,G,None,None,gh-gl,0)); continue
            em=min(max(.15*y,a),b); hu=h(em,y); hl=min(h(a,y),h(b,y)); H=var(hu,0.); U=var(gh*hu,d)
            for e in np.unique(np.r_[a+(b-a)*np.linspace(0,1,9)**1.5,em]): s_=dh(e,y); add([H,iE(i,t)],[1.,-s_],-1e30,h(e,y)-s_*e)
            add([U,H,G],[1.,-gl,-hu],-1e30,-gl*hu); add([U,H,G],[1.,-gh,-hl],-1e30,-gh*hl); info.append((r,t,G,H,U,gh-gl,hu-hl))
    A=sp.csr_matrix((V,(R,Cc)),shape=(row,n)); hp=highspy.Highs(); hp.setOptionValue('output_flag',False); hp.setOptionValue('threads',1); q=highspy.HighsLp(); q.num_col_=n; q.num_row_=row; q.col_cost_=np.array(cost); q.col_lower_=np.array(cl); q.col_upper_=np.array(cu); q.row_lower_=np.array(lo_); q.row_upper_=np.array(up); q.sense_=highspy.ObjSense.kMaximize; q.offset_=const; q.a_matrix_.format_=highspy.MatrixFormat.kRowwise; q.a_matrix_.start_=A.indptr; q.a_matrix_.index_=A.indices; q.a_matrix_.value_=A.data; hp.passModel(q); hp.run(); st=hp.getModelStatus()
    if st==highspy.HighsModelStatus.kInfeasible: return -np.inf,None,None,None
    assert st==highspy.HighsModelStatus.kOptimal,st
    return hp.getInfo().objective_function_value,np.array(hp.getSolution().col_value),info,(hp,np.array(cost),const,n)
def kelley(bx,tgt,n=25,cuts=None):
    cuts={} if cuts is None else cuts; last=np.inf
    for it in range(n):
        v,x,inf,m=lp(bx,cuts)
        if x is None or v<=tgt or it==n-1 or (it>3 and last-v<2e-4): return v,x,cuts
        last=v
        for (r,t,G,H,U,a,b) in inf:
            if G is None:
                z_=float(sum(W[r,t,i]*x[iK(i,t)] for i in range(5))); e_=float(x[iE(ix[r],t)])
                if D[r,t]*(x[U]-g(z_)*h(e_,Y[r,t]))>1e-5: cuts.setdefault((r,t),[]).append((z_,e_))
def prop(bx):
    El,Eh,Kl,Kh=[a.copy() for a in bx]
    for _ in range(2):
        for t in range(1,22): Kl[:,t]=np.maximum(Kl[:,t],.5*Kl[:,t-1]+5*El[:,t-1]); Kh[:,t]=np.minimum(Kh[:,t],.5*Kh[:,t-1]+5*Eh[:,t-1]); El[:,t-1]=np.maximum(El[:,t-1],(Kl[:,t]-.5*Kh[:,t-1])/5); Eh[:,t-1]=np.minimum(Eh[:,t-1],(Kh[:,t]-.5*Kl[:,t-1])/5)
        for t in range(20,-1,-1): Kh[:,t]=np.minimum(Kh[:,t],(Kh[:,t+1]-5*El[:,t])/.5); Kl[:,t]=np.maximum(Kl[:,t],(Kl[:,t+1]-5*Eh[:,t])/.5)
    return El,Eh,Kl,Kh
def start():
    y=Y[LD][:,1:22]; El=.15*y*(1-1e-12); Eh=y-.01; Kl=np.zeros((5,22)); Kh=np.full((5,22),5000.); Kl[:,0]=Kh[:,0]=K1; return prop((El,Eh,Kl,Kh))
def _ob(a):
    bx,tgt,js,cuts=a; v,x,inf,m=lp(bx,cuts)
    if x is None or v<tgt: return None
    hp,cost,const,n=m; nz=np.nonzero(cost)[0].astype(np.int32); hp.addRow(tgt-const,1e30,len(nz),nz,cost[nz]); hp.changeColsCost(n,np.arange(n,dtype=np.int32),np.zeros(n)); out=[]
    for j in js:
        r=[]
        for sgn in (-1.,1.):
            hp.changeColCost(int(j),sgn); hp.run(); st=hp.getModelStatus(); r.append(hp.getInfo().objective_function_value*sgn if st==highspy.HighsModelStatus.kOptimal else None)   # maximise sgn*x
        hp.changeColCost(int(j),0.); out.append((int(j),r[0],r[1]))
    return out
def obbt(bx,tgt,pool,nw,cuts=None):
    js=np.array([iK(i,t) for t in range(2,23) for i in range(5)]+[iE(i,t) for t in range(1,22) for i in range(5)]); res=pool.map(_ob,[(bx,tgt,js[k::nw],cuts) for k in range(nw)]) 
    if any(r is None for r in res): return None
    El,Eh,Kl,Kh=[a.copy() for a in bx]
    for r in res:
        for j,a,b in r:
            A,B,i,t=(El,Eh,j//21,j%21) if j<nE else (Kl,Kh,(j-nE)//22,(j-nE)%22); pad=1e-6*(1+abs(B[i,t]) if B[i,t]<100 else 100)
            if a is not None: A[i,t]=max(A[i,t],a-pad)
            if b is not None: B[i,t]=min(B[i,t],b+pad)
    return prop((El,Eh,Kl,Kh))
if __name__=='__main__':
    TG=float(sys.argv[1]); TL=float(sys.argv[2]); nw=4; t0=time.time(); e=np.load('runs/a15_E.npy'); bx=pickle.load(open(sys.argv[3],'rb'))[0] if len(sys.argv)>3 else start(); print('local best',J(e)[0]); v,x,cuts=kelley(bx,TG); print('root bound',v,'%.2fs'%(time.time()-t0),flush=True)
    with mp.Pool(nw) as pool:
        for it in range(60):
            nb=obbt(bx,TG,pool,nw,cuts)
            if nb is None: print('PROVED by tightening: J <=',TG); break
            w0=(bx[3]-bx[2]).sum(); bx=nb; v,x,cuts=kelley(bx,TG,cuts=cuts); print('round',it,'bound %.5f'%v,'K width %.3f -> %.3f'%(w0,(bx[3]-bx[2]).sum()),'E width %.3f'%(bx[1]-bx[0]).sum(),'concave terms',sum(concave(W[r,t]@bx[2][:,t-1],W[r,t]@bx[3][:,t-1],bx[0][ix[r],t-1],bx[1][ix[r],t-1],Y[r,t]) for r in LD for t in range(1,22)),'of 105 %.0fs'%(time.time()-t0),flush=True); pickle.dump((bx,v,TG),open('runs/a15_bx.pkl','wb'))
            if v<=TG or time.time()-t0>TL: break
