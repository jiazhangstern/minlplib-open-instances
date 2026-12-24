"""spectral bundle polishing of a layout certificate.  python sbm.py n SECONDS [r1 r2]
maximise  sum yd - sum y3 - sum lam + K + N min(0, lmin(C - Diag yd - A3* y3 - B* lam)), lam>=0"""
import sys,os; sys.path[:0]=['work','.']
from comb import *; import clarabel, scipy.sparse as sp
@nb.njit(cache=True,parallel=True)
def feat(P,Ea,Sa,out):      # rows: sum_t s_t Z[a_t,b_t], Z=P V P', svec(V) upper triangle column-wise with sqrt2
    r=P.shape[1]; q=np.sqrt(.5)
    for k in nb.prange(len(Ea)):
        c=0
        for j in range(r):
            for i in range(j+1):
                v=0.
                for t in range(Ea.shape[1]//2):
                    s=Sa[k,t]
                    if s==0.: continue
                    a=Ea[k,2*t]; b=Ea[k,2*t+1]
                    v+= s*P[a,i]*P[b,j] if i==j else s*q*(P[a,i]*P[b,j]+P[a,j]*P[b,i])
                out[k,c]=v; c+=1
Z0=len(sys.argv)>5; U0=float(os.environ.get('U0','40')); SEP=3
def main(n,tl,r1=22,r2=18):
    t0=time.time(); nb.set_num_threads(3); N,C,K,T=load(n); d=np.load(sys.argv[6]) if len(sys.argv)>6 else np.load(max(['work/snap/best%d.npz'%n]+glob.glob('work/snap/sb%d.npz'%n),key=lambda f_:float(np.load(f_)['bound']))); E,S=d['E'],d['sg'].astype(float); yd,y3,lam=d['yd'].copy(),d['y3'].copy(),d['lam'].copy()
    if Z0:
        q=np.load('work/sdp_%d.npz'%n); k_=q['lam']>0; E2,S2=q['E'][k_],q['sg'][k_].astype(float); can=lambda E_,S_:{tuple(sorted((min(e[2*t],e[2*t+1]),max(e[2*t],e[2*t+1]),int(s_[t])) for t in range(3))) for e,s_ in zip(E_.tolist(),S_.tolist())}; have=can(E,S); nw=np.array([tuple(sorted((min(e[2*t],e[2*t+1]),max(e[2*t],e[2*t+1]),int(s_[t])) for t in range(3))) not in have for e,s_ in zip(E2.tolist(),S2.tolist())]); E=np.concatenate([E,E2[nw]]); S=np.concatenate([S,S2[nw]]); lam=np.r_[lam,np.zeros(int(nw.sum()))]; print('added',int(nw.sum()),'cuts of the first-order run',flush=True)
    m3=len(T); m3=len(T)
    def slack(yd,y3,lam): M=C.copy(); M[np.diag_indices(N)]-=yd; addA3(M,T,y3,-1.); addB(M,E,S,lam,-1.); return M
    def ev(yd,y3,lam,k): M=slack(yd,y3,lam); w,V=sl.eigh(M,subset_by_index=[0,k-1],driver='evr'); return yd.sum()-y3.sum()-lam.sum()+K+N*min(0,w[0]),w,V,M
    def allrows(): 
        D_=np.arange(N); Ea=np.zeros((N+m3+len(E),6),np.int64); Sa=np.zeros((N+m3+len(E),3)); Ea[:N,0]=Ea[:N,1]=D_; Sa[:N,0]=1; Ea[N:N+m3]=np.stack([T[:,0],T[:,2],T[:,0],T[:,1],T[:,1],T[:,2]],1); Sa[N:N+m3]=[1,-1,-1]; Ea[N+m3:]=E; Sa[N+m3:]=S; return Ea,Sa
    Ea,Sa=allrows(); m=len(Ea); b=np.r_[np.ones(N),-np.ones(m3+len(E))]; Di=np.r_[np.ones(N),np.full(m3+len(E),1/1.5)]
    A=lambda Z:sum(Sa[:,t]*Z[Ea[:,2*t],Ea[:,2*t+1]] for t in range(3))
    f,w,V,M=ev(yd,y3,lam,r1+r2); f0=f; P=V; y=np.r_[yd,y3,lam]; Wb=None; u=None
    if Z0:
        Z=np.load('work/sdp_%d.npz'%n)['Z'].astype(float); Z=(Z+Z.T)/2; w_,V_=sl.eigh(Z,subset_by_index=[N-r2-10,N-1],driver='evr'); V_=V_[:,::-1]; w_=w_[::-1]; Wn=Z-(V_*w_)@V_.T; Wn=(Wn+Wn.T)/2; e_=sl.eigvalsh(Wn)[0]; Wn[np.diag_indices(N)]+=max(0,-e_)+1e-9; Wb=Wn/np.trace(Wn); print('Z top',w_[:3].round(1),'rest trace',np.trace(Wn),'min eig',e_); P,_=np.linalg.qr(np.c_[V_,V[:,:r1]])
    if 1: pass; print('n',n,'start %.1f'%f,'cuts',len(E),'eig',w[:4].round(3),'%.0fs'%(time.time()-t0),flush=True); it=0; ns=0; since=SEP-2
    while time.time()-t0<tl:
        it+=1; r=P.shape[1]; q=r*(r+1)//2; hasW=Wb is not None; MP=P.T@(M@P); iu=[(i,j) for j in range(r) for i in range(j+1)]; h=np.array([MP[i,j]*(1 if i==j else np.sqrt(2)) for i,j in iu]+([float((M*Wb).sum())] if hasW else [])); aW=A(Wb) if hasW else None; dim=q+hasW
        lamhat=y[N+m3:]; clip=np.zeros(m,bool); H=np.zeros((dim,dim)); Hl=None; blk=30000
        # first pass: which lam rows matter: those with y>0 or with likely positive step; decided from the current subspace solution, two passes
        if u is None: u=float(U0)
        act=np.ones(m,bool)
        if it==1: act[N+m3:]=lamhat>0
        else: act[N+m3:]=(lamhat>0)|(res[N+m3:]>0)
        for ps_ in range(2):
            H[:]=0; g=np.zeros(dim); J=np.flatnonzero(act); lin=np.flatnonzero(~act&(np.r_[np.zeros(N+m3),lamhat]>0))
            for s in range(0,len(J),blk):
                I=J[s:s+blk]; F=np.empty((len(I),dim),np.float32); feat(P,Ea[I],Sa[I],F[:,:q].copy() if False else F)
                if hasW: F[:,q]=aW[I]
                G=F*np.sqrt(Di[I])[:,None].astype(np.float32); H+=G.T@G; g+=(G.T@((b[I]*np.sqrt(Di[I])).astype(np.float32)))
            c=h.copy()
            for s in range(0,len(lin),blk):       # rows clipped at zero: they lose their linear term
                I=lin[s:s+blk]; F=np.empty((len(I),dim),np.float32); feat(P,Ea[I],Sa[I],F); 
                if hasW: F[:,q]=aW[I]
                c+=F.T@y[I].astype(np.float32)       # -(b-Fv)y
            # min h'v + 1/(2u) |b - F v|^2_{Di}
            Q=H/u+1e-9*np.trace(H)/u/dim*np.eye(dim); lin_c=c-g/u; sc=1/np.sqrt(np.trace(Q)/dim)
            tr=np.array([1. if i==j else 0. for i,j in iu]+([1.] if hasW else [])); rows=[sp.csc_matrix(tr)]+([sp.csc_matrix(-np.eye(1,dim,q))] if hasW else [])+[sp.hstack([-sp.identity(q),sp.csc_matrix((q,dim-q))])]; st=clarabel.DefaultSettings(); st.verbose=False; st.max_threads=2 if hasattr(st,'max_threads') else 0
            z=clarabel.DefaultSolver(sp.csc_matrix(np.triu(Q))/N,lin_c/N/1.,sp.vstack(rows).tocsc(),np.r_[float(N),np.zeros(dim-q if not hasW else 1),np.zeros(q)] if hasW else np.r_[float(N),np.zeros(q)],[clarabel.NonnegativeConeT(1+hasW),clarabel.PSDTriangleConeT(r)],st).solve(); v=np.array(z.x)
            Vm=np.zeros((r,r)); 
            for c_,(i,j) in enumerate(iu): Vm[i,j]=Vm[j,i]=v[c_]*(1 if i==j else np.sqrt(.5))
            W=P@Vm@P.T
            if hasW: W+=v[q]*Wb
            res=b-A(W); step=Di*res/u; new=y+step; bad=np.r_[np.zeros(N+m3,bool),new[N+m3:]<0]; a2=np.r_[np.ones(N+m3,bool),~bad[N+m3:]]
            if (a2!=act).sum()<20: break
            act=a2
        new[N+m3:]=np.maximum(0,new[N+m3:]); model=b@new+K+min(0.,0.)+float((C*W).sum())-float(A(W)@new); f2,w2,V2,M2=ev(new[:N],new[N:N+m3],new[N+m3:],r1); pred=model-f; ok=f2-f>=.1*pred
        # new subspace and aggregate
        l_,Q_=np.linalg.eigh(Vm); top=Q_[:,::-1][:,:r2]; rest=Q_[:,::-1][:,r2:]; lr=l_[::-1][r2:]; Wn=(P@rest)*np.maximum(lr,0)@(P@rest).T+(v[q]*Wb if hasW else 0); tw=np.trace(Wn) if isinstance(Wn,np.ndarray) else 0; Wb=Wn/tw if tw>1e-6*N else Wb
        P,_=np.linalg.qr(np.c_[P@top,V2]); 
        print('it %d f %.1f model %.1f new %.1f %s u %.2g eig %s trV %.0f %.0fs'%(it,f,model,f2,'SERIOUS' if ok else 'null',u,w2[:3].round(3),np.trace(Vm),time.time()-t0),z.status if str(z.status)!='Solved' else '',flush=True)
        if ok:
            y=new; f=f2; M=M2; ns+=1; k_=y[N+m3:]>0; np.savez('work/snap/%s%d.npz'%('sc' if Z0 else 'sb',n),yd=y[:N],y3=y[N:N+m3],lam=y[N+m3:][k_],E=E[k_],sg=S[k_],bound=f)
            if f2-model>-.75*pred: u/=1.6
        else: u*=1.6 if f2>f-3*pred else 3.
        since=since+1
        if since>=SEP and (ok or since>=2*SEP):
            since=0; Zs=W.copy(); dg=np.sqrt(np.maximum(np.diag(Zs),1e-9)); Zs=Zs/dg[:,None]/dg[None]; np.fill_diagonal(Zs,1.)
            Av=[a_ for a_ in septri(Zs,.015,1500,SG) if len(a_)]; Av=np.concatenate(Av) if Av else np.zeros((0,4)); nv=len(Av); Av=Av[np.argsort(Av[:,0])[:160000]]; a_=Av[:,1].astype(np.int64)//N; b_=Av[:,1].astype(np.int64)%N; c_=Av[:,2].astype(np.int64); E1=np.stack([a_,b_,a_,c_,b_,c_],1); s1=SG[Av[:,3].astype(int)]
            lm_=y[N+m3:]; viol=res[N+m3:]; keep=(lm_>0)|(viol>-.05); keys={tuple(e)+tuple(t_) for e,t_ in zip(E[keep].tolist(),S[keep].astype(int).tolist())}; new_=np.array([tuple(e)+tuple(t_) not in keys for e,t_ in zip(E1.tolist(),s1.astype(int).tolist())],bool) if len(E1) else np.zeros(0,bool)
            E=np.concatenate([E[keep],E1[new_]]); S=np.concatenate([S[keep],s1[new_].astype(float)]); y=np.r_[y[:N+m3],lm_[keep],np.zeros(int(new_.sum()))]; Ea,Sa=allrows(); m=len(Ea); b=np.r_[np.ones(N),-np.ones(m3+len(E))]; Di=np.r_[np.ones(N),np.full(m3+len(E),1/1.5)]; res=b-A(W); print('   cuts: violated %d, added %d, now %d, worst %.3f'%(nv,int(new_.sum()),len(E),-1-Av[0,0] if nv else 0),flush=True)
        if pred<3: u=max(u/6,2.)
    print('SBM',n,'from %.1f to %.1f'%(f0,f),'serious',ns,'%.0fs'%(time.time()-t0))
if __name__=='__main__': main(int(sys.argv[1]),float(sys.argv[2]),*[int(v) for v in sys.argv[3:5]])
