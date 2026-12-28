exec(open('ark_cg.py').read().split("if __name__")[0]); import sys
def master(M,t,rows):      # rows: (a, lo, hi) with lo<=a.lam<=hi
    m=M.shape[1]; st=clarabel.DefaultSettings(); st.verbose=False; A=[np.ones((1,m))]; b=[6.]; G=[-np.eye(m)]; h=[np.zeros(m)]
    for a,l,u in rows: G+=[a[None],-a[None]]; h+=[[u],[-l]]
    G=np.vstack(G); r=clarabel.DefaultSolver(sp.triu(sp.csc_matrix(2*M.T@M+1e-11*np.eye(m)),format='csc'),-2*M.T@t,sp.csc_matrix(np.vstack([A[0],G])),np.r_[b,np.concatenate(h)],[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(G))],st).solve(); lam=np.maximum(np.array(r.x),0); return ((M@lam-t)**2).sum(),lam
if __name__=='__main__':
    for h in (0,1):
        z=np.load('runs/pr%d.npz'%h); e=H[h]['e']; t=H[h]['t']; X=z['pts']; M=f(X[:,e[:,0]]+X[:,20+e[:,1]]).T; v,lam=master(M,t,[]); print('half',h,'root %.6f'%v,'columns',M.shape[1]); s=lam>1e-4; o=[]
        for i in range(40):
            q=X[:,i]+(i>=20); print(i,'mass at 0 %.2f, at 1 %.2f, inside %.2f'%(lam[q<1e-6].sum(),lam[q>1-1e-6].sum(),lam[(q>1e-6)&(q<1-1e-6)].sum()),end=' | ')
            for th in (.25,.5,.75):
                a=(q>=th)*1.; n=a@lam; fr=n-np.floor(n)
                if .15<fr<.85: o.append((min(fr,1-fr),i,th,n))
        print(); o.sort(reverse=True)
        for fr,i,th,n in o[:14]:
            a=(X[:,i]+(i>=20)>=th)*1.; l=master(M,t,[(a,0,np.floor(n))])[0]-v; u=master(M,t,[(a,np.ceil(n),6)])[0]-v; print('  var %d thr %.2f count %.2f  gains %.5f %.5f'%(i,th,n,l,u))
