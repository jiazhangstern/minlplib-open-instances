"""parabol_p: assumption-free ranges.  Induction over time steps: with v_0..v_{i-1} in proved ranges (upper roots), LP-bound k_i=L_i,<i v+c_i-u_i, then v_i^2+b v_i+k_i=0 gives v_i on the upper root.
Also shows that a lower root at step i leaves step i+1 without a real root.  Every LP value is recomputed from its dual multipliers."""
import sys; exec(open('parabn.py').read().split("\nif __name__=='__main__':")[0]); t1=time.time(); inf=np.inf; lo=np.zeros(N); hi=np.zeros(N)
def safe2(cost,A,rl,ru,cl,cu,y):
    y=np.where((y>0)&(rl==-inf),0,np.where((y<0)&(ru==inf),0,y)); dd_=cost-y@A; return float(np.sum(np.where(y>0,y*np.where(rl==-inf,0,rl),y*np.where(ru==inf,0,ru)))+np.sum(np.minimum(dd_*cl,dd_*cu))-1e-9)
def rowsfor(i):
    A=[];rl=[];ru=[]; e=np.eye(2*i)
    for j in range(i):
        r=np.zeros(2*i); r[:j+1]=L[j,:j+1]; r[i+j]=1; A.append(r);rl.append(-c[j]);ru.append(1-c[j]); A.append(e[i+j]-(lo[j]+hi[j])*e[j]);rl.append(-inf);ru.append(-lo[j]*hi[j])
        for a in np.linspace(lo[j],hi[j],3): A.append(e[i+j]-2*a*e[j]);rl.append(-a*a);ru.append(inf)
    return np.array(A),np.array(rl),np.array(ru),np.r_[lo[:i],np.zeros(i)],np.r_[hi[:i],np.maximum(lo[:i]**2,hi[:i]**2)]
def lpmin(H,K,co):
    A,rl,ru,cl,cu=K; n=len(cl); H.changeColsCost(n,np.arange(n,dtype=np.int32),co); H.run(); return safe2(co,A,rl,ru,cl,cu,np.array(H.getSolution().row_dual))
assert np.allclose(np.triu(L,1),0) and np.allclose(L.diagonal(),L[0,0]); b=L[0,0]; margin=inf; mdisc=inf
for i in range(N):
    if i==0: a0_=b0_=0.; r0_=0.
    else:
        K=rowsfor(i); A,rl,ru,cl,cu=K; H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lpm=highspy.HighsLp(); S_=sp.csr_matrix(A); lpm.num_col_=2*i; lpm.num_row_=len(rl); lpm.col_cost_=np.zeros(2*i); lpm.col_lower_=cl; lpm.col_upper_=cu; lpm.row_lower_=rl; lpm.row_upper_=ru; lpm.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lpm.a_matrix_.start_=S_.indptr; lpm.a_matrix_.index_=S_.indices; lpm.a_matrix_.value_=S_.data; H.passModel(lpm)
        co=np.r_[L[i,:i],np.zeros(i)]; a0_=lpmin(H,K,co); b0_=-lpmin(H,K,-co); r0_=lpmin(H,K,np.r_[L[i+1,:i],np.zeros(i)]) if i<N-1 else 0.
    klo,khi=a0_+c[i]-1,b0_+c[i]; mdisc=min(mdisc,b*b/4-khi); assert khi<b*b/4,i
    f=lambda k:(-b+np.sqrt(b*b-4*k))/2; lo[i],hi[i]=f(khi)-1e-9,f(klo)+1e-9
    if i<N-1: assert L[i+1,i]<0; margin=min(margin,L[i+1,i]*(-b/2)+r0_+c[i+1]-1-b*b/4)      # lower root v_i<=-b/2 forces k_{i+1} above b^2/4
    if i%48==47: print(i+1,'steps: range min %.4f max %.4f'%(lo[:i+1].min(),hi[:i+1].max()),'lower-root exclusion margin %.3f'%margin,'%.0fs'%(time.time()-t1),flush=True)
print('all upper roots real, smallest slack %.2f'%mdisc,'| lower root impossible before the last step:',margin>0,'(margin %.3f)'%margin,'| known solution inside',bool((v0>=lo).all() and (v0<=hi).all())); np.savez('runs/parab_lp.npz',l=lo,u=hi)
# last step on the lower root: v=v'+(v_i-w)e_i with w the upper root, v_i=-b-w: cost change and terminal-row shift
i=N-1; w_=np.array([lo[i],hi[i]]); vi=-b-w_; Kl=np.r_[Q0[i,:i]*2]; g_lo=np.minimum(Kl*lo[:i],Kl*hi[:i]).sum()+q0[i]; g_hi=np.maximum(Kl*lo[:i],Kl*hi[:i]).sum()+q0[i]; dv=vi-w_; D_=min(Q0[i,i]*(x_**2-(b+x_)**2)*-1+g*(-b-2*x_) for x_ in w_ for g in (g_lo,g_hi)); shift=h[i]*(b+2*hi[i]); print('last step on the lower root: cost rises by at least %.5f'%D_,', terminal row can gain %.5f'%shift); np.savez('runs/parab_last.npz',D=D_,shift=shift)
