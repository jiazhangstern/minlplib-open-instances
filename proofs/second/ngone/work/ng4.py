"""convex continuum program for ngone with the height of the last vertex (0,Y), eta=Y^2, included.  valid upper bound for every m"""
import numpy as np, scipy.sparse as sp, clarabel, sys, time
def solve(m,win=None):
    h=np.pi/2/m; lo=np.arange(m)*h; hi=lo+h; I,J=np.triu_indices(m,1)
    if win is not None: k_=win(I,J,m); I,J=I[k_],J[k_]
    k=len(I); n=m+1+k+m; W=m+1; U=m+1+k          # rho, eta, w_pair, u_i<=sqrt(rho_i eta)
    c=np.zeros(n); c[:m]=-h; r=np.arange(k); q=np.arange(m)
    R1=sp.csc_matrix((np.r_[np.ones(k),np.ones(k),-np.cos((J-I)*h)],(np.r_[r,r,r],np.r_[I,J,W+r])),shape=(k,n))
    R2=sp.csc_matrix((np.r_[np.sin(lo)**2,-np.ones(m)],(np.r_[q,q],np.r_[q,np.full(m,m)])),shape=(m,n))
    R3=sp.csc_matrix((np.r_[np.ones(m),np.ones(m),-np.sin(hi)],(np.r_[q,q,q],np.r_[q,np.full(m,m),U+q])),shape=(m,n))
    R4=sp.csc_matrix((np.ones(m+1),(np.arange(m+1),np.arange(m+1))),shape=(m+1,n))
    def soc(a,b,w): 
        t=np.arange(len(a)); return sp.csc_matrix((np.r_[-np.ones(len(a)),-np.ones(len(a)),-2*np.ones(len(a)),-np.ones(len(a)),np.ones(len(a))],(np.r_[3*t,3*t,3*t+1,3*t+2,3*t+2],np.r_[a,b,w,a,b])),shape=(3*len(a),n))
    A=sp.vstack([R1,R2,R3,R4,soc(I,J,W+r),soc(q,np.full(m,m),U+q)]).tocsc(); b=np.r_[np.full(k,.25),np.zeros(m),np.full(m,.25),np.full(m+1,.25),np.zeros(3*k+3*m)]
    st=clarabel.DefaultSettings(); st.verbose=False; s=clarabel.DefaultSolver(sp.csc_matrix((n,n)),c,A,b,[clarabel.NonnegativeConeT(k+3*m+1)]+[clarabel.SecondOrderConeT(3)]*(k+m),st).solve(); x=np.array(s.x); z=np.array(s.z); return dict(m=m,rho=x[:m],eta=x[m],val=-c@x,st=str(s.status),I=I,J=J,z1=z[:k],z2=z[k:k+m],z3=z[k+m:k+2*m],z4=z[k+2*m:k+3*m+1])
if __name__=='__main__':
    for m in (20,40,80):
        t=time.time(); R=solve(m); print(m,'objective bound %.7f'%(R['val']/4),'Y %.5f'%np.sqrt(R['eta']),R['st'],'%.0fs'%(time.time()-t),flush=True)
    r=np.sqrt(R['rho']); ph=(np.arange(m)+.5)*np.pi/2/m; print('r',r[::4].round(4)); print('y',(r*np.sin(ph))[::4].round(4)); print('active pair offsets',sorted({(int(j-i)) for i,j,w in zip(R['I'],R['J'],R['z1']) if w>1e-5}),'n active',(R['z1']>1e-5).sum(),'height rows',np.flatnonzero(R['z2']>1e-5),'last-vertex rows',np.flatnonzero(R['z3']>1e-5),'diag',np.flatnonzero(R['z4']>1e-5))
