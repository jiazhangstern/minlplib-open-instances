"""dual.py MPS OUT.npz | dual.py MPS check STORED.npz: interior point solution of the linear relaxation and a safe bound from its duals.  max c x, lo<=Ax<=hi, l<=x<=u: for ANY y, c x = y'Ax + (c-A'y)x <= sum max(y lo,y hi) + sum max(r l, r u)."""
import highspy,sys,numpy as np,scipy.sparse as sp
def safe(A,c,off,lo,hi,l,u,y):
    y=np.where((y>0)&~np.isfinite(hi),0.,np.where((y<0)&~np.isfinite(lo),0.,y)); r=c-A.T@y; er=(np.abs(c)+abs(A).T@np.abs(y))*4e-15*8       # rounding of r
    a=np.where(y>0,y*np.where(np.isfinite(hi),hi,0),y*np.where(np.isfinite(lo),lo,0)); rp=r+er; rm=r-er
    up=np.maximum(np.where(rp>0,rp*u,rp*l),np.where(rm>0,rm*u,rm*l)); bad=~np.isfinite(up)|((rp>0)&(u>1e15)); assert not bad.any(),(bad.sum(),r[bad][:5]); tot=a.sum()+up.sum()+off
    return tot+(np.abs(a).sum()+np.abs(up).sum()+abs(off))*len(c)*2.3e-16+1e-9,r
def arrays(h):
    lp=h.getLp(); n,m=lp.num_col_,lp.num_row_; M=lp.a_matrix_; F=lambda v:np.array(v,float); s=1.
    A=sp.csc_matrix((F(M.value_),np.array(M.index_),np.array(M.start_)),(m,n)) if M.format_==highspy.MatrixFormat.kColwise else sp.csr_matrix((F(M.value_),np.array(M.index_),np.array(M.start_)),(m,n)).tocsc()
    sg=1. if lp.sense_==highspy.ObjSense.kMaximize else -1.; g=lambda v:np.where(np.abs(F(v))>1e19,np.sign(F(v))*np.inf,F(v))
    return A,F(lp.col_cost_)*sg,lp.offset_*sg,g(lp.row_lower_),g(lp.row_upper_),g(lp.col_lower_),g(lp.col_upper_),sg,list(lp.col_names_)
if __name__=='__main__':
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.readModel(sys.argv[1]); A,c,off,lo,hi,l,u,sg,nm=arrays(h)
    if sys.argv[2]=='check': y=np.load(sys.argv[3])['y']; x=np.load(sys.argv[3])['x']          # no solver: only the stored dual values are used for the bound
    else:
        for o,v in (('solver','ipm'),('run_crossover','off'),('threads',1)): h.setOptionValue(o,v)
        h.run(); S=h.getSolution(); y=np.array(S.row_dual)*sg; x=np.array(S.col_value); np.savez_compressed(sys.argv[2],x=x,y=y)
    print('rows',len(lo),'columns',len(c),'value of the stored primal solution',c@x+off,'infinite column bounds',(~np.isfinite(l)|~np.isfinite(u)).sum()); b,r=safe(A,c,off,lo,hi,l,u,y); print('SAFE BOUND',b)
    b2,_=safe(A,c,off,lo,hi,l,u,0*y); rng=np.random.default_rng(1); b3=min(safe(A,c,off,lo,hi,l,u,y*(1+1e-2*rng.normal(size=len(y))))[0] for _ in range(5)); print('control: duals zero',b2,' five disturbed duals, smallest bound',b3,'(both must be weaker)')
