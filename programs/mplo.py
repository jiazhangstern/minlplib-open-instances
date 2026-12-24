"""single pattern, branch and bound with bound tightening on slot lengths, inventories, cycle time and demand rates"""
from mplx import *
class Pat3(Pat2):
    def __init__(s,I,pat,lam):
        super().__init__(I,pat); s.lam=lam; L=s.L; c=np.array([v[2] for v in s.V]); J={j:float(a) for j,a in enumerate(c) if a}; J[s.H]=-lam; L.addRow(s.cost,inf,len(J),np.array(list(J),dtype=np.int32),np.array(list(J.values()),float)); s.obj=J
    def set3(s,b):
        dl,dh,H0,H1,D0,D1,FL,FU=b; s.setbox((dl,dh,H0,H1,D0,D1)); L=s.L; L.changeColBounds(s.H,H0,H1)
        for p,k,r1,r2,r3,r4 in s.rows:
            Sl=FL[p][k]+FL[p][k-1]; Su=FU[p][k]+FU[p][k-1]; L.changeCoeff(r3,s.dl[k],-Sl); L.changeRowBounds(r3,-D0[k]*Sl,inf); L.changeCoeff(r4,s.dl[k],-Su); L.changeRowBounds(r4,-D1[k]*Su,inf)
        for p in range(3):
            for k in range(s.I.K): L.changeColBounds(s.F[p][k],FL[p][k],FU[p][k])
            R=s.RR[p]; psi=dl[p]*R/(R-dl[p]); dp=(R/(R-dl[p]))**2; gm=[sum(s.gmin[p])+sum(dl[q]*H0/s.RR[q] for q in range(3) if q!=p)] if len(s.I.S2)==1 else s.gmin[p]; G0=sum(t*t for t in gm); c=HC*G0*dp/H1; k=s.nh[p]
            for g,y in s.g[p]: L.changeCoeff(k,y,-HC*psi)
            L.changeCoeff(k,s.D[p],-c); L.changeCoeff(k,s.H,c*dl[p]); L.changeRowBounds(k,0.,inf); L.changeCoeff(s.nd[p],s.H,-dl[p]); L.changeCoeff(s.nd[p]+1,s.H,-dh[p])
    def run(s,J,mx=True):
        """maximise a linear form; None if infeasible (no plan reaches lam in this box)"""
        L=s.L; n=L.getNumCol(); c=np.zeros(n)
        for j,a in J.items(): c[j]=a if mx else -a
        L.changeColsCost(n,np.arange(n,dtype=np.int32),c); 
        for _ in range(4):
            L.run(); st=L.getModelStatus()
            if st!=highspy.HighsModelStatus.kOptimal:     # confirm from a cold start
                L.clearSolver(); L.run(); s.cold=getattr(s,'cold',0)+1; st2=L.getModelStatus()
                if st2==highspy.HighsModelStatus.kInfeasible: return None,None
                if st2!=highspy.HighsModelStatus.kOptimal: s.skip=getattr(s,'skip',0)+1; return (np.inf if mx else -np.inf),np.array(L.getSolution().col_value)
            x=np.array(L.getSolution().col_value); v=L.getInfo().objective_function_value; w=0
            for p in range(3):
                for g,y in s.g[p]:
                    if x[g]**2-x[y]>1e-7*s.I.H1**2: L.addRow(-x[g]**2,inf,2,np.array([y,g],dtype=np.int32),np.array([1.,-2*x[g]])); w+=1
            if not w: break
        return (v if mx else -v),x
    def tighten(s,b):
        b=[list(b[0]),list(b[1]),b[2],b[3],list(b[4]),list(b[5]),[list(r) for r in b[6]],[list(r) for r in b[7]]]; e=1e-7; s.set3(b)
        v,_=s.run({s.H:1.}); 
        if v is None: return None
        b[3]=min(b[3],v*(1+e)); v,_=s.run({s.H:1.},False); 
        if v is None: return None
        b[2]=max(b[2],v*(1-e))
        for k in range(s.I.K):
            v,_=s.run({s.dl[k]:1.}); 
            if v is None: return None
            b[5][k]=min(b[5][k],v+e*200); v,_=s.run({s.dl[k]:1.},False); 
            if v is None: return None
            b[4][k]=max(b[4][k],v-e*200)
        for p in range(3):
            for k in range(s.I.K):
                if s.con[p][k] or s.con[p][(k+1)%s.I.K]:
                    v,_=s.run({s.F[p][k]:1.}); 
                    if v is None: return None
                    b[7][p][k]=min(b[7][p][k],v+e*1e5); v,_=s.run({s.F[p][k]:1.},False); 
                    if v is None: return None
                    b[6][p][k]=max(b[6][p][k],v-e*1e5)
            for sg in (1,0):
                lo,hi=b[0][p],b[1][p]; t=hi if sg else lo; a,c=(lo,hi)
                for _ in range(8):   # largest / smallest ratio D/H by testing trial values
                    m=.5*(a+c); v,x=s.run({s.D[p]:1.,s.H:-m},bool(sg))
                    if v is None: return None
                    if sg: (a,c)=(a,m) if v<=0 else (max(m,x[s.D[p]]/x[s.H]),c)
                    else: (a,c)=(m,c) if v>=0 else (a,min(m,x[s.D[p]]/x[s.H]))
                    if c-a<1e-3*(hi-lo)+1e-9: break
                if sg: b[1][p]=min(hi,c+1e-9)
                else: b[0][p]=max(lo,a-1e-9)
        return b
def size(b): return np.concatenate([np.array(b[1])-b[0],[b[3]-b[2]],np.array(b[5])-b[4]])
def solve3(I,pat,lam,TL,verbose=True):
    m=Pat3(I,pat,lam); K=I.K; dh=[r*.98 for r in m.RR]; D0=[max([I.tt[u][pat[u][k]] for u in range(I.U) if isinstance(pat[u][k],tuple)]+[0.]) for k in range(K)]
    root=(list(DM),dh,I.H0,I.H1,D0,[I.H1]*K,[[0.]*K for _ in range(3)],[[dh[p]*I.H1]*K for p in range(3)]); st=[root]; n=0; t=time.time(); big=0
    while st and time.time()-t<TL:
        b=st.pop(); n+=1; w=size(b).sum()
        for r in range(6):
            b=m.tighten(b)
            if b is None: break
            w2=size(b).sum()
            if w2>.9*w: break
            w=w2
        if b is None: continue
        m.set3(b); v,x=m.run(m.obj)
        if v is None: continue
        v-=m.cost
        if v<=1e-6*lam: continue
        if not np.isfinite(v): v=1e9
        V=m.viol(x,b[:6]); q=max(V,key=lambda a:a[0]); tot=sum(max(a[0],0) for a in V)
        if verbose and n<12: print('node',n,'excess %.3f'%v,'H [%.2f,%.2f]'%(b[2],b[3]),'d',np.round(b[0],2).tolist(),np.round(b[1],2).tolist(),'slot widths',np.round(np.array(b[5])-b[4],2).tolist(),'largest',q[1:],round(q[0],3),flush=True)
        if tot<1e-7*lam*x[m.H]: return 'open',v,n,x
        c1=[list(b[0]),list(b[1]),b[2],b[3],list(b[4]),list(b[5]),b[6],b[7]]; c2=[list(b[0]),list(b[1]),b[2],b[3],list(b[4]),list(b[5]),b[6],b[7]]
        if q[1]=='dl': k=q[2]; w=b[5][k]-b[4][k]; c=min(max(x[m.dl[k]],b[4][k]+.25*w),b[5][k]-.25*w); c1[5][k]=c; c2[4][k]=c
        else: p=q[2]; w=b[1][p]-b[0][p]; c=min(max(x[m.D[p]]/x[m.H],b[0][p]+.25*w),b[1][p]-.25*w); c1[1][p]=c; c2[0][p]=c
        st+=[c1,c2]
    print('cold restarts',getattr(m,'cold',0),'LPs without answer',getattr(m,'skip',0)); return ('pruned' if not st else 'time'),0,n,len(st)
if __name__=='__main__':
    nm='multiplants_stg1'; lam=355.086638664495*float(sys.argv[1]); R=pickle.load(open('runs/op/%s_x.pkl'%nm,'rb'))
    for r in R:
        if r[0]!='pruned' or sys.argv[3:]==['all']: t=time.time(); q=solve3(Inst(nm),r[3],lam,float(sys.argv[2]),r[0]!='pruned'); print('RESULT threshold %.5f'%lam,q[0],'nodes',q[2],'left',q[3] if q[0]!='open' else q[1],'%.0fs'%(time.time()-t),str(r[3])[:120],flush=True)
