"""reduced-cost fixing of on/off decisions: with the saved prices, unit i's problem with one decision flipped must stay within slack=target-bound of its optimum, else the decision is fixed. args: procs"""
import sys; A_=sys.argv[:]; sys.argv=['x','1','1']; exec(open('chplag5.py').read().split("if __name__=='__main__':\n    ITn")[0].replace("if __name__=='__main__' or True:\n    pass",""))
from scipy.sparse import csr_matrix
R=rows(); link,COMP=split(R); COMP=[c for c in COMP if c[1] or any(G[j] for j in c[0]) or any(j in r[2] for r in link for j in c[0])]; X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-5 else 9e9),float)
Lk=csr_matrix(([c for r in link for c in r[2].values()],([i for i,r in enumerate(link) for _ in r[2]],[j for r in link for j in r[2]])),shape=(len(link),P.n)); b=np.array([r[0] for r in link]); eq=np.array([r[0]==r[1] for r in link]); lam=np.load('runs/chp5_lam0.npy'); assert (lam[~eq]>=0).all(); red=G-Lk.T@lam; TG=UB*float(A_[2] if len(A_)>2 else 1-1e-4)
def flip(a):
    i,j,v,cut=a; cols,rw=COMP[i]; pos={c:q for q,c in enumerate(cols)}
    if i not in HS: sub((i,red[cols],1e-6))
    h=HS[i]; q=pos[j]; h.changeColBounds(q,float(v),float(v)); h.setOptionValue('objective_bound',cut+1e-3); h.setOptionValue('mip_rel_gap',1e-6); h.setOptionValue('time_limit',h.getRunTime()+60.); h.run(); st=h.modelStatusToString(h.getModelStatus()); d_=h.getInfo().mip_dual_bound; h.changeColBounds(q,0.,float(P.ub[j])); h.setOptionValue('objective_bound',highspy.kHighsInf); return i,j,v,st,d_
if __name__=='__main__':
    t0=time.time()
    with mp.get_context('fork').Pool(int(A_[1])) as po:
        rs=po.map(sub,[(i,red[COMP[i][0]],1e-7) for i in range(len(COMP))],chunksize=1); best={r[0]:r[1] for r in rs}; tot=lam@b+sum(best.values()); sl=TG-tot; print('bound %.4f target %.4f slack %.3f'%(tot,TG,sl),'%.0fs'%(time.time()-t0),flush=True)
        jobs=[(i,j,1-int(round(X[j])),best[i]+sl) for i,c in enumerate(COMP) for j in c[0] if j in ISet and j//T in range(14,25)]; free=[]; n=0; vals=[]
        for i,j,v,st,d_ in po.imap_unordered(flip,jobs,chunksize=4):
            n+=1; ex=d_-best[i]
            if st=='Infeasible' or ex>sl+1e-3: vals.append((ex,j))
            else: free.append((round(ex,2),j//T,j%T,v,st))
            if n%100==0: print(n,'of',len(jobs),'not fixed',len(free),'%.0fs'%(time.time()-t0),flush=True)
    print('decisions',len(jobs),'fixed',len(jobs)-len(free),'not fixed',sorted(free)[:80]); pickle.dump((tot,free),open('runs/chpfix_%s.pkl'%(A_[2] if len(A_)>2 else 'a')+'','wb')); print('END')
