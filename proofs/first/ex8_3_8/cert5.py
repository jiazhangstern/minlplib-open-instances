"""python cert5.py state.pkl workers seconds [part parts] : independent replay of a box cover (ex8_3_7: levels only; ex8_3_8: levels and outlet b).
(1) coverage: the start boxes tile the sorted level space and every split box is the union of its two halves; boxes without a sorted tuple are recognised here
(2) every closed box is solved again with other LP settings; the certificate is then judged by the code below, written from the definition, not by boxlp: conditions at the grid corners with their
    remainder terms, the worst b of every source stream in closed form, bound = V0 + 10*sum(eps)+100*sum(nu)+eps_g, all violations charged
(3) the conditions are evaluated at random points inside the cells without remainder terms"""
import os; os.environ['OMP_NUM_THREADS']='1'
import sys,time,pickle,itertools,json,multiprocessing as mp; import numpy as np
S=pickle.load(open(sys.argv[1],'rb')); NM=S['nm']
if NM==7: import boxlp as M
else: import boxb as M
P=M.Prob(NM,S['fac']); G=P.g; CA,CB=P.co
def judge(x,l,h,B,nb,rng,npt=400):
    """x: LP solution vector (layout of box()); returns proved bound, worst interior value"""
    nq=nb+1; c=(l+h)/2; A=np.stack([l,h],1); v=x[1:31].reshape(5,6); V=lambda i,a,b:(v[i,0]+v[i,3]*(a-c[i]))+(v[i,1]+v[i,4]*(a-c[i]))*b+(v[i,2]+v[i,5]*(a-c[i]))*b*b
    pa=x[43:43+10*nq].reshape(5,2,nq); pb=x[43+10*nq:43+20*nq].reshape(5,2,nq); lam=x[42]; ha=h-l; gfun=lambda a,b:b if NM==7 else -lam*(a-.3); eps=np.zeros(5); nu=np.zeros(5); eg=0.; inn=np.inf
    for k in range(5):
        hb=np.diff(B[k]); b=B[k]; a=A[k]; dpa=(pa[k,1]-pa[k,0]); dpb=np.diff(pb[k],axis=1)                          # differences, cells in b
        t2=v[k,2]+v[k,5]*(a-c[k])
        if not t2.min()>-1e-7: return 99.,0.          # not convex in b: this certificate is rejected
        ra=np.maximum(0,ha[k]/4*np.maximum(dpa[:-1],dpa[1:])); rb=np.maximum(0,np.max([hb/4*dpb[e]-hb**2/4*max(t2[e],0) for e in (0,1)],0)); E=np.full((2,nq),np.inf)
        for e in (0,1):
            Vk=V(k,a[e],b)
            for i in range(5):
                if i==k: continue
                for f in (0,1):
                    ai=A[i,f]; q2=max(v[i,2]+v[i,5]*(ai-c[i]),0.); q1=v[i,1]+v[i,4]*(ai-c[i])-pb[k,e]; lo_,hi_=B[i][0],B[i][-1]; be=np.clip(-q1/(2*q2),lo_,hi_) if q2>1e-13 else np.where(q1<0,hi_,lo_)
                    for z in (be,np.full(nq,lo_),np.full(nq,hi_)): E[e]=np.minimum(E[e],V(i,ai,z)-Vk-pa[k,e]*(ai-a[e])-pb[k,e]*(z-b)-1e-6*abs(min(v[i,2]+v[i,5]*(ai-c[i]),0)))
            E[e]=np.minimum(E[e],x[0]-Vk-pa[k,e]*(6-a[e])-pb[k,e]*(0-b))
            q2=max(t2[e],0); q1=v[k,1]+v[k,4]*(a[e]-c[k])-(1. if NM==7 else 0.); z=np.clip(-q1/(2*q2),B[k][0],B[k][-1]) if q2>1e-13 else (B[k][-1] if q1<0 else B[k][0])
            for y in (z,B[k][0],B[k][-1]): eg=max(eg,gfun(a[e],y)-V(k,a[e],y))
        ec=E.min(0); need=ra+rb; eps[k]=max(0,(need-np.minimum(ec[:-1],ec[1:])).max())
        # rate: p.r - cost at the corners plus remainder
        f=np.stack([-pa[k,e]*(a[e]**2+.6*a[e])+pb[k,e]*(G*a[e]**2-.6*b-.1*b*b)-(CA*a[e]+CB*b) for e in (0,1)]); s1=np.zeros(nb); s2=np.zeros(nb)
        for e in (0,1):
            for d in (0,1):
                q=np.arange(nb)+d; s1=np.maximum(s1,ha[k]/8*(2*dpa[q]*(2*a[e]+.6)-4*G*a[e]*(pb[k,1]-pb[k,0])[q])+ha[k]**2/8*(2*pa[k,e,q]-2*G*pb[k,e,q])); s2=np.maximum(s2,hb/8*2*dpb[e]*(.6+.2*b[q])+hb**2/8*.2*pb[k,e,q])
        fc=f.max(0); nu[k]=max(0,(np.maximum(fc[:-1],fc[1:])+s1+s2).max())
    # interior points, straight from the definition
    for _ in range(npt):
        k=rng.integers(5); u=rng.random(); a_=l[k]+u*ha[k]; q=rng.integers(nb); w=rng.random(); b_=B[k][q]+w*(B[k][q+1]-B[k][q]); ip=lambda p:(1-u)*((1-w)*p[k,0,q]+w*p[k,0,q+1])+u*((1-w)*p[k,1,q]+w*p[k,1,q+1]); p1,p2=ip(pa),ip(pb); i=rng.integers(6)
        if i==k: i=5
        if i==5: val=x[0]-V(k,a_,b_)-p1*(6-a_)+p2*b_
        else: ai=l[i]+rng.random()*ha[i]; bi=B[i][0]+rng.random()*(B[i][-1]-B[i][0]); val=V(i,ai,bi)-V(k,a_,b_)-p1*(ai-a_)-p2*(bi-b_)
        inn=min(inn,val+eps[k]+1e-12,nu[k]+1e-12-(-p1*(a_*a_+.6*a_)+p2*(G*a_*a_-.6*b_-.1*b_*b_)-CA*a_-CB*b_),V(k,a_,b_)-gfun(a_,b_)+eg+1e-12)
    return x[0]+10*eps.sum()+100*nu.sum()+eg,inn
def one(z):
    key,rec=z; l,h=np.array(rec[0]),np.array(rec[1]); kw=dict(bl=rec[2],bh=rec[3]) if NM==8 else {}; nb,v=rec[-2:]; rng=np.random.default_rng(abs(hash(key))%2**32)
    for nb2,rd in ((nb,40),(nb+4,40),(nb+8,60)):
        r=M.box(P,l,h,nb=nb2,rounds=rd,stop=P.lim-2e-7,full=True,cert=True,**kw)
        if r[3] is None: continue
        bd,inn=judge(r[3],l,h,r[4],nb2,rng)
        if bd<=P.lim: return key,bd,inn,True
    return key,bd if r[3] is not None else 9.,inn if r[3] is not None else 0.,False
if __name__=='__main__':
    NW=int(sys.argv[2]); TL=float(sys.argv[3]); part,parts=(int(sys.argv[4]),int(sys.argv[5])) if len(sys.argv)>5 else (0,1); t0=time.time(); D=S['done']; bad=0; vol=0.
    def sub(key,l,h,extra):          # recursion over the tree
        global bad
        if key in S['split']:
            j,m=S['split'][key][:2]; 
            for s in (0,1):
                q=[l.copy(),h.copy()]+[e.copy() for e in extra]; sep='' if ('.' in key) else '.'
                q[(1 if s==0 else 0) if j<5 else (3 if s==0 else 2)][j%5]=m
                if NM==8: q[3]=np.minimum(q[3],[P.bmax(y) for y in q[0]])
                sub(key+sep+'01'[s],q[0],q[1],q[2:])
            return
        if key not in D: bad+=1; return
        r=D[key]
        if r[-2]==-1:
            if all(h[i]>=l[i+1] for i in range(4)) and not (NM==8 and (extra[1]<extra[0]).any()): bad+=1
            return
        if not (np.array(r[0])<=l+1e-15).all() or not (np.array(r[1])>=h-1e-15).all() or (NM==8 and not ((r[2]<=extra[0]).all() and (r[3]>=extra[1]).all())): bad+=1
    if NM==7: e=np.linspace(0,6,9); root=[('r'+''.join(map(str,c)),c) for c in itertools.product(range(8),repeat=5) if all(c[i]>=c[i+1] for i in range(4))]
    else: e=np.array([0,.03,.3,.8,1.5,2.5,3.5,4.5,5.25,6.]); root=[('r'+''.join(map(str,c))+'.',c) for c in itertools.product(range(len(e)-1),repeat=5) if all(c[i]>=c[i+1] for i in range(4))]
    assert e[0]==0 and e[-1]==6
    for key,c in root: l=np.array([e[i] for i in c],float);h=np.array([e[i+1] for i in c],float); sub(key,l,h,[np.zeros(5),np.array([P.bmax(y) for y in l])] if NM==8 else [])
    OK_=sys.argv[1].replace('.pkl','')+'_judged%d.pkl'%part; seen=pickle.load(open(OK_,'rb')) if os.path.exists(OK_) else {}; L0=[z for z in sorted(D.items()) if z[1][-2]!=-1][part::parts]; L=[z for z in L0 if z[0] not in seen]; print('judged before',len(L0)-len(L),flush=True); print('coverage: start boxes',len(root),'faults',bad,'waiting',len(S['todo']),'stuck',len(S.get('stuck',[])),'closed boxes',len(L),flush=True); fail=[]; mx=-9; mi=9; n=0
    with mp.get_context('fork').Pool(NW) as pool:
        for key,bd,inn,ok in pool.imap_unordered(one,L,chunksize=4):
            seen[key]=(bd,inn,ok); n+=1; mx=max(mx,bd if ok else -9); mi=min(mi,inn); fail+=[] if ok else [(key,bd)]
            if n%200==0: pickle.dump(seen,open(OK_+'.tmp','wb')); os.replace(OK_+'.tmp',OK_); print(n,'of',len(L),'largest bound %.7f limit %.7f'%(mx,P.lim),'worst interior %.1e'%mi,'failed',len(fail),'%.0fs'%(time.time()-t0),flush=True)
            if time.time()-t0>TL: print('time is up'); pool.terminate(); break
    pickle.dump(seen,open(OK_+'.tmp','wb')); os.replace(OK_+'.tmp',OK_); K={z[0] for z in L0}; seen={k:v for k,v in seen.items() if k in K}; fail=[(k,v[0]) for k,v in seen.items() if not v[2]]
    print('REPLAY',NM,'limit %.8f'%P.lim,'part',part,'of',parts,'boxes judged',len(seen),'of',len(L0),'largest bound %.8f'%max([v[0] for v in seen.values() if v[2]]+[-9]),'worst interior value %.1e'%min([v[1] for v in seen.values()]+[9]),'coverage faults',bad,'failed',len(fail),fail[:5],'ALL PASSED' if len(seen)==len(L0) and not fail and not bad and not S['todo'] and not S.get('stuck') else 'NOT COMPLETE','%.0fs'%(time.time()-t0))
