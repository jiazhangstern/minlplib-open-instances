"""ellpack.py seconds seed : multistart local search for the smallest box of all five ellipsoids (sub.py), best packing stored in ell5.pkl"""
import sys,pickle,os; from sub import *
def job(a):
    seed,tl=a; import sub; nm='12345'; B=CASE[nm]; m=5; r=np.random.default_rng(seed); pr=[(i,j) for i in range(m) for j in range(i)]; t0=time.time(); cur=None; best=None; k=0
    def con(x):
        L=x[:3]; c=x[3:18].reshape(m,3); M=np.array([rot(q)*b for q,b in zip(x[18:38].reshape(m,4),B)]); N=x[38:].reshape(-1,3); h=np.sqrt((M**2).sum(2)); I,J=np.array(pr).T; n2=np.sqrt((N**2).sum(1)); S=lambda K:np.sqrt((np.einsum('pi,pij->pj',N,M[K])**2).sum(1))
        return np.concatenate([(c-h).ravel(),(L-c-h).ravel(),(np.einsum('pi,pi->p',N,c[I]-c[J])-S(I)-S(J))/n2])
    f=lambda x:(x[0]*x[1]*x[2],np.r_[x[1]*x[2],x[0]*x[2],x[0]*x[1],np.zeros(len(x)-3)])
    while time.time()-t0<tl:
        k+=1
        if cur is not None and r.random()<.7:
            x=cur[1].copy(); u=r.random()
            if u<.4: i,j=r.choice(m,2,replace=False); t=x[3+3*i:6+3*i].copy(); x[3+3*i:6+3*i]=x[3+3*j:6+3*j]; x[3+3*j:6+3*j]=t
            elif u<.7: i=r.integers(1,m); x[3+3*i:6+3*i]=r.uniform(.15,.85,3)*x[:3]; x[18+4*i:22+4*i]=r.normal(size=4)
            x[3:18]+=r.normal(size=15)*r.choice([.03,.1,.3]); q=x[18:38].reshape(5,4); q/=np.linalg.norm(q,axis=1)[:,None]; q+=r.normal(size=(5,4))*r.choice([.02,.1,.3])
        else: L=r.uniform(2.1,5,3); L*=(r.uniform(36,50)/L.prod())**(1/3); x=np.r_[L,(r.uniform(.2,.8,(m,3))*L).ravel(),r.normal(size=20),np.zeros(30)]
        c=x[3:18].reshape(m,3); N=np.array([c[i]-c[j] for i,j in pr])+1e-6; x[38:]=(N/np.linalg.norm(N,axis=1)[:,None]).ravel()
        try: s=minimize(f,x,jac=True,constraints=dict(type='ineq',fun=con),method='SLSQP',options=dict(maxiter=120,ftol=1e-8))
        except Exception: continue
        if con(s.x).min()>-1e-6 and s.x[:3].min()>1:
            if cur is None or s.fun<cur[0]+.2*r.exponential(): cur=(s.fun,s.x)
            if best is None or s.fun<best[0]-1e-6: best=(s.fun,s.x,time.time()-t0)
    return seed,k,best,con(best[1]).min()
if __name__=='__main__':
    tl,sd=float(sys.argv[1]),int(sys.argv[2])
    with Pool(4) as p: R=p.map(job,[(sd+i,tl) for i in range(4)],chunksize=1)
    for s,k,b,v in R: print('seed',s,'starts',k,'volume %.7f slack %.1e after %.0fs'%(b[0],v,b[2]),b[1][:3].round(4))
    b=min((r[2] for r in R),key=lambda z:z[0]); o=pickle.load(open('ell5.pkl','rb')) if os.path.exists('ell5.pkl') else None
    if o is None or b[0]<o[0]: pickle.dump(b,open('ell5.pkl','wb'))
