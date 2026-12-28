"""sub.py seconds seed : local search (numeric only) for the smallest box that holds a subset of the five ellipsoids of kall_ellipsoids_tc05a, or balls in place of some of them; shows what a proof with these bodies could gain at most"""
import sys,time,numpy as np; from scipy.optimize import minimize; from multiprocessing import Pool
AX=np.array([[1,1.5,2],[.7,1,1.5],[.6,.8,1],[.5,.75,.9],[.3,.6,.8]]); BALL=lambda i:np.full(3,AX[i].min())
CASE={'12':[AX[0],AX[1]],'123':[AX[0],AX[1],AX[2]],'1234':list(AX[:4]),'12345':list(AX),'12+ball3':[AX[0],AX[1],BALL(2)],'12+balls345':[AX[0],AX[1],BALL(2),BALL(3),BALL(4)],'1+balls2345':[AX[0]]+[BALL(i) for i in (1,2,3,4)],'1+balls234':[AX[0]]+[BALL(i) for i in (1,2,3)],'1+ball2':[AX[0],BALL(1)]}
def rot(q): q=q/np.sqrt(q@q); w,x,y,z=q; return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def solve(a):
    nm,seed,tl=a; B=CASE[nm]; m=len(B); r=np.random.default_rng(seed); pr=[(i,j) for i in range(m) for j in range(i)]; t0=time.time(); best=(1e9,None); k=0
    def con(x):
        L=x[:3]; c=x[3:3+3*m].reshape(m,3); M=[rot(q)*b for q,b in zip(x[3+3*m:3+7*m].reshape(m,4),B)]; N=x[3+7*m:].reshape(-1,3); o=[]
        for i in range(m): h=np.sqrt((M[i]**2).sum(1)); o+=[c[i]-h,L-c[i]-h]
        o.append([n@(c[i]-c[j])/np.sqrt(n@n)-np.sqrt(((n@M[i])**2).sum()/(n@n))-np.sqrt(((n@M[j])**2).sum()/(n@n)) for n,(i,j) in zip(N,pr)]); return np.concatenate(o)
    def f(x): return x[0]*x[1]*x[2],np.r_[x[1]*x[2],x[0]*x[2],x[0]*x[1],np.zeros(len(x)-3)]
    while time.time()-t0<tl:
        L=r.uniform(2.3,5,3); c=r.uniform(.2,.8,(m,3))*L; q=r.normal(size=(m,4)); N=np.array([c[i]-c[j] for i,j in pr]); N/=np.linalg.norm(N,axis=1)[:,None]; k+=1
        try: s=minimize(f,np.r_[L,c.ravel(),q.ravel(),N.ravel()],jac=True,constraints=dict(type='ineq',fun=con),method='SLSQP',options=dict(maxiter=150,ftol=1e-9))
        except Exception: continue
        if con(s.x).min()>-1e-6 and s.fun<best[0]: best=(s.fun,s.x)
    return nm,best[0],k,None if best[1] is None else best[1][:3].round(3)
if __name__=='__main__':
    tl=float(sys.argv[1]); sd=int(sys.argv[2])
    with Pool(4) as p:
        for r in p.imap_unordered(solve,[(n,sd+k,tl) for n in CASE for k in (0,1)]): print(r,flush=True)
