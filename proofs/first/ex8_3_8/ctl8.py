"""python ctl8.py state.pkl seconds seed : controls for ex8_3_8. (1) boxes around the levels of the listed point never get a bound below its value; (2) with a target below the listed value no such box closes; (3) damaged certificates are rejected by the judge in cert5.py"""
import sys; f_,TL,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); sys.argv=['x',f_]
import time; from cert5 import *; from nl import *; t0=time.time(); rng=np.random.default_rng(seed)
R_=read('ex8_3_8'); g=[q for q in ('../../../public/solutions/points/ex8_3_8.sol','ex8_3_8.sol') if os.path.exists(q)][0]; y_=np.array(solx(R_,{q.split()[0]:float(q.split()[1]) for q in open(g) if len(q.split())==2}))
print('stored point: violation %.1e objective %.10f'%(violation(R_,y_),objective(R_,y_))); a_=y_[35:60].reshape(5,5)[:,0]; b_=y_[35:60].reshape(5,5)[:,1]; V_=y_[96:101]/100; o=np.argsort(-a_); a_,b_,V_=a_[o],b_[o],V_[o]; v0=.6*(b_@V_); print('levels',a_,'outlet b',b_,'volume per feed',V_,'value .6*sum(b V) %.9f'%v0,'on the limit curve?',[round(P.bmax(x)-y,6) for x,y in zip(a_,b_)])
Q=M.Prob(8,-1e-3); lo=9.; n=c=dmg=rej=0; dd=[]
while time.time()-t0<TL:
    w=.05*rng.random()*np.exp(rng.normal(size=5)); u=rng.random(5); l=np.maximum(a_-u*w,0); h=np.minimum(l+w,6); e=.1*rng.random()*np.exp(rng.normal(size=5)); kw=dict(bl=np.maximum(b_-e*rng.random(5),0),bh=b_+e*rng.random(5)+1e-9) if rng.random()<.6 else {}; nb=int(rng.choice([12,18]))
    r=M.box(P,l,h,nb=nb,rounds=40,full=True,cert=True,**kw)
    if r[3] is None: continue
    n+=1; b,inn=judge(r[3],l,h,r[4],nb,rng); lo=min(lo,b-v0,r[0]-v0); dd.append(b-v0); c+=M.box(Q,l,h,nb=nb,rounds=40,stop=Q.lim,**kw)[0]<=Q.lim
    x=r[3].copy(); i=int(rng.integers(43+20*(nb+1)))
    if i<31 or i>=43: x[i]+=rng.choice([-1,1])*.05; b2,_=judge(x,l,h,r[4],nb,rng); dmg+=1; rej+=b2>b+1e-6
print('boxes around the listed levels',n,'smallest bound minus listed value %.2e (must be >= 0) median %.3f'%(lo,np.median(dd)),'closed with a target below the listed value',c,'(must be 0); damaged certificates',dmg,'with a worse bound',rej)
