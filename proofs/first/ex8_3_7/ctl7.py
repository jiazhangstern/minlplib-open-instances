"""python ctl7.py seconds seed : controls. (1) boxes around the listed levels never get a bound below the listed value; (2) with a target below the listed value (gap -1e-4) no such box closes; (3) damaged certificates are rejected by the judge in cert5.py"""
import sys; TL,seed=float(sys.argv[1]),int(sys.argv[2]); sys.argv=['x','runs/bb5_7.pkl']
import time; from cert5 import *; t0=time.time(); rng=np.random.default_rng(seed); A0=np.array([5.07448618,4.31308439,3.68272766,3.15757315,2.71735458]); v0=.6*M.TH; lo=9.; n=c=0; dmg=rej=0
from nl import *
R_=read('ex8_3_7'); import glob; f_=[f for f in ('../../../solutions/points/ex8_3_7.sol','ex8_3_7.sol') if os.path.exists(f)][0]
y_=solx(R_,{q.split()[0]:float(q.split()[1]) for q in open(f_) if len(q.split())==2}); y_=np.array(y_); print('stored point: violation %.1e objective %.10f'%(violation(R_,y_),objective(R_,y_))); a_=y_[37:62].reshape(5,5)[:,0]; V_=y_[96:101]/100
v0=y_[0]-.6*P.th*(a_@V_)          # value of the stored network for the ratio P.th used in the certificate
print('levels',np.sort(a_)[::-1])
Q=M.Prob(7,-1e-4)
while time.time()-t0<TL:
    w=.02*np.exp(rng.normal(size=5)); u=rng.random(5); l=A0-u*w; h=l+w; nb=int(rng.choice([12,18,26])); r=M.box(P,l,h,nb=nb,rounds=40,cert=True); n+=1; b,inn=judge(r[3],l,h,r[4],nb,rng); lo=min(lo,b-v0,r[0]-v0)
    q=M.box(Q,l,h,nb=nb,rounds=40,stop=Q.lim); c+=q[0]<=Q.lim
    x=r[3].copy(); i=int(rng.integers(43+20*(nb+1))); 
    if i<31 or i>=43: x[i]+=rng.choice([-1,1])*.02; b2,_=judge(x,l,h,r[4],nb,rng); dmg+=1; rej+=b2>P.lim
print('boxes around the listed levels',n,'smallest bound minus listed value %.2e (must be >= 0)'%lo,'closed with a target below the listed value',c,'(must be 0); damaged certificates',dmg,'rejected',rej,'listed value of this form %.9f'%v0)
