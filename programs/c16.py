from strip import *; from chim import ising; import sys
from nl import *
def run(nm,D,w,starts,tl,th=None,target=None,best=None,threads=5,SC=1024,lam0=1.):
    a=load('runs/%s.chi'%nm,16); S=Dec(a,w,starts,SC,th,threads); return a,S,optimise(S,target,tl,np.random.default_rng(0),best,lam0=lam0)
if __name__=='__main__':
    nm,Emin,D=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); tl=float(sys.argv[4]); P,N,J,C,sg=ising(nm); f=lambda e:float(-C-Fr(e)/D)
    a,S,(lb,th,ub,s,it)=run(nm,D,4,[0,3,6,9,12],tl,target=Emin); eb=-(-lb//S.SC); print(nm,'w=4: E>=%.3f -> int %d (parity step 2: %d) | objective bound %.3f, listed primal %.3f, my primal %.3f, its %d'%(lb/S.SC,eb,eb,f(eb),f(Emin),f(ub),it))
    np.save('runs/%s.th4.npy'%nm,np.array(th,dtype=object),allow_pickle=True); np.save('runs/%s.s.npy'%nm,s) if s is not None else 0
