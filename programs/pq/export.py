"""pq/export.py in.pkl out.npz : exact-double certificate from the solver state; also the size of the change made by rounding"""
import sys; sys.path.insert(0,'pq'); from cen import *
d=pickle.load(open(sys.argv[1],'rb')); p=Pop(d['NE'],5); p.B=d['B']; p.n=n=p.B.shape[1]; C=Cen(p,d['v'],1e3); Q,_=C.unpack(d['y']); S=[];M=[]
for s in range(1,8): A,m=Q[s]; A=A.copy(); A[np.arange(1,n+1),np.arange(1,n+1)]+=m; S.append(.5*(A+A.T)); M.append(m)
np.savez(sys.argv[2],NE=d['NE'],B=p.B,S=np.array(S),M=np.array(M),v=d['v'],Y=p.Y/SC); print('bound',d['v']*SC*SC*1e3,'basis',n,'Y rows',p.Y.shape)
