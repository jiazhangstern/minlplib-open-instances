"""start.py NAME OUT.npz: start state for opt2.py from the stored root solution (no multipliers for the copies)"""
import sys; from tb import *; import pickle
nm=sys.argv[1]; o=Prob(nm,np.zeros((20,20)),'mbb' in nm); d=pickle.load(open('../w/work/%s.pkl'%nm,'rb')); z=np.load('../w/work/%s_root.npz'%nm); u=np.zeros(o.n); u[d['perm']]=z['u'][:o.n]; u*=np.sign(o.F@u); e=o.G.T@u; en=(e.reshape(E,5)**2/o.Kp).sum(1); lam=np.sort(en)[::-1][int(o.V)]; fs=o.proj(np.repeat(z['b'],5)*(np.tile(1/o.Kp,E)*e))
np.savez(sys.argv[2],x=np.concatenate([e/.05,[lam/1e-3],np.zeros(20*o.np),np.zeros(4*o.np),fs/.05])); print('root bound',o.bound(u,lam,np.zeros((4*o.np,5)),np.zeros(4*o.np),fs)[0])
