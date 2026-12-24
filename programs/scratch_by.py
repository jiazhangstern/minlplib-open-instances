import sys; sys.argv=['by2.py',sys.argv[1],'0','0','1']
exec(open('by2.py').read().split("if __name__=='__main__' and tl>0:")[0])
from scipy.optimize import linprog
x=X[:10].copy(); r=json.load(open('results/%s.json'%nm)) if 'json' in globals() else __import__('json').load(open('results/%s.json'%nm)); bound=r['new_dual']; best=f(x); print('best %.12g bound %.12g margin %.3g'%(best,bound,best-bound),'total obs',o.sum(),'E',np.round(A@x,4))
# successive LP on the original form with every constraint allowed to be off by t: rows c_k x_k - sum o_i P_ik = s, definitions P_ik*E_i = a_ik x_k
for t in (0.,1e-10,1e-9,1e-8,1e-7):
    # effect to first order at the listed point: each of the 10 balance rows may absorb t, each P definition error t/E_i enters weighted by o_i
    J=np.zeros((10,10)); E=A@x; v=np.where(o>0,o/E,0); g=A.T@(1-v); row=x*g; print('  t=%.0e'%t,'balance rows only: %.12g'%np.maximum(abs(row)-t,0).sum(),'passes the bound' if np.maximum(abs(row)-t,0).sum()<bound else 'stays above','| rows and share definitions: %.12g'%np.maximum(abs(row)-t-sum(o[i]*t/E[i] for i in range(10) if o[i]>0),0).sum())
