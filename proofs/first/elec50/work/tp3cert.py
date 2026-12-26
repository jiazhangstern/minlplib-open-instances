"""turn a solution vector of tp3b.py/tp3mix.py into a certificate (a_l and factors G_k).  python tp3cert.py IN.npz N dL d3 OUT.npz"""
import sys; sys.path[:0]=['work','.']; import numpy as np, tp3b as T
z=np.load(sys.argv[1]); N,dL,d3=map(int,sys.argv[2:5]); md=T.Md(N,dL,d3); x=z['x']; a=x[:dL+1].copy(); a[1:]=np.maximum(a[1:],0); out=dict(N=N,dL=dL,d3=d3,a=a)
for k,F in enumerate(md.mats(x)): w,V=np.linalg.eigh((F+F.T)/2); out['G%d'%k]=V*np.sqrt(np.maximum(w,0))
np.savez(sys.argv[5],**out); print('value',md.c@x)
