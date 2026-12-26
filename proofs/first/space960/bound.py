"""bound.py: solves the relaxation (relax.py) and stores the cuts (member, p, q) and all multipliers in cert.npz"""
from relax import *
r=R(np.full(n,-12.5),np.full(n,25.),np.ones(n),np.full(n,10.),np.full(m,-15.),np.full(m,15.)); v=r.run(200,1e-5); r.h.run(); v=r.h.getInfo().objective_function_value; x=np.array(r.h.getSolution().col_value); y=np.array(r.h.getSolution().row_dual); a=x[m+2*n:m+3*n]
print('LP value',v,'cuts',r.cuts,'F.u',F@x[:m],'limit',15*F.sum(),'areas at 1:',(a<1.0001).sum(),'at 10:',(a>9.9999).sum()); np.savez_compressed('cert.npz',y=y,C=np.array(r.C)); np.save('x1.npy',x)
