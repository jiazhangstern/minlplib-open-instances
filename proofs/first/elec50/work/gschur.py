"""S = A' diag(w) A on the processor (replaces the graphics-processor version for small degrees)"""
import numpy as np
from scipy.linalg.blas import dsyrk,ssyrk
class Schur:
    def __init__(s,A): s.A=A
    def _go(s,w,ty,f):
        S=0.; q=np.sqrt(w); n=s.A.shape[1]
        for i in range(0,len(s.A),8192): X=(s.A[i:i+8192]*q[i:i+8192,None]).astype(ty); S=S+f(1.,X.T,lower=0)      # X.T is Fortran ordered
        S=np.asarray(S,float); S=np.triu(S); return np.ascontiguousarray(S+np.triu(S,1).T)
    def single(s,w): return s._go(w,np.float32,ssyrk)
    def fine(s,w): return s._go(w,np.float64,dsyrk)
