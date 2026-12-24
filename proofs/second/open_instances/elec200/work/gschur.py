"""S = A' diag(w) A on the graphics processor (MLX, single precision), optionally with split numbers for nearly double accuracy.
split: B = sqrt(w) A / c (|B|<=1) = h1/2^7 + h2/2^15 + r;  h1'h1, h1'h2 and h2'h2 are sums of integers and exact, the products with r are small, so their rounding hardly matters."""
import os; os.environ['MLX_ENABLE_TF32']='0'        # the default of MLX rounds to 10 bits
import numpy as np, numba as nb, mlx.core as mx
@nb.njit(parallel=True)
def colmax(A,s):
    m,n=A.shape; K=8; T=np.zeros((K,n))
    for k in nb.prange(K):
        for i in range(m*k//K,m*(k+1)//K):
            for j in range(n):
                v=abs(A[i,j])*s[i]
                if v>T[k,j]: T[k,j]=v
    c=np.zeros(n)
    for k in range(K): c=np.maximum(c,T[k])
    return np.where(c>0,c,1.)
@nb.njit(parallel=True)
def scaled(A,s,H):
    m,n=A.shape
    for i in nb.prange(m):
        for j in range(n): H[i,j]=A[i,j]*s[i]
@nb.njit(parallel=True)
def split(A,s,ci,H1,H2,R):
    m,n=A.shape
    for i in nb.prange(m):
        for j in range(n):
            b=A[i,j]*s[i]*ci[j]; h=np.rint(b*128.); b-=h/128.; g=np.rint(b*32768.); H1[i,j]=h; H2[i,j]=g; R[i,j]=b-g/32768.
@nb.njit(parallel=True)
def colsq(A,s,ci):
    m,n=A.shape; K=8; T=np.zeros((K,n))
    for k in nb.prange(K):
        for i in range(m*k//K,m*(k+1)//K):
            for j in range(n): T[k,j]+=(A[i,j]*s[i]*ci[j])**2
    return T.sum(0)
class Schur:
    def __init__(s,A,B=1024):
        s.A=A; s.B=B; s.stream=A.size*4>float(os.environ.get('TP3GPU','9'))*1e9      # large matrices are converted block by block, not kept in single precision
        if not s.stream: s.G=[mx.array(A[i:i+512].astype(np.float32)) for i in range(0,len(A),512)]; mx.eval(s.G)
    def single(s,w):
        q=np.sqrt(w).astype(np.float32); S=None; i=0
        if s.stream:
            m,n=s.A.shape; H=np.empty((s.B,n),np.float32); qd=np.sqrt(w)
            for i in range(0,m,s.B): k=min(s.B,m-i); scaled(s.A[i:i+k],qd[i:i+k],H[:k]); X=mx.array(H[:k]); C=X.T@X; S=C if S is None else S+C; mx.eval(S); del X,C
            o=np.array(S).astype(float); del S; mx.clear_cache(); return o
        for G in s.G: X=G*mx.array(q[i:i+len(G)])[:,None]; C=X.T@X; S=C if S is None else S+C; mx.eval(S); i+=len(G)
        o=np.array(S).astype(float); del S; mx.clear_cache(); return o
    def fine(s,w):
        A=s.A; m,n=A.shape; q=np.sqrt(w); c=colmax(A,q); ci=1/c; B=s.B; H1=np.empty((B,n),np.float32); H2=np.empty_like(H1); R=np.empty_like(H1); I11=mx.zeros((n,n),mx.int32); I12=mx.zeros((n,n),mx.int32); I22=mx.zeros((n,n),mx.int32); T=mx.zeros((n,n)); Q=mx.zeros((n,n)); assert (colsq(A,q,ci)*2.**14).max()<2.**30
        for i in range(0,m,B):
            k=min(B,m-i); split(A[i:i+k],q[i:i+k],ci,H1[:k],H2[:k],R[:k]); h1,h2,r=mx.array(H1[:k]),mx.array(H2[:k]),mx.array(R[:k]); t=h1.T; h=h1/128.+h2/32768.; I11=I11+(t@h1).astype(mx.int32); I12=I12+(t@h2).astype(mx.int32); I22=I22+(h2.T@h2).astype(mx.int32); T=T+h.T@r; Q=Q+r.T@r; mx.eval(I11,I12,I22,T,Q)
        I12=I12+I12.T; T=T+T.T; mx.eval(I12,T); S=np.array(I11).astype(float); S/=2.**14; S+=np.array(I12)*2.**-22; S+=np.array(I22)*2.**-30; S+=np.array(T); S+=np.array(Q); del I11,I12,I22,T,Q; mx.clear_cache(); S*=c[:,None]; S*=c; return S
if __name__=='__main__':
    import time; r=np.random.default_rng(1); m,n=20000,3000; A=r.standard_normal((m,n))@np.diag(np.exp(r.standard_normal(n)*2)); w=np.exp(r.standard_normal(m)*6); E=A*np.sqrt(w)[:,None]; t=time.time(); S=E.T@E; print('cpu double %.2f s'%(time.time()-t)); d=np.sqrt(np.diag(S)); G=Schur(A)
    for nm in ('single','fine','single','fine'): t=time.time(); X=getattr(G,nm)(w); print(nm,'%.2f s'%(time.time()-t),'largest error relative to the diagonal %.1e'%(abs(X-S)/d/d[:,None]).max(),flush=True)
