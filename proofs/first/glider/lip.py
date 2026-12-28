"""lip.py FILE: slope limit for the cost table val-F-V of a data file (guide only). The edge of the reachable set is a jump of the cost; it is replaced by a slope L_n = LIP (1 + 6 exp(-n/15) + 25 exp(-(N-n)/6)) km per unit of s, and rounded where the cost is above 30 km."""
import numpy as np,sys,os; from numba import njit,prange; from scipy.ndimage import gaussian_filter
@njit(parallel=True,cache=True)
def lipn(C,L,dl):
    N,m,_=C.shape
    for n in prange(1,N):
        A=C[n]; a=L[n]*dl; b=a*np.sqrt(2.)
        for _ in range(2):
            for i in range(m):
                for j in range(m):
                    z=A[i,j]
                    if i>0:
                        z=min(z,A[i-1,j]+a)
                        if j>0: z=min(z,A[i-1,j-1]+b)
                        if j<m-1: z=min(z,A[i-1,j+1]+b)
                    if j>0: z=min(z,A[i,j-1]+a)
                    A[i,j]=z
            for i in range(m-1,-1,-1):
                for j in range(m-1,-1,-1):
                    z=A[i,j]
                    if i<m-1:
                        z=min(z,A[i+1,j]+a)
                        if j>0: z=min(z,A[i+1,j-1]+b)
                        if j<m-1: z=min(z,A[i+1,j+1]+b)
                    if j<m-1: z=min(z,A[i,j+1]+a)
                    A[i,j]=z
def limit(Fa,Va,val,S0,LIP=None):      # val in km; Fa is changed in place
    N,m,_=Fa.shape; LIP=LIP or float(os.environ.get('LIP','200')); n=np.arange(N); L=LIP*(1+6*np.exp(-n/15.)+25*np.exp(-(N-n)/6.)); C=np.minimum(val-Fa.astype(np.float64)-Va,5000.); C[0]=0; o=C.copy(); lipn(C,L,2*S0/(m-1))
    for k in range(1,N): w=np.clip((C[k]-30)/40,0,1); w=w*w*(3-2*w); C[k]=(1-w)*C[k]+w*gaussian_filter(C[k],1.5); Fa[k]=val-Va[k]-C[k]
    print('slope limit %g: share of states changed by more than 1 km %.4f'%(LIP,(abs(C-o)[1:]>1).mean()))
if __name__=='__main__':
    f=sys.argv[1]; b=np.memmap(f,np.uint8,'r+'); N,m=np.frombuffer(b[:8].tobytes(),np.int32); q=np.frombuffer(b[8:88].tobytes(),np.float64); p=88+8*2*N+8*4*N; Fa=np.memmap(f,np.float32,'r+',offset=p,shape=(N,m,m)); Va=np.memmap(f,np.float32,'r',offset=p+4*int(N)*int(m)*int(m),shape=(N,m,m)); G=np.array(Fa); limit(G,np.array(Va),q[6],q[7]); Fa[:]=G; Fa.flush()
