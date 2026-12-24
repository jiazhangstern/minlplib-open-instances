"""independent check of a C16 strip certificate (numpy only; shares no code with strip.c).  Reads the .chi couplings and the integer split; checks that the parts sum EXACTLY to SC*original,
recomputes every strip minimum by a different elimination order (spin by spin, column-major inside each row), and prints the implied bound."""
import sys, numpy as np
def strip_min(C,V,H,F):
    R,w=F.shape[:2]; nb=4*w; T=np.zeros((2,)*nb,np.int64)          # axis 4c+j = vertical spin j of column c, index 0 -> +1, 1 -> -1
    sg=np.array([1,-1])
    for r in range(R):
        if r:
            for c in range(w):
                for j in range(4):
                    ax=4*c+j; J=int(V[r-1,c,j]); a,b=np.take(T,0,ax),np.take(T,1,ax); T=np.stack([np.minimum(a+J,b-J),np.minimum(a-J,b+J)],ax)
        for c in range(w):
            for j in range(4): sh=[1]*nb; sh[4*c+j]=2; T=T+(sg*int(F[r,c,0,j])).reshape(sh)
        for k in range(4):                                          # add chain k: message M[h] over the columns seen so far, built as an array over those columns' vertical spins
            M=None
            for c in range(w):
                f=np.full((2,)*4,int(F[r,c,1,k]),np.int64)
                for j in range(4): sh=[1]*4; sh[j]=2; f=f+(sg*int(C[r,c,j,k])).reshape(sh)
                if M is None: M=(f,-f)
                else: q=int(H[r,c-1,k]); up,dn=np.minimum(M[0]+q,M[1]-q),np.minimum(M[0]-q,M[1]+q); M=(np.add.outer(up,f),np.add.outer(dn,-f))
            T=T+np.minimum(*M)
    return int(T.min())
if __name__=='__main__':
    for nm in sys.argv[1:]:
        a=dict(C=np.zeros((16,16,4,4),int),V=np.zeros((16,16,4),int),H=np.zeros((16,16,4),int),F=np.zeros((16,16,2,4),int))
        for l in open('runs/%s.chi'%nm).read().split('\n')[1:]:
            s=l.split()
            if s: a[s[0]][tuple(map(int,s[1:-1]))]=int(s[-1])
        z=np.load('results/chimera/%s.split.npz'%nm); w,st,SC=int(z['w']),z['st'].tolist(),int(z['SC']); tot={k:np.zeros_like(v) for k,v in a.items()}; e=0
        for i,p in enumerate(st):
            t={k:z['%s%d'%(k,i)] for k in 'CVFH'}; assert not t['H'][:,w-1].any() and not t['V'][15].any()
            for k in 'CVF': tot[k][:,p:p+w]+=t[k]
            tot['H'][:,p:p+w-1]+=t['H'][:,:w-1]; e+=strip_min(t['C'],t['V'],t['H'],t['F'])
        ok=all((tot[k]==SC*a[k]).all() for k in a); s=np.load('results/chimera/%s.point.npy'%nm).astype(int); v,h=s[:,:,0],s[:,:,1]; E=int((a['C']*v[:,:,:,None]*h[:,:,None,:]).sum()+(a['V'][:-1]*v[:-1]*v[1:]).sum()+(a['H'][:,:-1]*h[:,:-1]*h[:,1:]).sum()+(a['F']*s).sum())
        lb=-(-e//SC); par=sum(int(abs(x).sum()) for x in a.values())%2; par_ok=(E-par)%2==0; lb+=(lb-par)%2      # every energy is congruent to the sum of couplings mod 2
        print(nm,'parts sum exactly:',ok,'| sum of strip minima %d/%d => E >= %d, with parity (point has it: %s) E >= %d | energy of stored point %d | optimal: %s'%(e,SC,-(-e//SC),par_ok,lb,E,ok and par_ok and lb==E),flush=True)
