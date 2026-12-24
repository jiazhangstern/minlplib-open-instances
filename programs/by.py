"""bayes2: 10 prior counts x; E_i = sum_k a_ik x_k; posterior P(k|i)=a_ik x_k/E_i; row k: c_k x_k - sum_i obs_i P(k|i) = s+ - s-; minimise the sum of |.|"""
import sys; from wno import *
def load(nm):
    P=read(nm); X=[np.array(solx(P,z)) for z in readsol(nm).values()]; X=min(X,key=lambda x:objective(P,x)); nl=[k for k in range(P.m) if P.con[k] and P.con[k][0]!='n']; lin=[k for k in range(P.m) if k not in nl]
    G=np.zeros((10,10)); obs=np.zeros(10); a=np.full((10,10),np.nan); own={}
    def tot(k,x): return activity(P,k,x)
    for k in nl:
        z=np.zeros(P.n); vs=rowvars(P,k); pv=[j for j in vs if j>=10][0]; xs=[j for j in vs if j<10]
        w=[]
        for j in range(10):
            z[:]=0; z[j]=1; w.append(tot(k,z))       # coefficient of the numerator term
        i0=[j for j in range(10) if abs(w[j])>0]
        own[pv]=(k,i0[0] if i0 else None); z[:]=0; z[pv]=1; d=[]
        for j in range(10): z[j]=1; d.append(-(tot(k,z)-w[j])); z[j]=0
        own[pv]=(i0[0],np.array(d),w[i0[0]])
    return P,X,own,lin
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P,X,own,lin=load(nm); D={}
        for pv,(k,d,w) in own.items():
            t=tuple(np.nonzero(d)[0]); D.setdefault(t,[]).append((pv,k,d)); 
        print(nm,'groups',len(D)); A=[]
        for t,l in sorted(D.items()): same=max(abs(l[0][2]-q[2]).max() for q in l); A.append(l[0][2]); print('  support from',t[0]+1,'members',len(l),'rows agree %.0e'%same,'numerator equals own coefficient',max(abs(w-d[k]) for pv,(k,d,w) in own.items() if tuple(np.nonzero(d)[0])==t))
        print('x',np.round(X[:10],6),'E',np.round(np.array(A)@X[:10],5))
        for k in lin: print('  ',{P.vn[j]:round(float(c),6) for j,c in P.J[k].items() if c},P.cl[k],P.cu[k],'act %.8g'%activity(P,k,X)) if k>=65 or k<58 else None
        print('ub',P.ub[:10],P.ub[65:87],'x65',X[65],P.lb[65],P.ub[65],P.vn[65],'slacks',X[66:])
