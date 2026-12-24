"""arki0015 (maximise 272.29978): 11 regions, 23 years.  Upper bound model: all energy spending in technology E (F is dominated: same weights, lower start), so U = E^.15 (Y-E)^.85 * g(z), g=(1+5/(1+30exp(-z)))^.15, z=weights.K, K(t+1)=.5K(t)+5E(t) for the 5 leader regions.
LP relaxation: concave envelope of g on the z range, tangents of h(E)=E^.15(Y-E)^.85, McCormick for g*h; ranges tightened by LPs under objective >= target."""
import sys,time,re,pickle,numpy as np,highspy; from wno import *
P=read('arki0015'); X=min([solx(P,z) for z in readsol('arki0015').values()],key=lambda x:objective(P,x)); X=np.array(X,float); og=dict(P.g.items() if isinstance(P.g,dict) else enumerate(P.g)); T=23
Y=np.array([[-P.cl[759+23*r+t] for t in range(T)] for r in range(11)]); D=np.array([[-float(og[(68+r)*23+t]) for t in range(T)] for r in range(11)])
EK={63:1,64:6,65:7,66:8,67:10}; FK={47:1,48:6,49:7,50:8,51:10}; LD=[1,6,7,8,10]; ix={l:i for i,l in enumerate(LD)}
def wts(i,t):
    s_=str(s(P.con[253+23*i+t])); return {int(b)//23:-float(a) for a,b in re.findall(r'\((-?[\d.e-]+)\*x(\d+)\)',s_)}
W=np.zeros((11,T,5))
for r in range(11):
    for t in range(T):
        a={EK[b]:c for b,c in wts(11+r,t).items()}; f={FK[b]:c for b,c in wts(r,t).items()}; assert a==f,(r,t,a,f)
        for l,c in a.items(): W[r,t,ix[l]]=c
E0=np.array([P.lb[l*23] for l in LD]); K0=np.array([P.lb[b*23] for b in (63,64,65,66,67)]); K1=.5*K0+5*E0
g=lambda z:(1+5/(1+30*np.exp(-z)))**.15
def dg(z): e=30*np.exp(-z); m=1+5/(1+e); return .15*m**(-.85)*5*e/(1+e)**2
h=lambda e,y:e**.15*(y-e)**.85
dh=lambda e,y:h(e,y)*(.15/e-.85/(y-e))
V0=float(sum(D[r,0]*X[(68+r)*23] for r in range(11)))   # year 0: E, F and both stocks are fixed numbers, Q=Y-E-F, so utility is a constant
assert all(P.lb[b*23]==P.ub[b*23] for r in range(11) for b in (r,11+r)) and all(P.lb[b*23]==P.ub[b*23] for b in list(EK)+list(FK)) and (K1>=.5*np.array([P.lb[b*23] for b in FK])+5*np.array([P.lb[(11+l)*23] for l in LD])).all()
def J(E):   # E: 11 x 23
    K=np.zeros((5,T)); K[:,0]=K0
    for t in range(1,T): K[:,t]=.5*K[:,t-1]+5*E[LD,t-1]
    z=np.einsum('rtl,lt->rt',W,K); return V0+float((D*g(z)*h(E,Y))[:,1:].sum()),z,K
def envg(a,b,n=9):
    """tangent lines (slope, intercept) of the concave envelope of g on [a,b]"""
    zz=np.linspace(a,b,2001); gg=g(zz); H=[0]
    for i in range(1,2001):
        while len(H)>1 and (gg[H[-1]]-gg[H[-2]])*(zz[i]-zz[H[-1]])<=(gg[i]-gg[H[-1]])*(zz[H[-1]]-zz[H[-2]]): H.pop()
        H.append(i)
    L=[]
    if b-a<1e-9: return [(0.,float(g(b)))]
    sl=np.array([(gg[H[i+1]]-gg[H[i]])/(zz[H[i+1]]-zz[H[i]]) for i in range(len(H)-1)]); pick=np.unique(np.linspace(0,len(sl)-1,n).astype(int)); big=[i for i in range(len(sl)) if H[i+1]-H[i]>1]
    for i in sorted(set(pick)|set(big)): 
        c=float((gg-sl[i]*zz).max()); step=(b-a)/2000; L.append((float(sl[i]),c+.15*step*step))   # g'' <= 1.2 in absolute value: grid error <= step^2*1.2/8
    return L
if __name__=='__main__':
    E=np.array([X[r*23:r*23+23]+X[(11+r)*23:(11+r)*23+23] for r in range(11)]); E[:,0]=[X[r*23] for r in range(11)]; print('listed',-objective(P,X),'moved to one technology',J(E)[0])
    from scipy.optimize import minimize
    st=np.array([[.15*Y[r,t] for t in range(T)] for r in range(11)]); st[:,0]=E[:,0]; v=[(l,t) for l in LD for t in range(1,T-1)]
    def f(x): e=st.copy(); e[[a for a,_ in v],[b for _,b in v]]=x; return -J(e)[0]
    r=minimize(f,[E[a,b] for a,b in v],bounds=[(2e-4,.98*Y[a,b]) for a,b in v],method='L-BFGS-B',options=dict(maxiter=400,maxfun=200000)); print('best one-technology value',-r.fun,'relative to listed %.2e'%((-r.fun+objective(P,X))/272.3)); e=st.copy(); e[[a for a,_ in v],[b for _,b in v]]=r.x; np.save('runs/a15_E.npy',e); print('curvature of g: max |g2|',np.abs(np.diff(g(np.linspace(0,30,300001)),2)/1e-8).max())
