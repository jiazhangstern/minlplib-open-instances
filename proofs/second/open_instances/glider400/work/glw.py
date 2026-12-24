import sys; sys.path[:0]=['work','.']
from gl import *; import mpmath as mp
N=int(sys.argv[1]); b=np.load(sys.argv[2]); z=b['z']; M=N+1; P=read('glider%d'%N); I=idx(P,N); X,Y,U,V,C=[z[k*M:(k+1)*M].copy() for k in range(5)]; h=z[-1]*100
# Newton in extended precision on the reduced equations, minimum-norm corrections in (vx,vy,cl,h), x and y accumulated
mp.mp.dps=40; m_=mp.mpf
def acc(x,u,v,c): q=(x/100-m_('2.5'))**2; w=v-m_('2.5')*(1-q)*mp.exp(-q); s=mp.sqrt(u*u+w*w); L=m_('7.91')*s*s*c; D=(m_('.26894')+m_('.55102642')*c*c)*s*s; return -(L*w/s+D*u/s)/100,(L*u/s-D*w/s)/100-m_('9.81')
u=[m_(float(t)) for t in U]; v=[m_(float(t)) for t in V]; c=[min(m_('1.4'),max(m_(0),m_(float(t)))) for t in C]; h=m_(float(h)); u[0]=u[N]=m_('13.23'); v[0]=v[N]=m_('-1.288')
import scipy.sparse as sp, scipy.sparse.linalg as sl
def res():
    x=[m_(0)]; y=[m_(1000)]
    for k in range(N): x.append(x[-1]+h/2*(u[k]+u[k+1])); y.append(y[-1]+h/2*(v[k]+v[k+1]))
    a=[acc(x[k],u[k],v[k],c[k]) for k in range(M)]; r=[]
    for k in range(N): r+= [(u[k+1]-u[k])/h-(a[k][0]+a[k+1][0])/2,(v[k+1]-v[k])/h-(a[k][1]+a[k+1][1])/2]
    return x,y,r+[(y[-1]-900)/1000]
def jac():
    R,Cc,W=[],[],[]; hh=float(h)
    def add(i,j,w): R.append(i);Cc.append(j);W.append(w)
    for k in range(M):
        for j,(du,dv,dc) in enumerate(((1e-20,0,0),(0,1e-20,0),(0,0,1e-20))):
            if j<2 and k in (0,N): continue
            if j==2 and (c[k]<=1e-9 or c[k]>=1.4-1e-9): continue
            x0=m_(10)**9 if k else m_(0); p=acc(x0,u[k]+m_(du),v[k]+m_(dv),c[k]+m_(dc)); q=acc(x0,u[k],v[k],c[k]); d=[float((p[i]-q[i])/m_(1e-20)) for i in (0,1)]; col=3*k+j
            for i in (0,1):
                if k<N: add(2*k+i,col,-d[i]/2-(1/hh if i==j else 0))
                if k>0: add(2*(k-1)+i,col,-d[i]/2+(1/hh if i==j else 0))
            if j==1: add(2*N,col,hh/1000)
    return sp.csr_matrix((W,(R,Cc)),shape=(2*N+1,3*M))
for it in range(8):
    x,y,r=res(); e=max(abs(t) for t in r); print('it',it,'res',mp.nstr(e,3)); 
    if e<1e-25: break
    J=jac().toarray(); d=np.linalg.lstsq(J,-np.array([float(t/e) for t in r]),rcond=None)[0]
    for k in range(M): u[k]+=m_(d[3*k])*e; v[k]+=m_(d[3*k+1])*e; c[k]=min(m_('1.4'),max(m_(0),c[k]+m_(d[3*k+2])*e))
full=[0.]*P.n
for nm,a in (('x',x),('vx',u),('vy',v),('cl',c),('y',y)):
    for k in range(M): full[I[nm]+k]=float(a[k])
full[I['h']]=float(h); print('min x,y,vx',float(min(x)),float(min(y)),float(min(u)))
if full[I['y']+1]<0: full[I['y']+1]=0.
# defined variables: rows with one linear unit entry, solved by fixed-point passes in extended precision (first occurrence order in the .nl)
import math
vq=[(x[k]/100-m_('2.5'))**2 for k in range(M)]; vw=[(m_('2.5')*(1-q)*mp.exp(-q)) for q in vq]; w=[v[k]-vw[k] for k in range(M)]; s_=[mp.sqrt(u[k]**2+w[k]**2) for k in range(M)]; D=[(m_('.26894')+m_('.55102642')*c[k]**2)*s_[k]**2 for k in range(M)]; L=[m_('7.91')*s_[k]**2*c[k] for k in range(M)]; A=[acc(x[k],u[k],v[k],c[k]) for k in range(M)]
o4=4*M; fr={'q':o4,'w':5*M,'s':6*M,'D':7*M,'L':8*M,'ax':9*M,'ay':10*M}
for nm,a in (('q',vq),('w',w),('s',s_),('D',D),('L',L),('ax',[t[0] for t in A]),('ay',[t[1] for t in A])):
    for k in range(M): full[fr[nm]+k]=float(a[k])
full[I['h']+1]=float(h*N)
for k in range(M): full[I['h']+2+M+k]=float(vw[k])
exact=violation(P,full)
for k in range(M):
    xk=full[k]; full[fr['q']+k]=(-2.5+1e-2*xk)**2; q=full[fr['q']+k]; full[I['h']+2+M+k]=math.exp(-q)*(2.5+(-2.5*q)) if q<700 else 0.
for k in range(N): pass
print('before double evaluation of the helpers',exact)
o,vi=objective(P,full),violation(P,full); print('glider%d'%N,'objective %.9f violation %.3e'%(o,vi)); open('work/sol/glider%d.sol'%N,'w').write('objvar %.17g\n'%o+''.join('%s %.17g\n'%(P.vn[j],full[j]) for j in range(P.n)))
