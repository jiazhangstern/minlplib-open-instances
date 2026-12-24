from kan import *
sl=lambda z:z/(1+np.exp(-z))
def fun(M,p):
    T,nK,A,wA,b,B,wB,c=M
    def ph(i,C,w,z): k=min(max(np.searchsorted(T[i],z,side='right')-1,0),nK[i]-1); d=z-(T[i,k]+T[i,k+1])/2; return C[k,0]+d*(C[k,1]+d*(C[k,2]+d*C[k,3]))+w*sl(z)
    h=lambda v:[b[j]+sum(ph(i,A[i,j],wA[i,j],v[i]) for i in range(p)) for j in range(len(b))]; return h,lambda v:c+sum(ph(p+j,B[j],wB[j],z) for j,z in enumerate(h(v)))
if __name__=='__main__':
    for nm in sys.argv[1:]:
        t=time.time(); P,inp,hid,rep,M,lo,hi,o=build(nm); T,nK=M[0],M[1]; p=len(inp); h,f=fun(M,p); print(nm,'inputs',inp,'hidden',len(hid),'pieces',nK,'box',lo.round(3),hi.round(3),'%.1fs'%(time.time()-t))
        for q in readsol(nm).values():
            x=solx(P,q); v=[x[z] for z in inp]; print('  listed',objective(P,x),'viol %.1e'%violation(P,x),'extracted f',f(v),'hidden diff %.1e'%max(abs(x[z]-a) for z,a in zip(hid,h(v))),'hidden',np.round(h(v),3),'grids',[(round(T[p+j,0],3),round(T[p+j,nK[p+j]],3)) for j in range(len(hid))])
        # jumps at interior knots: value, slope, curvature continuity of every spline
        T,nK,A,wA,b,B,wB,c=M; jm=np.zeros(3)
        for i in range(p+len(hid)):
            for C in ([A[i,j] for j in range(len(hid))] if i<p else [B[i-p]]):
                for k in range(nK[i]-1):
                    r=(T[i,k+1]-T[i,k])/2; l=-(T[i,k+2]-T[i,k+1])/2; u,w=C[k],C[k+1]; g=lambda u,d:np.array([u[0]+d*(u[1]+d*(u[2]+d*u[3])),u[1]+d*(2*u[2]+3*d*u[3]),2*u[2]+6*d*u[3]]); jm=np.maximum(jm,abs(g(u,r)-g(w,l)))
        print('  max jumps value/slope/curvature at knots',jm)
