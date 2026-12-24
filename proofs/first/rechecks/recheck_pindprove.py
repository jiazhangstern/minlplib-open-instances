"""pindyck proof.  Let p be any feasible price path with profit >= listed; its prices and states lie in the proven ranges (pindob.py).  On the segment from the listed path to p the prices stay in the (convex) price box; td is linear;
s, cs may leave their ranges only by delta = 1/8 max|z'Hz| (curvature along the segment), and r = const - sum(td) + cs, d = td - s move by the same deltas.  If the profit Hessian is negative definite at every point with states in the inflated ranges, profit is concave along the segment, so p cannot beat the listed stationary point.
The price box is split recursively until each piece has a certified negative definite Hessian or no point with states in the inflated ranges."""
import pickle; from pind import *; import pindfin; from cvxopt import matrix,solvers; solvers.options['show_progress']=False
bd=pickle.load(open('runs/recheck_pind_bd.pkl','rb')); lo,hi=bd['p']; assert ((p0>lo)&(p0<hi)).all()
def states(lo,hi):
    """unclipped s_t, cs_t intervals with Hessians over the price box (cs also capped by nothing)"""
    s=IV(S0,S0); cs=IV(CS0,CS0); out_=[]
    for t in range(T):
        e=np.eye(T)[t]; p=IV(lo[t],hi[t],e,e.copy()); A=add((1.,cs),(.75,s)); B=add((.1,p),1.1)
        def fx(a,b):
            y=a+b
            for _ in range(60): y=y-(y-a-b*np.exp(-LN*y))/(1+b*LN*np.exp(-LN*y))
            return y
        c0,c1=fx(A.l,B.l),fx(A.h,B.h); ph=(np.exp(-LN*c1),np.exp(-LN*c0)); il,ih=1/(1+B.h*LN*ph[1]),1/(1+B.l*LN*ph[0]); a,b=im(B.gl,B.gh,*ph); gl,gh=im(A.gl+a,A.gh+b,il,ih); u,v=out(B.gl,B.gh,gl,gh); u,v=im(u,v,-LN*ph[1],-LN*ph[0]); w,z=out(gl,gh,gl,gh); np.fill_diagonal(w,np.where((gl<=0)&(gh>=0),0,np.minimum(gl**2,gh**2))); w,z=im(w,z,B.l*LN*LN*ph[0],B.h*LN*LN*ph[1]); Hl,Hh=im(A.Hl+u+u.T+w,A.Hh+v+v.T+z,il,ih)
        cs=IV(c0,c1,gl,gh,Hl,Hh); phi=comp(cs,ph[0],ph[1],-LN*ph[1],-LN*ph[0],LN*LN*ph[0],LN*LN*ph[1]); s=add((.75,s),(1.,mul(B,phi))); out_.append((s,cs))
    return out_
z=np.maximum(p0-lo,hi-p0); D=[]
for s_,c_ in states(lo,hi): D.append([z@np.maximum(abs(q.Hl),abs(q.Hh))@z/8 for q in (s_,c_)])
D=np.array(D)*1.0001; print('inflation of s',np.round(D[:,0],2),'\n of cs',np.round(D[:,1],2))
B2={k:[a.copy(),b.copy()] for k,(a,b) in bd.items()}
for k,c in (('s',0),('d',0),('cs',1),('r',1)): B2[k][0]-=D[:,c]; B2[k][1]+=D[:,c]
B2['d'][0]=np.maximum(B2['d'][0],-5); print('r range end',B2['r'][0][-1],B2['r'][1][-1]); 
def dbound(M,Rd):
    G1=np.zeros((T*T,T+1)); G2=np.zeros((T*T,T+1))
    for i in range(T): G1[i*T+i,i]=-1; G2[i*T+i,i]=1; G2[i*T+i,T]=-1
    so=solvers.sdp(matrix([0.]*T+[1.]),Gs=[matrix(G1),matrix(G2)],hs=[matrix(-Rd),matrix(-M)]); d=np.array(so['x']).ravel()[:T]; d+=max(0,-np.linalg.eigvalsh(np.diag(d)-Rd)[0])+1e-9; return d,np.linalg.eigvalsh(M+np.diag(d))[-1]
st=[(lo,hi)]; n=0; done=0; emp=0; import time; t0=time.time(); worst=-9
while st and time.time()-t0<float(sys.argv[1]):
    a,b=st.pop(); n+=1; q={k:v for k,v in B2.items()}; q['p']=[a,b]
    try: J=pindfin.model2(q)
    except AssertionError: emp+=1; continue
    M=.5*(J.Hl+J.Hh); M=.5*(M+M.T); Rd=.5*(J.Hh-J.Hl); Rd=.5*(Rd+Rd.T); d,e=dbound(M,Rd)
    if n in (1,2,4,8,16,32,64) or n%200==0: print(' piece',n,'eig %.5f'%e,'open',len(st),flush=True)
    if e<-1e-6: done+=1; worst=max(worst,e); continue
    i=int(np.argmax(d*(b-a)**0.5)); m=.5*(a[i]+b[i]); b1=b.copy(); b1[i]=m; a1=a.copy(); a1[i]=m; st+=[(a,b1),(a1,b)]
J0,_=model(p0,p0); g=.5*(J0.gl+J0.gh); print('PROVED' if not st else 'UNFINISHED','pieces',n,'negative definite',done,'empty',emp,'weakest eigenvalue %.2e'%worst,'gradient at listed %.1e'%np.linalg.norm(g),'largest possible gain %.2e'%(np.abs(g)@z),'%.0fs'%(time.time()-t0))
