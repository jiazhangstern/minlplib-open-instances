"""ghg_3veh: lower bound over all cuts 0<=a<=b<=200. cells A=[a0,a1], B=[b0,b1]: total >= F(0,a0)+W(A)+F(a1,b0)+W(B)+F(b1,200);
F(s,t)=least cost of one design on [s,t]; W(cell)>=mass * min over designs of (fuel per mile at the cell's left end + battery per mile at its right end) (fuel/x increases, battery/x decreases in x)"""
from ghg import *; import time,sys; t0=time.time(); UB=7.75400605005658; GAP=float(sys.argv[1]); TL=float(sys.argv[2]); NT=int(sys.argv[3]); target=UB*(1-GAP); TOL=float(sys.argv[4]) if len(sys.argv)>4 else 1e-5
R={}; Mx=lambda s,t:float(M(t)-M(s))
def need(qs):
    qs=[q for q in dict.fromkeys(qs) if q not in R]
    for i in range(0,len(qs),400):
        ch=qs[i:i+400]; r=query([(q[1:] if q[0]=='F' else (q[1]-.01,q[1],q[2],q[2]+.01)) if q[0]!='F' else (q[1],q[2],q[1],q[2]) for q in ch],nt=NT,tol=TOL,mx=3000000,tmo=900)
        assert len(r)==len(ch)
        for q,l in zip(ch,r[:,0]): R[q]=min(l,.2473608574597)
def F(s,t): return 0. if t<=s else R['F',s,t]*Mx(s,t)
def W(s,t): return (0.212 if s==0 else R['W',s,t])*Mx(s,t)
inv=lambda m:(lambda lo,hi:[(lo:=(lo+hi)/2) if M((lo+hi)/2)<m else (hi:=(lo+hi)/2) for _ in range(60)][-1])(0.,200.)
g=[0.]+[round(float(inv(M(200)*k/24)),6) for k in range(1,24)]+[200.]; cells=list(zip(g[:-1],g[1:])); pairs=[(A,B) for i,A in enumerate(cells) for B in cells[i:]]; rnd=0
while pairs:
    rnd+=1; q=[]
    for A,B in pairs:
        q+=[('F',0.,A[0])]*(A[0]>0)+[('F',B[1],200.)]*(B[1]<200)+[('W',)+A]*(A[0]>0)+[('W',)+B]*(B[0]>0)
    need(q); base=[]
    for A,B in pairs: base.append((F(0.,A[0]) if A[0]>0 else 0.)+W(*A)+(W(*B) if B!=A else 0.)+(F(B[1],200.) if B[1]<200 else 0.))
    # cheap bound for the middle: least rate found on any W cell contained is not used; compute F only when base+0.215*mass<target
    mid=[(A[1],B[0]) for (A,B) in pairs]; q=[('F',)+m for m,b in zip(mid,base) if m[1]>m[0] and b+.212*Mx(*m)<target]; need(q)
    new=[]; worst=1e9; done=0
    for (A,B),b,m in zip(pairs,base,mid):
        v=b+((F(*m) if ('F',)+m in R else .212*Mx(*m)) if m[1]>m[0] else 0.); 
        if ('F',)+m not in R and m[1]>m[0]:  # crude bound not enough -> compute
            pass
        if v>=target: done+=1; continue
        worst=min(worst,v); new.append((A,B,v))
    nx=[]
    for A,B,v in new:
        h=lambda c:round(float(inv((M(c[0])+M(c[1]))/2)),9); 
        if A==B: m=h(A); nx+=[((A[0],m),(A[0],m)),((A[0],m),(m,A[1])),((m,A[1]),(m,A[1]))]
        else:
            la,lb=Mx(*A),Mx(*B)
            if la>=lb: m=h(A); nx+=[((A[0],m),B),((m,A[1]),B)]
            else: m=h(B); nx+=[(A,(B[0],m)),(A,(m,B[1]))]
    print('round',rnd,'pairs',len(pairs),'closed',done,'open',len(new),'worst bound %.6f target %.6f'%(worst,target),'problems solved',len(R),'%.0fs'%(time.time()-t0),flush=True); pairs=nx
    if time.time()-t0>TL: print('time limit, open',len(pairs)); break
if not pairs: print('PROVED: ghg_3veh >= %.9f (listed %.9f)'%(target,UB))
