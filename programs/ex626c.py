"""ex6_2_6 on the simplex x2=1-x0-x1: f = lin.x + sum_i k_i x_i ln x_i + sum_t w_t (p_t.x) ln(q_t.x).  Second-order B&B in 2 variables; 1/x_i curvature kept as a positive term; monotonicity test with one-sided faces."""
from nl import *; from ledger import rec; import numpy as np, numba as nb
P=read('ex6_2_6'); a=np.array([3.9235,6.0909,.92]);b_=np.array([3.664,5.168,1.4]);c=np.array([4.0643,5.7409,1.6741]); lin=np.array([.668686155614739,-1.14374230885457,2.8906196099828]); e=np.eye(3)
k=np.array([9.58716676053442+18.32+4.0643-30.9714667605344,16.9310875549227+25.84+5.7409-47.5119875549227,.309313984883821+7+1.6741-7.98341398488382]); S=np.array([26.9071667605344-9.58716676053442,41.7710875549227-16.9310875549227,6.30931398488382-.309313984883821])
PQ=[(S,a),(-np.array([18.32,25.84,7.]),b_),(c,c),(-4.0643*e[0],np.array([4.0643,3.22644664511275,1.44980651607875])),(-5.7409*e[1],np.array([5.31147575751424,5.7409,7.29924451284409e-3])),(-1.6741*e[2],np.array([2.25846661774355,3.70876916588753,1.6741]))]; pp=np.array([p for p,_ in PQ]);qq=np.array([q for _,q in PQ]); print('k',k)
@nb.njit
def val(x,lin,k,pp,qq):
    v=0.
    for i in range(3): v+=lin[i]*x[i]+k[i]*x[i]*np.log(x[i])
    for t in range(len(pp)): v+=(pp[t]@x)*np.log(qq[t]@x)
    return v
@nb.njit
def dots(p,l,h):
    a=0.;b=0.
    for i in range(3): 
        if p[i]>=0: a+=p[i]*l[i];b+=p[i]*h[i]
        else: a+=p[i]*h[i];b+=p[i]*l[i]
    return a-1e-14*(abs(a)+1),b+1e-14*(abs(b)+1)
@nb.njit
def solve(B0,L0,thr,lin,k,pp,qq,cap,red):
    Z=np.array([[1.,0.],[0.,1.],[-1.,-1.]]); st=np.empty((cap,4)); st[0]=B0; sp=1; n=0; worst=1e9
    while sp:
        sp-=1; B=st[sp].copy(); n+=1
        for rp in range(3):
            l=np.array([B[0],B[2],max(1e-6,1-B[1]-B[3])]);h=np.array([B[1],B[3],min(1.,1-B[0]-B[2])])
            if h[2]<1e-6-1e-15: break
            G0=np.zeros(3);G1=np.zeros(3)
            for i in range(3): G0[i]=lin[i]+k[i]*(np.log(l[i])+1);G1[i]=lin[i]+k[i]*(np.log(h[i])+1)
            for t in range(len(pp)):
                p0,p1=dots(pp[t],l,h);q0,q1=dots(qq[t],l,h); r=(p0/q0,p0/q1,p1/q0,p1/q1);r0,r1=min(r),max(r); l0,l1=np.log(q0),np.log(q1)
                for i in range(3): u=pp[t,i]; G0[i]+=min(u*l0,u*l1)+qq[t,i]*r0;G1[i]+=max(u*l0,u*l1)+qq[t,i]*r1
            g0=(G0[0]-G1[2]-1e-11,G0[1]-G1[2]-1e-11);g1=(G1[0]-G0[2]+1e-11,G1[1]-G0[2]+1e-11); ch=False; dead=False; ins=l[2]>1e-6    # x2 bound not active anywhere in the box
            if red and ins:
                for d in range(2):
                    w=B[2*d+1]-B[2*d]
                    if w==0: continue
                    if g0[d]>0:
                        if B[2*d]>L0: dead=True
                        else: B[2*d+1]=B[2*d]; ch=True
                    elif g1[d]<0:
                        dead=True      # decreasing in x_d and x2 stays >1e-6: moving up is feasible
            if dead or not ch: break
        if h[2]<1e-6-1e-15 or dead: continue
        m=np.array([(B[0]+B[1])/2,(B[2]+B[3])/2]); r=np.array([(B[1]-B[0])/2,(B[3]-B[2])/2]); x2=1-m[0]-m[1]; best=-1e9
        if x2>=1e-7:
            # Taylor at m along segments inside the box (x2 may leave [1e-6,..] only when the box is cut by the simplex face; l2 then uses the true box range)
            lt=l.copy(); ht=h.copy(); x=np.array([m[0],m[1],x2]); lt[2]=min(lt[2],x2); f=val(x,lin,k,pp,qq)-1e-13; g3=np.zeros(3); H0=np.zeros((3,3));H1=np.zeros((3,3))
            for i in range(3): g3[i]=lin[i]+k[i]*(np.log(x[i])+1); H0[i,i]+=k[i]/ht[i]*(1-1e-14);H1[i,i]+=k[i]/ht[i]*(1-1e-14)
            for t in range(len(pp)):
                P_=pp[t]@x;Q=qq[t]@x
                for i in range(3): g3[i]+=pp[t,i]*np.log(Q)+qq[t,i]*P_/Q
                p0,p1=dots(pp[t],lt,ht);q0,q1=dots(qq[t],lt,ht); r_=(p0/q0/q0,p0/q1/q1,p1/q0/q0,p1/q1/q1);s0,s1=min(r_),max(r_)
                for i in range(3):
                    for j in range(3):
                        u=pp[t,i]*qq[t,j]+pp[t,j]*qq[t,i]; v=-qq[t,i]*qq[t,j]; H0[i,j]+=min(u/q0,u/q1)+min(v*s0,v*s1);H1[i,j]+=max(u/q0,u/q1)+max(v*s0,v*s1)
            Hc=Z.T@((H0+H1)/2)@Z; Hr=np.abs(Z.T)@((H1-H0)/2)@np.abs(Z)+1e-11*np.abs(Hc); g=Z.T@g3
            # scaled quadratic lower bound on the box: exact minimum of a 2-d quadratic with matrix W=Hc-diag(row sums) over the box
            W=np.empty((2,2)); 
            for i in range(2):
                for j in range(2): W[i,j]=Hc[i,j]*r[i]*r[j]
            for i in range(2): W[i,i]-=Hr[i,0]*r[i]*r[0]+Hr[i,1]*r[i]*r[1]
            gs=np.array([g[0]*r[0],g[1]*r[1]]); q=lambda s,t:gs[0]*s+gs[1]*t+.5*(W[0,0]*s*s+2*W[0,1]*s*t+W[1,1]*t*t); mn=min(q(-1.,-1.),q(-1.,1.),q(1.,-1.),q(1.,1.))
            for s in (-1.,1.):
                if W[1,1]>0: t=-(gs[1]+W[0,1]*s)/W[1,1]; mn=min(mn,q(s,t)) if abs(t)<1 else mn
                if W[0,0]>0: t=-(gs[0]+W[0,1]*s)/W[0,0]; mn=min(mn,q(t,s)) if abs(t)<1 else mn
            D=W[0,0]*W[1,1]-W[0,1]**2
            if D>0 and W[0,0]>0: s=(-gs[0]*W[1,1]+gs[1]*W[0,1])/D;t=(-gs[1]*W[0,0]+gs[0]*W[0,1])/D; mn=min(mn,q(s,t)) if abs(s)<=1 and abs(t)<=1 else mn
            best=f+mn-1e-13*(1+abs(gs[0])+abs(gs[1])+abs(W[0,0])+abs(W[1,1]))
        if not red: return n,best
        if best>=thr: worst=min(worst,best); continue
        if max(r[0]/B[1],r[1]/B[3])<1e-9: return -n,best
        d=0 if r[0]*(1+0)>r[1] else 1
        if B[2*d]==1e-6 and B[2*d+1]>1e-4: cut=np.sqrt(B[2*d]*B[2*d+1])
        else: cut=(B[2*d]+B[2*d+1])/2
        a=B.copy();a[2*d+1]=cut; B[2*d]=cut; st[sp]=a;st[sp+1]=B; sp+=2
        if sp>cap-3: return -n,best
    return n,worst
arg=(lin,k,pp,qq); rng=np.random.default_rng(0); d=0; bad=0
for _ in range(3000):
    x=rng.dirichlet(np.ones(3)*.5); x=np.maximum(x,1e-6);x[2]=1-x[0]-x[1]; d=max(d,abs(val(x,*arg)-objective(P,list(x)))) if x[2]>1e-6 else d
print('formula vs model, max diff',d)
cnt=0
for _ in range(60000):                        # soundness of the Taylor bound: random boxes, random points and corners inside the simplex
    x=rng.dirichlet(np.ones(3)*.6); x=np.maximum(x,1e-6); w=10.**rng.uniform(-5,-.3)*x[:2]; l=np.maximum(1e-6,x[:2]-w*rng.random(2));h=np.minimum(1.,x[:2]+w*rng.random(2)); lb=solve(np.array([l[0],h[0],l[1],h[1]]),1e-6,1e9,*arg,10,False)[1]
    if lb<=-1e8: continue
    for y in (l+(h-l)*rng.random(2),np.where(rng.random(2)<.5,l,h),x[:2]):
        z=np.array([y[0],y[1],1-y[0]-y[1]])
        if z[2]>=1e-6 and (y>=l).all() and (y<=h).all(): cnt+=1; bad+=lb>val(z,*arg)+1e-12
print('Taylor bound soundness violations',bad,'of',cnt); assert bad==0
X=[solx(P,q) for q in readsol('ex6_2_6').values()]; xb=min((x for x in X if violation(P,x)<1e-12),key=lambda x:objective(P,x)); ub=objective(P,xb); xf=[xb[0],1e-6,1-1e-6-xb[0]]; print('listed',ub,'pure face point',objective(P,xf),violation(P,xf)); eps=2.4e-10
if __name__=='__main__':
    n,w=solve(np.array([1e-6,1.,1e-6,1.]),1e-6,ub-eps,*arg,2000000,True); print('boxes',n,'worst leaf bound',w)
    if n>0: r=rec('ex6_2_6',ub-eps,'numeric-cert','second-order branch and bound in 2 variables with 1/x curvature kept, %d boxes, double precision with margins'%n); print({q:r[q] for q in ('listed_dual','new_dual','listed_primal','relgap','closed')})
