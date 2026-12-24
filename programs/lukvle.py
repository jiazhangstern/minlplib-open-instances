"""lukvle10: chain z0..z999 with 2 z_{k+1} = (3-2z_k) z_k + 1 - z_{k-1}; objective sum over pairs (a,b)=(z_2i,z_2i+1) of (a^2)^(b^2+1)+(b^2)^(a^2+1).
State = pair; map T2 = two recursion steps.  Partition the state square into boxes (adaptive quadtree), box graph = outward-rounded image intersects; lower bound = cheapest 500-node path.
Boxes on paths cheaper than the target are split until none is left."""
import numpy as np, numba as nb, sys, time; from nl import *; from ledger import rec
P=read('lukvle10'); X=[solx(P,d) for d in readsol('lukvle10').values()]; x=min(X,key=lambda x:objective(P,x)); 
suc={}                                       # chain order from the constraints: coefficient -1 -> predecessor, -2 -> successor, nonlinear -> centre
for k in range(P.m):
    t=set(); 
    def vs(e): [vs(b) for b in e[1:]] if e[0] not in 'nv' else (t.add(e[1]) if e[0]=='v' else 0)
    vs(P.con[k]); assert len(t)==1; c=t.pop(); J={j:v for j,v in P.J[k].items() if v}; p=[j for j,v in J.items() if v==-1][0]; q=[j for j,v in J.items() if v==-2][0]; assert len(J)==2 and P.cl[k]==P.cu[k]==-1; assert suc.setdefault(p,c)==c and suc.setdefault(c,q)==q
st=(set(suc)-set(suc.values())).pop(); O=[st]
while O[-1] in suc: O.append(suc[O[-1]])
assert len(O)==1000; z=np.array([x[j] for j in O]); cost=lambda a,b:(a*a)**(b*b+1)+(b*b)**(a*a+1); pairs=sum(cost(z[2*i],z[2*i+1]) for i in range(500)); print('listed',objective(P,x),'viol %.1e'%violation(P,x),'pair sum',pairs)
rng=np.random.default_rng(0); y=rng.random(1000); v=np.zeros(1000); v[O]=y; assert abs(objective(P,v)-sum(cost(y[2*i],y[2*i+1]) for i in range(500)))<1e-9; UB=objective(P,x)
E=4e-15
@nb.njit(cache=True)
def dnn(v,k=4): return v-abs(v)*k*2.3e-16-1e-300
@nb.njit(cache=True)
def upp(v,k=4): return v+abs(v)*k*2.3e-16+1e-300
@nb.njit(cache=True)
def sq(l,h):
    a=l*l;b=h*h; return (0. if l<=0<=h else dnn(min(a,b))),upp(max(a,b))
@nb.njit(cache=True)
def g(l,h):                                  # range of (3-2b)b = 9/8-2(b-3/4)^2
    a,b=sq(dnn(l-.75),upp(h-.75)); return dnn(1.125-2*b),upp(1.125-2*a)
@nb.njit(cache=True)
def powlow(al,bl):                           # lower bound of (a2)^(b2+1), a2>=al,b2 in [bl,bh] handled by caller
    return 0. if al<=0 else np.exp(dnn(bl*np.log(al),8))*(1-1e-14)
@nb.njit(cache=True)
def clow(a0,a1,b0,b1):
    A0,A1=sq(a0,a1);B0,B1=sq(b0,b1); f=lambda s0,t0,t1:powlow(s0,(t0 if s0>=1 else t1)+1); return dnn(powlow(A0,(B0 if A0>=1 else B1)+1)+powlow(B0,(A0 if B0>=1 else A1)+1))
@nb.njit(cache=True)
def image(a0,a1,b0,b1):
    # c=(g(b)+1-a)/2 ; d=(g(c)+1-b)/2.  natural + mean value (centered) forms
    g0,g1=g(b0,b1); c0,c1=dnn((g0+1-a1)/2),upp((g1+1-a0)/2); am,bm=(a0+a1)/2,(b0+b1)/2; ra,rb=upp((a1-a0)/2),upp((b1-b0)/2); cm=((3-2*bm)*bm+1-am)/2; er=1e-14*(1+abs(am)+bm*bm+cm*cm)
    s=max(abs(3-4*b0),abs(3-4*b1))/2; w=upp(ra/2+s*rb)+er; c0,c1=max(c0,cm-w),min(c1,cm+w)
    h0,h1=g(c0,c1); d0,d1=dnn((h0+1-b1)/2),upp((h1+1-b0)/2); dm=((3-2*cm)*cm+1-bm)/2
    p0,p1=(3-4*c1)/2,(3-4*c0)/2; q0,q1=(3-4*b1)/2,(3-4*b0)/2; pq=(p0*q0,p0*q1,p1*q0,p1*q1); m=max(abs(min(pq)-.5),abs(max(pq)-.5)); w2=upp(max(abs(p0),abs(p1))/2*ra+m*rb)*(1+1e-14)+er*(1+4*max(abs(p0),abs(p1))); return c0,c1,max(d0,dm-w2),min(d1,dm+w2)
@nb.njit(cache=True)
def graph(B,ch,leaf,root,cap):               # CSR of leaf->leaf edges via quadtree descent; ch[node]=first child or -1; B node boxes; leaf[node]=leaf index
    n=0
    for i in range(len(ch)):
        if leaf[i]>=0: n+=1
    ptr=np.zeros(n+1,np.int64); idx=np.empty(cap,np.int32); c=np.empty(n); ids=np.empty(n,np.int64)
    for i in range(len(ch)):
        if leaf[i]>=0: ids[leaf[i]]=i
    st=np.empty(4096,np.int64); k=0; img=np.empty((n,4))
    for l in range(n):
        b=B[ids[l]]; c[l]=clow(b[0],b[1],b[2],b[3]); im=image(b[0],b[1],b[2],b[3]); img[l,0]=im[0];img[l,1]=im[1];img[l,2]=im[2];img[l,3]=im[3]; sp=1; st[0]=root
        while sp:
            sp-=1; u=st[sp]; q=B[u]
            if q[0]>im[1] or q[1]<im[0] or q[2]>im[3] or q[3]<im[2]: continue
            if leaf[u]>=0:
                if k>=cap: return ptr,idx,c,ids,-1
                idx[k]=leaf[u]; k+=1
            elif ch[u]>=0:
                for t in range(4): st[sp]=ch[u]+t; sp+=1
        ptr[l+1]=k
    return ptr,idx,c,ids,k
@nb.njit(cache=True,parallel=True)
def sweep(ptr,idx,c,N,thr):
    n=len(c); V=np.full((N,n),1e30); V[0]=c      # V[m]: cheapest cost of m+1 pairs starting in the box
    for m in range(1,N):
        for i in nb.prange(n):
            b=1e30
            for e in range(ptr[i],ptr[i+1]): b=min(b,V[m-1,idx[e]])
            V[m,i]=dnn(c[i]+b,2)
    F=np.zeros(n); lb=V[N-1].min(); best=np.full(n,1e30)
    F[:]=0
    for m in range(N):                           # F: cheapest cost of the m pairs before this box
        for i in nb.prange(n): best[i]=min(best[i],F[i]+V[N-1-m,i])
        if m<N-1:
            G=np.full(n,1e30)
            for i in range(n):
                f=F[i]+c[i]
                if F[i]+V[N-1-m,i]<thr:
                    for e in range(ptr[i],ptr[i+1]):
                        if f<G[idx[e]]: G[idx[e]]=f
            F=G
    return lb,best
if __name__=='__main__':
    nb.set_num_threads(3)
    # soundness of the box image and cost on random boxes
    bad=0
    for w in (3,.3,1e-2,1e-5):
        for _ in range(4000):
            a,b=rng.uniform(-3,3,2); l=np.array([a-w*rng.random(),b-w*rng.random()]);h=np.array([a+w*rng.random(),b+w*rng.random()]); p=l+(h-l)*rng.random(2); im=image(l[0],h[0],l[1],h[1]); cc=((3-2*p[1])*p[1]+1-p[0])/2; dd=((3-2*cc)*cc+1-p[1])/2; bad+=not(im[0]-1e-14<=cc<=im[1]+1e-14 and im[2]-1e-13<=dd<=im[3]+1e-13 and clow(l[0],h[0],l[1],h[1])<=cost(p[0],p[1])*(1+1e-13))
    print('soundness violations',bad); thr=UB*(1-float(sys.argv[1])); R=20.; B=[(-R,R,-R,R)]; ch=[-1]; alive=[True]; t0=time.time()
    def split(u): ch[u]=len(B); a0,a1,b0,b1=B[u]; am,bm=(a0+a1)/2,(b0+b1)/2; B.extend([(a0,am,b0,bm),(am,a1,b0,bm),(a0,am,bm,b1),(am,a1,bm,b1)]); ch.extend([-1]*4); alive.extend([True]*4)
    lev=[0]
    for _ in range(5): [split(u) for u in range(len(B)) if ch[u]<0]
    # |a|>20 or |b|>20: that pair alone costs at least min((400)^1) > UB
    for it in range(4000):
        leaf=np.full(len(B),-1,np.int64); L=[u for u in range(len(B)) if ch[u]<0 and alive[u]]; leaf[L]=np.arange(len(L)); ptr,idx,c,ids,k=graph(np.array(B),np.array(ch),leaf,0,60_000_000)
        if k<0: print('too many edges'); break
        lb,best=sweep(ptr,idx,c,500,thr); crit=np.where(best<thr)[0]; 
        for i in np.where(best>=thr)[0]: alive[ids[i]]=False        # no complete path below the target goes through this box
        if it%int(sys.argv[4])==0 or not len(crit): print('it',it,'boxes',len(L),'edges',k,'bound %.6f'%min(lb,1e9),'critical',len(crit),'%.0fs'%(time.time()-t0),flush=True)
        if not len(crit): r=rec('lukvle10',thr,'rigorous','1000-variable recursion = orbit of a planar map; cheapest path in an adaptively refined outward-rounded box graph',x=list(x)); print({k_:r[k_] for k_ in ('listed_dual','new_dual','listed_primal','relgap','closed')}); break
        if len(crit)>1_500_000 or time.time()-t0>float(sys.argv[2]): print('stop'); break
        lv=lb+float(sys.argv[3])*(thr-lb); [split(ids[i]) for i in crit if best[i]<=lv]
