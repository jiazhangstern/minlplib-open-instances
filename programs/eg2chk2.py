import subprocess,sys; from eg_bb import *
nm=sys.argv[1]; ub=float(sys.argv[2]); s=np.linspace(-8,8,2000001); print('max |H3| e^-s2 = %.6f (used 3.905)'%np.max(abs(8*s**3-12*s)*np.exp(-s*s)))
S=setup(nm); P,X,t,I,B,c0,C,A,Q,L,U,lin=S; print('largest coefficient',max(abs(c).max() for c in C),'min A',min(a.min() for a in A)); lo=np.array([P.lb[j] for j in X],float); hi=np.array([P.ub[j] for j in X],float); rng=np.random.default_rng(5); xb=np.load('runs/%s_x.npy'%nm); BX=[]
for i in range(3000):
    w=(hi-lo)*10**rng.uniform(-2.5,-.3); c=np.clip(xb+rng.normal(size=7)*w*2,lo,hi) if i%2 else rng.uniform(lo,hi); l=np.maximum(lo,c-w/2);h=np.minimum(hi,c+w/2); l[I]=np.floor(l[I]);h[I]=np.ceil(h[I]); BX.append((l,h))
r=subprocess.run(['./eg2','runs/%s.bin'%nm,repr(ub),'1','1','t'],input='\n'.join(' '.join(map(repr,map(float,[*l,*h]))) for l,h in BX),capture_output=True,text=True).stdout.strip().split('\n'); wrong=nd=0; worst=-9e9
rows=[(k,1.) for k in range(len(B))]
for (l,h),q in zip(BX,r):
    q=q.split(); act=set(map(int,q[2:])); 
    if float(q[0])>=ub: continue
    Z=np.vstack([rng.uniform(l,h,(150,7)),np.where(rng.random((40,7))<.5,l,h)])
    for k in range(len(B)):
        if k in act or B[k]!=1: continue
        nd+=1; v=(L[k]-c0[k]-Z@lin[k]-np.exp(-(A[k][None]*(Z[:,None,:]-Q[k][None])**2).sum(2))@C[k]).max(); worst=max(worst,v-ub); wrong+=v>ub
print('dropped rows checked',nd,'above target',wrong,'closest approach',worst)
