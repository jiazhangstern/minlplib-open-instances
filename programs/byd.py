"""bayes2 branch and bound on byc.Box2 (no share products); node = boxes of x, v, g. python byd.py name rel seconds workers : prove that nothing is below best*(1-rel)"""
from byc import *
class Box3(Box2):
    def __init__(s,nm,rel): super().__init__(nm,False); s.best=s.f(s.x0); s.fm=s.best*(1-rel)
    def root(s):
        l=np.zeros(10); u=np.full(10,1e4); vl=np.zeros(s.m)
        # needs fm<o_i/10 (else no bound on v_i). sum_k P_ik=o_i, so one share is at least o_i/10; p_k>=-fm gives t_k x_k>=o_i/10-fm for that k, hence E_i>=a_ik x_k
        vu=np.array([s.o[i]/(min(s.A[i,k]/s.t[k] for k in range(10) if s.A[i,k]>0)*(s.o[i]/10-s.fm))*(1+1e-9) if s.fm<s.o[i]/20 else 1e12 for i in s.I]); return [l,u,vl,vu,np.full(10,-1e9),np.full(10,1e9)]
    def tight3(s,nd,it=5):
        l,u,vl,vu,gl,gu=nd; fm=s.fm
        for _ in range(it):
            if not s.fbbt(l,u,vl,vu,1): return False
            a,b=s.grange(vl,vu); np.maximum(gl,a,out=gl); np.minimum(gu,b,out=gu)
            for k in range(10):
                if l[k]>0: e=fm/l[k]*(1+1e-9); gl[k]=max(gl[k],-e); gu[k]=min(gu[k],e)
                if gl[k]>gu[k]: return False
                if gl[k]>1e-9: u[k]=min(u[k],fm/gl[k]*(1+1e-9))
                if gu[k]<-1e-9: u[k]=min(u[k],fm/-gu[k]*(1+1e-9))
                if l[k]>u[k]: return False
                c=s.AI[:,k]; T=s.t[k]; lo,hi=T-gu[k]-2e-15,T-gl[k]+2e-15; mn,mx=(c*vl).sum(),(c*vu).sum(); pad=1e-13*(1+mx+abs(lo)+abs(hi))
                J=np.nonzero(c)[0]; nu=(hi-mn+pad)/c[J]+vl[J]; nl=(lo-mx-pad)/c[J]+vu[J]; vu[J]=np.minimum(vu[J],nu+1e-13*(abs(nu)+abs(vl[J]))); vl[J]=np.maximum(vl[J],nl-1e-13*(abs(nl)+abs(vu[J])))
                if (vl>vu).any(): return False
        return True
    def grange(s,vl,vu): 
        lo,hi=super().grange(vl,vu)
        if getattr(s,'gb',None) is not None: lo=np.maximum(lo,s.gb[0]); hi=np.minimum(hi,s.gb[1])
        return lo,hi
    def bound(s,nd,xt=None):
        s.gb=None
        if not s.tight3(nd): return np.inf,None
        s.gb=(nd[4],nd[5]); st,b,x=s.lp(*nd[:4],s.fm,xt); s.gb=None; return (b*s.sw if np.isfinite(b) else (np.inf if b>0 else 0.)),x
    def branch(s,nd,x,nc=3):
        if x is None:                                                          # no usable LP answer: split the widest box side in the middle
            w=[(nd[1]-nd[0])/np.maximum(nd[1],1e-9),(nd[3]-nd[2])/np.maximum(nd[3],1e-9)]; q=0 if w[0].max()>=w[1].max() else 1; k=int(w[q].argmax()); z=(nd[2*q][k]+nd[2*q+1][k])/2; ch=[]
            for sd in (0,1):
                n2=[r.copy() for r in nd]; n2[2*q+1-sd][k]=z; b,xx=s.bound(n2); ch.append((b,n2,xx))
            return ch,(2*q,k,z)
        l,u,vl,vu,gl,gu=nd; X=np.clip(x[:10]*s.sx,l,u); G=np.clip(x[10+s.m:20+s.m]*s.sg,gl,gu); E=s.AI@X; gt=s.t-s.AI.T@(s.o[s.I]/np.maximum(E,1e-300)); W=x[30+s.m:40+s.m]*s.sw; er=np.maximum(abs(X*G),abs(X*gt))-W; er=np.maximum(er,0); C=[]
        for k in np.argsort(-er)[:nc]:
            if er[k]<=0: continue
            for w,val,a,b in ((0,X[k],l[k],u[k]),(4,G[k],gl[k],gu[k])):
                if b-a<=1e-12*max(1,abs(a)): continue
                z=min(max(val,a+.2*(b-a)),b-.2*(b-a))
                if w==0 and a<=1e-3*b and b>1: z=min(z,b*.3)
                if w==4 and a<0<b and min(-a,b)>.02*(b-a) and abs(val)<.02*(b-a): z=0.
                C.append((w,k,z))
        dv=(vu-vl)/np.maximum(vl,1e-9); j=int(dv.argmax()); a,b=vl[j],vu[j]; C.append((2,j,(a*b)**.5 if a>0 and b>4*a else (a+b)/2)); best=None
        for w,k,z in C:
            ch=[]
            for sd in (0,1):
                n2=[q.copy() for q in nd]; 
                if sd==0: n2[w+1][k]=min(n2[w+1][k],z)
                else: n2[w][k]=max(n2[w][k],z)
                b,xx=s.bound(n2,X); ch.append((b,n2,xx))
            g=[min(c[0],s.fm)-s.cur0 for c in ch]; sc=max(g[0],1e-9)*max(g[1],1e-9)*(1 if max(g)<s.fm-s.cur0-1e-15 else 3)
            # volume left as a tie break when bounds do not move
            vol=sum(0. if c[0]>=s.fm else float(np.exp(np.mean(np.log(np.maximum((c[1][1]-c[1][0])/np.maximum(nd[1]-nd[0],1e-12),1e-6)))+np.mean(np.log(np.maximum((c[1][3]-c[1][2])/np.maximum(nd[3]-nd[2],1e-12),1e-6))))) for c in ch); key=(sc/(1e-3+vol))
            if best is None or key>best[0]: best=(key,ch,(w,k,z))
        return best[1],best[2]
def dive(s,nd,lim,TL):
    """depth-first on one node; returns nodes solved and the open list"""
    b,x=s.bound(nd); H=[(b,nd,x)]; n=1; t=time.time(); open_=[]
    if b>=s.fm: return n,[]
    while H and n<lim and time.time()-t<TL:
        b,nd,x=H.pop(); s.cur0=b; ch,_=s.branch(nd,x); n+=1; ch=[c for c in ch if c[0]<s.fm]; ch.sort(key=lambda c:-c[0]); H+=ch
    return n,[(b,nd) for b,nd,_ in H]
S_=None
def ini(nm,rel): 
    global S_; signal.signal(signal.SIGINT,signal.SIG_IGN); S_=Box3(nm,rel)
def job(a): return dive(S_,[q.copy() for q in a[1]],100000,a[2])
if __name__=='__main__':
    nm,rel,TL,NW=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); av=sys.argv[:]; s=Box3(nm,rel); t0=time.time(); print(nm,'best %.12g limit %.12g'%(s.best,s.fm),flush=True); T=[(0.,s.root())]; nn=0; mb=0; ts=t0
    if NW==0:
        n,o=dive(s,T[0][1],10**9,TL); print('nodes',n,'open',len(o),'lowest',min([b for b,_ in o],default=s.fm),'%.1fs'%(time.time()-t0)); print('open boxes holding the best point',sum(bool((nd[0]<=s.x0*(1+1e-9)+1e-9).all() and (nd[1]>=s.x0*(1-1e-9)-1e-9).all()) for _,nd in o),'widest x side of the open boxes %.1e'%max([float((nd[1]-nd[0]).max()) for _,nd in o],default=0)); sys.exit()
    with mp.get_context('spawn').Pool(NW,ini,(nm,rel)) as pool:
        run=[]
        while (T or run) and time.time()-t0<TL:
            T.sort(key=lambda a:a[0])
            while T and len(run)<NW: b,nd=T.pop(0); run.append(((b,nd),pool.apply_async(job,((b,nd,2. if len(T)<4*NW else 15.),))))
            for z in [z for z in run if z[1].ready()]: run=[q for q in run if q is not z]; n,o=z[1].get(); nn+=n; T+=o
            if time.time()-ts>10: ts=time.time(); L=[b for b,_ in T]+[z[0][0] for z in run]; print('%.0fs nodes %d open %d lowest %.6e'%(ts-t0,nn,len(L),min(L)),flush=True); pickle.dump(dict(name=nm,fm=s.fm,T=T+[z[0] for z in run]),open('runs/byd_%s.pkl'%nm,'wb'))
            time.sleep(.01)
        pool.terminate()
    print('RESULT',nm,'PROVED: nothing below %.12g'%s.fm if not T and not run else 'open %d'%(len(T)+len(run)),'nodes',nn,'%.0fs'%(time.time()-t0))
