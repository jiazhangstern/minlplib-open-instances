"""line switching guided by multipliers: first-order effect of toggling every line on the remaining violation; best candidates solved exactly. args: seconds procs startpkl(optional)"""
from ts2383b import *
import ts2383b as T
rowsb=collections.defaultdict(list)
for k in range(m):
    if P.con[k] and P.con[k][0]!='n':
        z=[j for j in set(vs(P.con[k])) if j in ends]
        if len(z)==1: rowsb[z[0]].append(k)

NBUS=2383; E0=11544; F0=13927
if __name__=='__main__' and not os.path.exists('runs/op/ts2383_ang.pkl'):
    Pp=read('transswitch2383wpp'); pr=sorted({tuple(sorted(j-F0 for j in Pp.J[k])) for k in range(Pp.m) if Pp.con[k][0]=='n' and len(Pp.J[k])==2 and (abs(Pp.cl[k]+.26)<1e-9 or abs(Pp.cu[k]-.26)<1e-9)}); pickle.dump(pr,open('runs/op/ts2383_ang.pkl','wb')); print('angle pairs',len(pr),flush=True)
def init2():
    global S2,GA,AP
    AP=np.array(pickle.load(open('runs/op/ts2383_ang.pkl','rb'))); x,f,g=build(P); n=len(quad); s=ca.SX.sym('s',n); q=len(AP); w=ca.SX.sym('w',q); E=ca.SX(m,1); E[quad]=s; i=AP[:,0].tolist(); j=AP[:,1].tolist(); ei=x[[E0+a for a in i]]; ej=x[[E0+a for a in j]]; fi=x[[F0+a for a in i]]; fj=x[[F0+a for a in j]]; im=fi*ej-ei*fj; re=ei*ej+fi*fj; t=np.tan(.26-1e-6)
    S2=ca.nlpsol('S','ipopt',dict(x=ca.vertcat(x,s,w),f=1000*(ca.sum1(s)+ca.sum1(w))+1e-7*f,g=ca.vertcat(g-E,im-t*re-w,-im-t*re-w)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-8,'ipopt.max_iter':300,'ipopt.max_cpu_time':80}); GA=ca.Function('G',[x],[ca.fmax(ca.fabs(im)-t*re,0)])
def run2(a):
    off,x0=a; lb,ub=lb0.copy(),ub0.copy(); x0=x0.copy()
    for j in B: lb[j]=ub[j]=x0[j]=0. if j in off else 1.
    n=len(quad); q=len(AP); z=n+q; r=S2(x0=np.concatenate([x0,np.full(z,1e-3)]),lbx=np.concatenate([lb,np.zeros(z)]),ubx=np.concatenate([ub,np.full(z,1e9)]),lbg=np.concatenate([cl,np.full(2*q,-1e20)]),ubg=np.concatenate([cu,np.zeros(2*q)])); X=np.array(r['x']).ravel(); st=S2.stats()['return_status']; sl=np.maximum(X[P.n:],0); ok='Succ' in st or 'Accept' in st
    lam=np.array(r['lam_g']).ravel(); x=X[:P.n]; y=x.copy(); pred={}
    if ok:
        for b,K in rowsb.items(): y[b]=1.; dv=sum(lam[k]*ev(P.con[k],y,P) for k in K); y[b]=x[b]; pred[b]=(dv if b in off else -dv)/1000.
    else: print('   ',st,S2.stats()['iter_count'],'%.3e'%sl.sum(),flush=True)
    return off,(sl.sum() if ok else 1e9),x,pred
if __name__=='__main__':
    TL,np_,W=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[4]); T0=time.time(); off,x=pickle.load(open(sys.argv[3] if len(sys.argv)>3 else 'runs/op/ts2383_best.pkl','rb'))[:2]; off=frozenset(off); pool=mp.get_context('spawn').Pool(np_,initializer=init2); cur=pool.apply(run2,((off,np.array(x,float)),)); print('start',cur[1],len(off),flush=True); tabu={}; best=cur; it=0
    while time.time()-T0<TL and cur[1]>1e-7:
        it+=1; pr=sorted((v,b) for b,v in cur[3].items() if tabu.get(b,0)<it); c=[b for v,b in pr[:W]]; print('  predicted',[(round(v,4),sorted(ends[b]),'on' if b in cur[0] else 'off') for v,b in pr[:5]],flush=True); top=[b for v,b in pr[:12]]
        cand=[cur[0]^{b} for b in c]+[cur[0]^set(top[:2]),cur[0]^set(top[:4]),cur[0]^set(top[:8])]; R=[r for r in pool.imap_unordered(run2,[(frozenset(o),cur[2]) for o in cand])]; R.sort(key=lambda r:r[1]); n=R[0]; ch=n[0]^cur[0]
        for b in ch: tabu[b]=it+8
        cur=n; print('step',it,'slack %.6f'%cur[1],'toggled',[sorted(ends[b]) for b in ch][:4],'off',len(cur[0]),'others',[round(r[1],4) for r in R[1:5]],'%.0fs'%(time.time()-T0),flush=True)
        if cur[1]<best[1]-1e-9: best=cur; pickle.dump((best[0],best[2],best[1]),open('runs/op/ts3a_best.pkl','wb'))
    print('END best',best[1],len(best[0]))
