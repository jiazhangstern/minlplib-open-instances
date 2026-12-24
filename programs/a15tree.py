"""parallel branching for arki0015: usage a15tree.py TARGET seconds workers"""
import a15bb; from a15bb import *
TG=float(sys.argv[1]) if __name__=='__main__' else None
def tight(bx,tgt,js,cuts):
    r=a15bb._ob((bx,tgt,js,cuts))
    if r is None: return None
    El,Eh,Kl,Kh=[a.copy() for a in bx]
    for j,a,b in r:
        A,B,i,t=(El,Eh,j//21,j%21) if j<nE else (Kl,Kh,(j-nE)//22,(j-nE)%22); pad=1e-6*(1+abs(B[i,t]))
        if a is not None: A[i,t]=max(A[i,t],a-pad)
        if b is not None: B[i,t]=min(B[i,t],b+pad)
    if (El>Eh+1e-9).any() or (Kl>Kh+1e-9).any(): return None
    return prop((El,Eh,Kl,Kh))
def node(a):
    bx,tgt,dep=a; cuts={}
    for rd in range(3):
        v,x,cuts=kelley(bx,tgt,n=12,cuts=cuts)
        if x is None or v<=tgt: return (min(v,tgt),None)
        v,x,inf,m=lp(bx,cuts); L=[]
        if v<=tgt: return (tgt,None)
        for r,t,G,H,U,p,q in inf:
            z=float(sum(W[r,t,i]*x[iK(i,t)] for i in range(5)))
            if U is None: L.append((D[r,t]*hm[r,t]*(x[G]-g(z)),r,t,0,0))
            else:
                e=x[iE(ix[r],t)]; L.append((D[r,t]*(x[U]-g(z)*h(e,Y[r,t])),r,t,p,q))
        L.sort(reverse=True); js=[]
        for _,r,t,p,q in L[:10]: 
            js+=[iK(i,t) for i in range(5) if W[r,t,i] and t>1]
            if r in LD and t<=21: js.append(iE(ix[r],t))
        js=np.array(list(dict.fromkeys(js))); w0=sum((bx[1][j//21,j%21]-bx[0][j//21,j%21]) if j<nE else (bx[3][(j-nE)//22,(j-nE)%22]-bx[2][(j-nE)//22,(j-nE)%22]) for j in js); nb=tight(bx,tgt,js,cuts)
        if nb is None: return (tgt,None)
        bx=nb; w1=sum((bx[1][j//21,j%21]-bx[0][j//21,j%21]) if j<nE else (bx[3][(j-nE)//22,(j-nE)%22]-bx[2][(j-nE)//22,(j-nE)%22]) for j in js)
        if w1>.8*w0: break
    # branch: score K and E variables by the gaps of the terms they enter, times their share of the term's width
    sc={}
    for gp,r,t,p,q in L[:12]:
        if gp<=0: continue
        wd=np.array([W[r,t,i]*(bx[3][i,t-1]-bx[2][i,t-1]) for i in range(5)])
        if wd.sum()>1e-9 and (p>0 or r not in LD):
            for i in range(5):
                if wd[i]>0: sc[('K',i,t)]=sc.get(('K',i,t),0)+gp*wd[i]/wd.sum()
        if r in LD and t<=21 and q>0: sc[('E',ix[r],t)]=sc.get(('E',ix[r],t),0)+gp
    k,i,t=max(sc,key=sc.get); lo,hi=(bx[2],bx[3]) if k=='K' else (bx[0],bx[1]); xv=float(x[iK(i,t)] if k=='K' else x[iE(i,t)]); a_,b_=lo[i,t-1],hi[i,t-1]; pt=min(max(.6*xv+.4*.5*(a_+b_),a_+.15*(b_-a_)),a_+.6*(b_-a_)); ch=[]
    for side in (0,1):
        c=[u.copy() for u in bx]; tgtarr=c[(3 if side==0 else 2) if k=='K' else (1 if side==0 else 0)]; tgtarr[i,t-1]=pt; ch.append(prop(tuple(c)))
    return (v,ch,(k,LD[i],t,round(pt,3)))
if __name__=='__main__':
    TL=float(sys.argv[2]); nw=int(sys.argv[3]); t0=time.time(); bx,v,_=pickle.load(open('runs/a15_bx.pkl','rb')); hq=[(-v,0,bx,0)]; c=1; done=0; run=[]; last=0; worst=v
    with mp.Pool(nw) as pool:
        while hq or run:
            while hq and len(run)<nw and time.time()-t0<TL: b,_,bx,d=heapq.heappop(hq); run.append((-b,d,bx,pool.apply_async(node,((bx,TG,d),))))
            if not run: break
            time.sleep(.02); nr=[]
            for b,d,bx,f in run:
                if not f.ready(): nr.append((b,d,bx,f)); continue
                r=f.get(); done+=1
                if r[1]:
                    for k in r[1]:
                        if (k[0]<=k[1]+1e-9).all() and (k[2]<=k[3]+1e-9).all(): heapq.heappush(hq,(-min(b,r[0]),c,k,d+1)); c+=1
                    if done<12: print('  node bound %.5f'%r[0],'split',r[2],flush=True)
            run=nr
            if time.time()-last>15: last=time.time(); al=[-q[0] for q in hq]+[q[0] for q in run]; print('nodes',done,'open',len(al),'bound %.5f'%max(al,default=TG),'%.0fs'%(time.time()-t0),flush=True); pickle.dump((hq,[(b,d,bx) for b,d,bx,_ in run],TG,done),open('runs/a15_tree.pkl','wb'))
    al=[-q[0] for q in hq]; print('END nodes',done,'open',len(al),'bound',max(al+[TG]),'%.0fs'%(time.time()-t0)); 
    if not al: print('PROVED J <=',TG)
