"""python boxtest.py name maxblock seconds "b,b,b" dv dang : HYPOTHESIS TEST ONLY. Same relaxation as sdptrunc.py, but the voltages of the given buses are boxed around the listed point (and the angle
differences between them), with lifted nonlinear cuts on their lines. The value is a bound for that box, NOT for the instance; nothing is recorded."""
import sys,os,time; T00=time.time(); BX=list(map(int,sys.argv[4].split(','))); DV,DA=float(sys.argv[5]),float(sys.argv[6]); src=open('sdptrunc.py').read(); head,tail=src.split('\nimport os\n'); sys.argv=sys.argv[:4]; exec(head); lo,hi=np.array(lo,float),np.array(hi,float)
X=min([np.array(solx(P,d),float) for d in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-6 else 1e99); V={v:X[v] for v in K.th.values()}; A={v:X[q] for q,v in K.th.items()}; vb={}
for b in BX:
    j=K.bus[b]; l,u=max(math.sqrt(lo[j]),V[b]-DV),min(math.sqrt(hi[j]),V[b]+DV); vb[b]=(l,u); lo[j],hi[j]=l*l,u*u; print('bus',b,'box %.4f %.4f listed %.4f'%(l,u,V[b]))
nc=0
for (a,b),(r,q) in list(K.W.items()):
    if a not in vb or b not in vb: continue
    (la,ua),(lb_,ub_)=vb[a],vb[b]; best=None
    for sg in (1,-1):                                                    # sign convention of the imaginary part, read off the listed point
        pass
    sg=-1; ph=sg*(A[a]-A[b]); cd=math.cos(DA); sa,sb=la+ua,lb_+ub_
    c={r:sa*sb*math.cos(ph),q:sa*sb*math.sin(ph)}
    for ea,eb,rhs in ((ub_,ua,ua*ub_*cd*(la*lb_-ua*ub_)),(lb_,la,la*lb_*cd*(ua*ub_-la*lb_))):
        d=dict(c); d[K.bus[a]]=-ea*cd*sb; d[K.bus[b]]=-eb*cd*sa; K.L.append((d,rhs,math.inf)); nc+=1
        v=sum(cf*(V[a]**2 if j==K.bus[a] else V[b]**2 if j==K.bus[b] else V[a]*V[b]*math.cos(ph) if j==r else V[a]*V[b]*math.sin(ph)) for j,cf in d.items())-rhs; assert v>-1e-9,(a,b,v)
print('added cuts',nc,flush=True); r=None
import json; E_=json.loads(os.environ.get('SET','{}')); st,val,y,lam,Zs,xs=relax3(K,lo,hi,verbose=False,tl=TL,OPT=E_,OS=1.); from repair import repair; b0=check2(K,lo,hi,y,lam,Zs); b1,y1=repair(K,lo,hi,y,lam,Zs,xs)
UB=objective(P,X); print('BOX RESULT',nm,'block',MB,st,'value %.4f checked %.4f repaired %.4f'%(val,b0,b1),'best point %.4f gap %.3e'%(UB,(UB-max(b0,b1))/UB),'%.0fs'%(time.time()-T00))
import pickle; pickle.dump((y1,lam,Zs,xs),open('runs/w2/box_%s_%d.pkl'%(nm,MB),'wb'))
