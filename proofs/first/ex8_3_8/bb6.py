"""python bb6.py seconds workers fac tag [near] : ex8_3_8, cover of all sorted outlet levels a_1>=..>=a_5 and all outlet values b_k by boxes with a certificate (boxb.py) below C3*(1+.9 fac).
Split side chosen by trial LPs over the ten coordinates. State runs/bb6<tag>.pkl; key = start box + path of halves; split{key:(j,m)}, j<5 level, j>=5 outlet b. 'near' = only a box around the listed network (timing test, no proof)"""
import os; os.environ['OMP_NUM_THREADS']='1'
import sys,time,pickle,itertools,multiprocessing as mp,signal; from boxb import *
FAC=float(sys.argv[3]); TAG=sys.argv[4]; P=Prob(8,FAC); OUT='runs/bb6%s.pkl'%TAG; AE=np.array([0,.03,.3,.8,1.5,2.5,3.5,4.5,5.25,6.])
def start():
    n=len(AE)-1; T=[]
    for c in itertools.product(range(n),repeat=5):
        if all(c[i]>=c[i+1] for i in range(4)): l=AE[list(c)]; h=AE[[i+1 for i in c]]; T.append(('r'+''.join(map(str,c))+'.',l,h,np.zeros(5),np.array([P.bmax(x) for x in l])))
    return T
def mid(j,z):
    k=j%5; lo,hi=(z[0],z[1]) if j<5 else (z[2],z[3]); lo,hi=float(lo[k]),float(hi[k]); return float(np.sqrt(max(lo,1e-3)*hi)) if j<5 and hi<=.8 and hi>2.5*max(lo,1e-3) else (lo+hi)/2
def half(z,j,m,s):
    q=[x.copy() for x in z]; q[(1 if s==0 else 0) if j<5 else (3 if s==0 else 2)][j%5]=m; q[3]=np.minimum(q[3],[P.bmax(x) for x in q[0]]); return q
def full(q): return all(q[1][i]>=q[0][i+1] for i in range(4)) and (q[3]>=q[2]).all()
def work(z):
    key,*z=z; ord_=z.pop() if len(z)>4 else None; r=None; lv=9.
    try:
        for nb,rd,ex in ((8,16,9.),(12,24,.11),(18,30,.05),(26,40,.025)) if len(key)<18 else ((8,16,9.),(12,24,.3),(18,30,.15),(26,40,.08)):
            if r is not None and lv>ex*XS: break
            r=box(P,z[0],z[1],bl=z[2],bh=z[3],nb=nb,rounds=rd,stop=P.lim); lv=r[1]-P.lim
            if r[0]<=P.lim: return key,z,True,nb,r[0],None
    except Exception as e: pass
    o=[]
    try: base=box(P,z[0],z[1],bl=z[2],bh=z[3],nb=8,rounds=8)[1]-P.lim
    except Exception: base=lv
    cand=set(range(10)) if ord_ is None else set(range(5))|set([j for j in ord_ if j>4][:2])|{5+hash(key)%5}; mx=np.full(10,9.)          # all levels, the best outlet ranges of the parent and one other
    for j in range(10):
        if j not in cand: o.append(0.); continue
        lo,hi=(z[0],z[1]) if j<5 else (z[2],z[3]); w=hi[j%5]-lo[j%5]; v=[]; m=mid(j,z)
        if w<1e-6: o.append(0.); continue
        for s in (0,1):
            q=half(z,j,m,s)
            if not full(q): v.append(-9.); continue
            try: v.append(box(P,q[0],q[1],bl=q[2],bh=q[3],nb=8,rounds=8)[1]-P.lim)
            except Exception: v.append(9.)
            if v[-1]>8: break
        mx[j]=max(v); u=[min(max(base-max(q,-.03),0.),1.)+(.004+.02*np.log((hi[j]+.02)/(lo[j]+.02)) if j<5 else .004) for q in v]; o.append(-u[0]*u[1])          # product of the gains of both halves (gains below the target count little)
    j=int(np.argmin(o[:5])); jb=5+int(np.argmin(mx[5:]))
    if mx[jb]<min(mx[j],base)-.25*max(base,.01) or min(o[:5])==0: j=jb                 # an outlet split only if its worse half is clearly better than that of the best level split
    return key,z,False,j,lv,mx
LV=int(os.environ.get('LV','0')); XS=float(os.environ.get('XS','1'))
def ini(): signal.signal(signal.SIGINT,signal.SIG_IGN)
if __name__=='__main__':
    TL=float(sys.argv[1]); NW=int(sys.argv[2]); t0=time.time()
    if os.path.exists(OUT): S=pickle.load(open(OUT,'rb')); assert S['lim']==P.lim
    else:
        T=start()
        if 'near' in sys.argv: d=float(os.environ.get('D','.1')); a0=np.array([5.12503,2.96702,1.67992,.35851,.00549]); w=np.array([d,d,d,d/2,.0025]); l=a0-w;h=a0+w; T=[('near.',l,h,np.zeros(5),np.array([P.bmax(x) for x in l]))]
        if 'only' in sys.argv: q=sys.argv[sys.argv.index('only')+1].split(','); T=[z for z in T if z[0][1:-1] in q]          # test on some start boxes
        S=dict(nm=8,lim=P.lim,fac=FAC,todo=T,done={},split={},stuck=[])
    RK={}; todo=S['todo']; busy=[]; ts=tp=time.time(); n=0; print('start: waiting',len(todo),'limit',P.lim,flush=True)
    def save(): S['todo']=[b[0] for b in busy]+todo; pickle.dump(S,open(OUT+'.tmp','wb')); os.replace(OUT+'.tmp',OUT); S['todo']=todo
    with mp.get_context('fork').Pool(NW,ini) as pool:
        while (todo or busy) and time.time()-t0<TL:
            while todo and len(busy)<NW+1: z=todo.pop(); busy.append((z,pool.apply_async(work,(z+((RK.pop(z[0]),) if z[0] in RK else ()),))))
            for b in [b for b in busy if b[1].ready()]:
                busy.remove(b); key,z,ok,nb,v,o=b[1].get(); n+=1
                if ok: S['done'][key]=(*z,nb,v); continue
                j=nb; m=mid(j,z); S['split'][key]=(j,m)
                if 'v' in sys.argv: print(key[-30:],'excess %.4f'%v,'split',j,'%.4f'%m,'trial %.4f'%min(o),flush=True)
                if len(key)>70: S['stuck'].append((key,*z)); continue
                for s in (0,1):
                    q=half(z,j,m,s)
                    if full(q): todo.append((key+'01'[s],*q)); RK[key+'01'[s]]=[int(i) for i in np.argsort(o)]
                    else: S['done'][key+'01'[s]]=(*q,-1,None)
            if time.time()-tp>20: tp=time.time(); print('done',len(S['done']),'waiting',len(todo),'solved now',n,'depth',max([0]+[len(z[0])-7 for z in todo[-9:]]),'open share %.6f'%sum(.5**(len(z[0].split('.')[1])) for z in todo),'stuck',len(S['stuck']),'%.0fs'%(tp-t0),flush=True)
            if time.time()-ts>60: ts=time.time(); save()
            time.sleep(.003)
        save(); pool.terminate()
    print('COVERED' if not todo and not busy and not S['stuck'] else 'OPEN %d'%(len(todo)+len(busy)),'boxes',len(S['done']),'%.0fs'%(time.time()-t0),flush=True)
