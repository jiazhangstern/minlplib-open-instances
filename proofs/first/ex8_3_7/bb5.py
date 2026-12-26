"""python bb5.py 7|8 seconds workers [fac] : cover of all sorted outlet levels 6>=a_1>=..>=a_5>=0 by boxes with a certificate below the target (boxlp.py). State: runs/bb5_<nm>.pkl, continues from it.
Boxes are kept in a tree (key = path of halves of a start box), so coverage can be replayed."""
import os; os.environ['OMP_NUM_THREADS']='1'
import sys,time,pickle,itertools,multiprocessing as mp,signal; import numpy as np; from boxlp import *
nm=int(sys.argv[1]); FAC=float(sys.argv[4]) if len(sys.argv)>4 else 1e-4; P=Prob(nm,FAC); NB0=8; W=np.sqrt([.10,.15,.22,.31,.43]) if nm==7 else np.sqrt([.3,.3,.3,.3,.3]); OUT='runs/bb5_%d%s.pkl'%(nm,sys.argv[5] if len(sys.argv)>5 else '')
def start(): e=np.linspace(0,6,NB0+1); return {'r'+''.join(map(str,c)):([e[i] for i in c],[e[i+1] for i in c]) for c in itertools.product(range(NB0),repeat=5) if all(c[i]>=c[i+1] for i in range(4))}
def work(z):
    key,l,h=z; t=time.time(); l=np.array(l);h=np.array(h); w=(h-l).max(); r=None
    try:
        for nb,rd,ex in ((8,20,9.),(12,30,.02),(18,40,.0055),(26,50,.002),(36,50,.0004)):
            if nb==8 and w<.1: continue
            if r is not None and r[1]-P.lim>ex: break
            r=box(P,l,h,nb=nb,rounds=rd,stop=P.lim)
            if r[0]<=P.lim: return key,l,h,True,nb,r[0],time.time()-t
    except Exception as e: return key,l,h,False,0,9.,time.time()-t
    # split: the side whose halving lowers the bound of the middle part most (trial LPs); widths decide when no trial helps
    dv=r[1]-P.lim; j=int(np.argmax((h-l)*W)); o=[]
    for i in range(5):
        L,H_=l.copy(),h.copy(); q=(h[i]-l[i])/4; L[i]+=q; H_[i]-=q
        if i<4: L[i]=max(L[i],L[i+1]) if L[i+1]<H_[i] else L[i]
        try: o.append(box(P,L,H_,nb=8,rounds=10)[1]-P.lim if h[i]-l[i]>.2*(h-l).max() else 9.)
        except Exception: o.append(9.)
    if min(o)<0 or min(o)<.9*sorted(o)[2]: j=int(np.argmin(o))
    return key,l,h,j,nb,r[1],time.time()-t
def ini(): signal.signal(signal.SIGINT,signal.SIG_IGN)
if __name__=='__main__':
    TL=float(sys.argv[2]); NW=int(sys.argv[3]); t0=time.time()
    if os.path.exists(OUT): S=pickle.load(open(OUT,'rb')); assert S['lim']==P.lim
    else: S=dict(nm=nm,lim=P.lim,fac=FAC,todo=[(k,l,h) for k,(l,h) in start().items()],done={},split={})
    todo=S['todo']; ts=tp=time.time(); n=0; busy=[]
    def save(): S['todo']=[b[0] for b in busy]+todo; pickle.dump(S,open(OUT+'.tmp','wb')); os.replace(OUT+'.tmp',OUT); S['todo']=todo
    vol=lambda l,h:np.prod(np.array(h)-np.array(l))
    with mp.get_context('fork').Pool(NW,ini) as pool:
        while (todo or busy) and time.time()-t0<TL:
            while todo and len(busy)<NW+2: z=todo.pop(); busy.append((z,pool.apply_async(work,(z,))))
            for b in [b for b in busy if b[1].ready()]:
                busy.remove(b); key,l,h,ok,nb,v,dt=b[1].get(); n+=1
                if ok is True: S['done'][key]=(l,h,nb,v)
                else:
                    j=int(np.argmax((h-l)*W)) if ok is False else ok; m=(l[j]+h[j])/2; S['split'][key]=(j,m)
                    if (h-l).max()<2e-3: print('STUCK',key,l,h,v,flush=True); S.setdefault('stuck',[]).append((key,l,h,v)); continue
                    for s in (0,1):
                        L,H_=l.copy(),h.copy(); (H_ if s==0 else L)[j]=m
                        if all(H_[i]>=L[i+1] for i in range(4)): todo.append((key+'01'[s] if key.find('.')>=0 else key+'.'+'01'[s],L,H_))
                        else: S['done'][key+('' if '.' in key else '.')+'01'[s]]=(L,H_,-1,None)          # no sorted level tuple inside
            if time.time()-tp>15: tp=time.time(); print('done',len(S['done']),'waiting',len(todo),'solved now',n,'smallest side %.4f'%min([9]+[max(np.array(b[0][2])-b[0][1]) for b in busy]),'open volume %.4f'%sum(vol(z[1],z[2]) for z in todo),'stuck',len(S.get('stuck',[])),'%.0fs'%(tp-t0),flush=True)
            if time.time()-ts>60: ts=time.time(); save()
            time.sleep(.003)
        save(); pool.terminate()
    print('COVERED' if not todo and not busy and not S.get('stuck') else 'OPEN %d'%(len(todo)+len(busy)),'boxes',len(S['done']),'%.0fs'%(time.time()-t0),flush=True)
