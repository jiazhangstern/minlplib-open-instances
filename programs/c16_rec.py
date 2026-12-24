from c16 import *; from chim import setup; from ledger import rec; import os; os.makedirs('results/chimera',exist_ok=True)
K={'chimera_mgw-c16-2031-01':(-4020,2),'chimera_mgw-c16-2031-02':(-4020,2),'chimera_rfr-01':(-23682,20),'chimera_rfr-02':(-23618,20),'chimera_selby-c16-01':(-14960,20),'chimera_selby-c16-02':(-14917,20)}
for nm in sys.argv[1:]:
    Em,D=K[nm]; P,N,J,C,sg=ising(nm); f='runs/%s.th.npy'%nm; d=np.load(f,allow_pickle=True)[0] if os.path.exists(f) else dict(w=4,st=[0,3,6,9,12],th=list(np.load('runs/%s.th4.npy'%nm,allow_pickle=True)),lb=None); a=load('runs/%s.chi'%nm,16)
    S=Dec(a,d['w'],d['st'],1024,threads=2); S.ti=d['th']; e,_=S.solve(); np.savez_compressed('results/chimera/%s.split.npz'%nm,w=d['w'],st=d['st'],SC=1024,**{'%s%d'%(k,i):t[k] for i,t in enumerate(d['th']) for k in t})
    X=[solx(P,q) for q in readsol(nm).values()]; x=max((x for x in X if violation(P,x)==0),key=lambda x:objective(P,x))
    _,N,J,C,sg,D_,hub,pos,hs=setup(nm,16); bn=sorted(P.int); sp=[1 if x[v]>.5 else -1 for v in bn]+[1]; g=sp[hub] if hub is not None else 1; s=np.ones((16,16,2,4),np.int8)     # listed solution on the lattice, field spin gauged to +1
    for i,p in pos.items(): s[p//8//16,p//8%16,int((p%8)//4==hs),p%4]=sp[i]*g
    assert energy(a,s)==(-C-Fr(objective(P,x)).limit_denominator(10**6))*D==Em; np.save('results/chimera/%s.point.npy'%nm,s); eb=-(-e//1024); par=sum(int(abs(x).sum()) for x in a.values())%2
    if (eb-par)%2: eb+=1                 # E has the parity of the sum of couplings
    b=float(-C-Fr(eb,D)); print(nm,'strips E>=%.3f'%(e/1024),'with parity',eb,'bound',b,'point',energy(a,s))
    r=rec(nm,b,'exact','Chimera C16: Lagrangian split into overlapping column strips, each solved exactly in integers; split and check in results/chimera',x=list(x),optimal=abs(b-objective(P,x))<1e-9); print('   ',r['listed_dual'],r['new_dual'],r['listed_primal'],r['closed'])
