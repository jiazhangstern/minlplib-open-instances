"""size of the rest of a tree from sampled open nodes, by random dives below each (Knuth): est.py INST CUT FRONTFILE SECONDS SEED"""
import sys,lzma,pickle,time; b,CUT,ff,TL,seed=sys.argv[1],float(sys.argv[2]),sys.argv[3],float(sys.argv[4]),int(sys.argv[5]); from sbb import *
F=pickle.load(lzma.open(ff)); P=build(b,CUT); P=slim(mixes(P,P['cap'],False),.005); s=BB(P,'at',NC=8,LOOK=3,REL=2,ITL=200); s.rule,s.ep='exp',(105.*abs(CUT)/27924.8 if b!='a5' else 70.); rng=np.random.default_rng(seed); s.run(); B0=s.getb(); E=[]; t0=time.time(); D=[]
while time.time()-t0<TL:
    v,cuts=F[int(rng.integers(len(F)))]; B=B0; w=1.; tot=0.; d=0; kap=60.
    while True:
        s.cutdown(s.m0); s.add(cuts); s.setb(B); v=max(v,s.run()); tot+=w
        if v>=CUT: break
        x=np.array(s.H.getSolution().col_value); B=s.getb(); r=s.branch(v,cuts,B,x)
        if r is None: print('RANK ONE',v); break
        z,dv=r; k=[j for j in (0,1) if v+dv[j]<CUT-1e-9]; tot+=w*(2-len(k))
        if not k: break
        p=np.exp(-np.array([dv[j] for j in k])/kap); p/=p.sum(); j=int(rng.choice(len(k),p=p)); w/=p[j]; cuts=cuts+[(z[1],z[2],z[3],float(z[4]),(1,-1)[k[j]])]; d+=1
    E.append(tot); D.append(d)
T=np.array(E); print(b,'open nodes',len(F),'dives',len(T),'nodes below an open node: mean %.0f, median %.0f, largest %.0f'%(T.mean(),np.median(T),T.max()),'mean without the largest %.0f'%np.sort(T)[:-1].mean(),'depth %.1f'%np.mean(D),'-> rest of the tree about %.1e'%(T.mean()*len(F)),flush=True)
