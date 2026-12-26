"""python pack32.py from limit outdir parts : proof of waterund32 in parts: multipliers in single precision, limit raised to the given value (the replay decides whether they still prove it)"""
import sys,os,pickle,lzma,gzip,numpy as np; sys.path.insert(0,'z'); from nl import *
t,L,out,m=sys.argv[1],float(sys.argv[2]),sys.argv[3],int(sys.argv[4]); f='runs/w2/pc_waterund32%s.pkl'%t; D=pickle.load(open(f,'rb')); assert not D['todo']
P=read('waterund32'); UB=objective(P,min([np.array(solx(P,d),float) for d in readsol('waterund32').values()],key=lambda x:objective(P,x) if violation(P,x)<1e-6 else 1e99)); D['fac']=L/UB-1; D['lim']=UB*(1+D['fac']); os.makedirs(out,exist_ok=True); K=sorted(D['nodes']); E={}
for p in K:
    n=D['nodes'][p]
    if n.pop('nev',0): n['ev']=None; E[p]=[(l,u,(*e[:4],np.asarray(e[4],np.int32),np.asarray(e[5],np.float32))) for l,u,e in pickle.load(gzip.open(f[:-4]+'_ev/n%s.gz'%p,'rb'))]
# the ranges of a step are those of the piece: stored as differences from the root box
lo0,hi0=D['lo0'],D['hi0']; enc=lambda x,b:(np.nonzero(x!=b)[0].astype(np.int16),x[x!=b]); E={p:[(enc(l,lo0),enc(u,hi0),e) for l,u,e in ev] for p,ev in E.items()}
pickle.dump(D,open(out+'/tree.pkl','wb')); q=sorted(E); 
for i in range(m): pickle.dump({p:E[p] for p in q[i::m]},lzma.open(out+'/steps%d.xz'%i,'wb',preset=2))
print('limit',D['lim'],'steps',sum(map(len,E.values())),[os.path.getsize(out+'/'+x)//1000 for x in sorted(os.listdir(out))],'kB')
