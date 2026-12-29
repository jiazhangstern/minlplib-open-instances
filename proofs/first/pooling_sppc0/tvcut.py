"""tests of prove(): against true points, against cert() of the search, and with damaged input"""
import vcut,os,sys,pickle,time,glob; from vcut import *
b=os.environ['INST']; vcut.INST=b; m=full(model(b)); N=Net_(m); print('quality rows per terminal',sorted({len(q) for q in N.Q})); q=pickle.load(open(sys.argv[1],'rb')); C=q['cuts']; rng=np.random.default_rng(1); P=[]
sys.path.insert(0,os.environ.get('NETDIR',os.path.dirname(os.path.abspath(__file__)))); av=sys.argv; sys.argv=['x',b]; from gs import G; a=G(b); sys.argv=av; N0=a.N; files=sorted(glob.glob(sys.argv[2])); X=[]
qs=[np.load(f)['q'] for f in files if 'q' in np.load(f)][:60]
for k in range(300):
    z=qs[k%len(qs)].copy()
    if k>=len(qs):
        for l in rng.choice(a.nL,int(rng.integers(1,a.nL+1)),replace=False): e=np.where(a.aq[:,1]==l)[0]; g=rng.dirichlet(np.full(len(e),.2)); h=rng.random(); z[e]=(1-h)*z[e]+h*g; z[e]/=z[e].sum()
    y,zz,v=a.stepY(z); y=np.maximum(y,0); zz=np.maximum(zz,0)
    if k%3==2: s_=rng.random(len(y)); y=y*s_          # fewer deliveries: may break a quality row through the direct flows, so only checked points are used
    x=np.r_[z[N0.qi]*y[N0.yi],zz,[z[np.where((a.aq[:,0]==i)&(a.aq[:,1]==l))[0][0]] for (l,i) in sorted(m['qi'],key=lambda t:m['qi'][t])]]
    if (m['A']@x-m['rhs']).max()<1e-5: X.append(x)
X=np.array(X); print('true points',len(X)); t=time.time(); w=-9e9; dd=0; J=rng.choice(len(C),min(1500,len(C)),replace=False); mm=9e9; tight=0
for j in J:
    c=C[j]; S=[N.pool[c['l']]['T'][a_] for a_ in c['act']]; r=prove(N,c['l'],S,c['al'],c['be'],c['cells'],c['cond']); assert r is not None; v=X[:,r[0]]@r[1]-r[2]; w=max(w,v.max()); tight+=v.max()>-.05; e=np.zeros(m['n']); e[c['k']]=c['v']; e[r[0]]-=r[1]; dd=max(dd,abs(e).max(),abs(r[2]-c['d']))
print('cuts',len(J),'largest value of row minus right side at a true point %.2e'%w,'cuts that a true point meets within 0.05:',int(tight),'| largest difference to the search %.1e'%dd,'%.1f ms each'%(1e3*(time.time()-t)/len(J)))
bad=[0,0,0]; viol=0
for j in J[:300]:
    c=C[j]; S=[N.pool[c['l']]['T'][a_] for a_ in c['act']]; ce=c['cells']
    if len(ce)>1: bad[0]+=prove(N,c['l'],S,c['al'],c['be'],ce[1:],c['cond']) is None; bad[1]+=1          # a cell is missing
    ce2=[(lo,hi,{z:y*.5 for z,y in Y.items()}) for lo,hi,Y in ce]; r=prove(N,c['l'],S,c['al'],c['be'],ce2,c['cond']); bad[2]+=r[2]>=c['d']-1e-9; viol+=(X[:,r[0]]@r[1]-r[2]).max()>1e-6
print('cell missing: refused',bad[0],'of',bad[1],'| halved multipliers: right side not smaller in',bad[2],'of 300, true points cut off by',viol)
