"""size and time of a whole tree by stochastic enumeration: from a sample of N open nodes, every node of the sample is developed to the next target, then N of the new open nodes are drawn; the weights multiply.
se.py TAG FRONT N STEP SEED KEY=VAL...     environment: INST, CUT, END (last target, default CUT)"""
import sys,json,os; tag,ff,N,step,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]); kw=dict(x.split('=') for x in sys.argv[6:]); sys.argv=['x']; os.environ['SEP']=kw.pop('SEP','1'); so={k[2:]:kw.pop(k) for k in list(kw) if k.startswith('S_')}; os.environ['SEPO']=json.dumps({k:(float(v) if '.' in v else int(v)) for k,v in so.items()})
import lzma,pickle,time; import tree_run; from sbb import *
b_=os.environ.get('INST','a5'); CUT=float(os.environ.get('CUT','-27924.80')); END=float(os.environ.get('END',CUT)); F=pickle.load(lzma.open(ff)); kinds=kw.pop('kinds','at'); ep=float(kw.pop('EP','70')); sl=float(kw.pop('slim','.005')); ho={k[2:]:kw.pop(k) for k in list(kw) if k.startswith('H_')}; at={k:float(kw.pop(k)) for k in list(kw) if k in ('TH','TOP','AL','SKIP')}; kw_ke=kw.pop('KE','0'); OPT=dict(NC=10,LOOK=4,REL=3,ITL=200); OPT.update({k:int(v) for k,v in kw.items()}); P=build(b_,CUT); P=mixes(P,P['cap'],False); P=slim(P,sl) if sl>0 else P
W=BB(P,kinds,**OPT); W.rule,W.ep='exp',ep; W.KE=float(kw_ke)
for k,v in at.items(): setattr(W,k,int(v))

for k,v in ho.items(): print(k,W.H.setOptionValue(k,float(v) if '.' in v else int(v))) if 0 else W.H.setOptionValue(k,float(v) if '.' in v else int(v))
W.run(); W.B0=W.getb(); tree_run.W=W; rng=np.random.default_rng(seed); w=1.; S=[(f[0],f[1]) for f in F]; T=min(f[0] for f in S); tot=tim=0.; NN=0; t0=time.time(); H=[]
while S:
    T=min(T+step,END); M=len(S)
    if M>N: S=[S[int(j)] for j in rng.choice(M,N,replace=False)]; w*=M/N
    new=[]; nn=0; t1=time.time()
    for v,cu in S:
        if v>=T: new.append((v,cu)); continue
        r=tree_run.work((0,cu,T,1e9)); nn+=r[2]; NN+=r[2]; new+=[(q[1],q[2]) for q in tree_run.leaves(cu,r[1])]
    tot+=w*nn; tim+=w*(time.time()-t1); H.append((round(T),'%.1e'%(w*len(new)))); S=new; print('   level %d open %.2e nodes so far %.2e processor hours %.2f ms/node %.0f'%(T,w*len(new),tot,tim/3600,1e3*tim/max(tot,1)),flush=True)
    if T>=END: break
print('%-10s nodes %.2e processor hours %.1f ms/node %.0f lps/node %.1f it/lp %.0f | %.0fs | open '%(tag,tot,tim/3600,1e3*tim/tot,W.nlp/max(NN,1),W.it/W.nlp,time.time()-t0),' '.join('%d:%s'%h for h in H),flush=True)
