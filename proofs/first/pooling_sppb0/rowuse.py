from sbb import *
seed=int(sys.argv[1]); TL=float(sys.argv[2]); b=sys.argv[3]; CUT=float(sys.argv[4]); P=build(b,CUT); P=mixes(P,P['cap'],False); s=BB(P,'at',NC=10,LOOK=3,REL=2,ITL=200); s.rule,s.ep='exp',12.; rng=np.random.default_rng(seed); s.H.setOptionValue('simplex_dual_edge_weight_strategy',1); U=np.zeros(s.m0); S=np.zeros(s.m0); cnt=[0]; old=s.branch
def br(v,cuts,B,x): d=abs(np.array(s.H.getSolution().row_dual)[:s.m0]); U[:]+=d>1e-7; S[:]+=d; cnt[0]+=1; return old(v,cuts,B,x)
s.branch=br; t0=time.time(); 
while time.time()-t0<TL: s.dive(rng)
np.savez('use_%s_%d.npz'%(b,seed),U=U,S=S,n=cnt[0])

# add up the counts of all seeds
import glob
D=[np.load(f) for f in glob.glob('use_%s_*.npz'%b)]; np.savez('rowuse_%s.npz'%b,U=sum(d['U'] for d in D),n=sum(int(d['n']) for d in D)); U=sum(d['U'] for d in D); n=sum(int(d['n']) for d in D); print(b,'nodes',n,'rows',len(U),'used in at least 0.5%% of them: %d'%(U>=.005*n).sum())
