"""lncobj.py name soc|sdp : bound with reverse-cone cuts (angle and voltage ranges) and the true objective"""
from elas import *; import elsw
nm,mode=sys.argv[1:3]; P=read(nm); K=index(P,canon2(P)); mc=2; t0=time.time()
from elaschk import ang_ok,thmap
A=ang_ok(P,K); tm=thmap(P,K); K.th={}
for (a,b) in K.W:
    i,j=tm[a],tm[b]
    if tuple(sorted((i,j))) not in A: print('no angle limit on',(a,b)); continue
    l,h=A[tuple(sorted((i,j)))]; K.th[a,b]=[l,h] if i>j else [-h,-l]          # range of theta_b-theta_a  (A holds theta_min_index minus theta_max_index)
assert all(abs(l+h)<1e-9 for l,h in K.th.values()); W0={ab:rq for ab,rq in K.W.items() if ab in K.th}; (sdp(K) if mode=='sdp' else soc(K))
k=copy.copy(K); k.lo=list(K.lo); k.hi=list(K.hi); k.L=list(K.L); mc=max([d//2 for d,_ in K.psd],default=2); Wall=k.W; k.W=W0; cuts(k,k.lo,k.hi); SW=k.sw; k.sw={z:s_ for z,s_ in k.sw.items() if s_[0] in K.th}; elsw.swcuts(k,k.lo,k.hi); k.sw=SW; k.W=Wall
lo,hi=tighten(k); st,val,y,lam,Zs,xs=relax2(k,lo,hi,tl=3000); lb=check2(k,lo,hi,y,lam,Zs); r=json.load(open('results/%s.json'%nm)); pb=r['best_primal']
print(nm,mode,'clique',mc,st,'relax %.4f CHECKED %.4f'%(val,lb),'recorded',r['new_dual'],'primal',pb,'gap %.3e'%((pb-lb)/abs(pb)) if pb else '','%.0fs'%(time.time()-t0),flush=True)
