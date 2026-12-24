"""record: 12-cap bounds for all versions, new patterns (points built and verified per version)"""
from nucpt import *; from nucrec import certify; import nuccone
C=(1.25,1.1,1.,.9,.8,.7,.6,.5,.4,.3,.2,.1); how='burn-up chain inequality with capped convex functions (12 caps) + cone program in the power vector (k falls every step); dual certificate checked separately; reload structure checked'
fam,k,m,pat=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; Gr=analyse(fam+'a',False)['G']
for v in ('a','b',''):
    nuccone.fresh=lambda _,m=m:m; f=certify(fam+v,m,k,C); assert f[0]<-1e-6,(fam+v,f); x=None
    if pat!='-':
        pr=[int(q) for q in open(pat).read().split('PATTERN')[1].split('\n')[0].split()]; P,x,kk,G=point(fam+v,pr,Gref=Gr); assert violation(P,x)<1e-9
    r=rec(fam+v,-k,'numeric-cert',how+('; point: own reload-pattern search, verified' if x is not None else ''),**({'x':list(x)} if x is not None else {})); print(fam+v,'cert %.1e'%f[0],'dual',r['new_dual'],'primal',r.get('new_primal',r['listed_primal']),'gap %.3e'%r['relgap'],flush=True)
