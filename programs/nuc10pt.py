from nucpt import *; import glob
best=(-1,None)
for f in glob.glob('runs/sb_10b_*.log'):
    s=open(f).read()
    if 'BEST' in s: best=max(best,(float(s.split('BEST')[1].split()[0]),f))
s=open(best[1]).read(); pr=[int(v) for v in s.split('PATTERN')[1].split('\n')[0].split()]; e=np.array([float(v) for v in s.split('EPS')[1].split('\n')[0].split()]); print(best)
t0=time.time(); P,x,k,G=point('nuclear10b',pr,e); vi=violation(P,x); o=objective(P,x); print('k_T %.10f objective %.10f violation %.2e %.0fs'%(k,o,vi,time.time()-t0))
if vi<1e-9:
    r=rec('nuclear10b',-1.1828,'numeric-cert','burn-up chain inequality with capped convex functions (12 caps) + cone program in the power vector (k falls every step); relaxation infeasible for k_T>=1.1828, dual certificate checked separately; reload structure checked (linearised, 13 fresh); point: own reload-pattern search (one bundle arrives with lowered K, which the linearised model allows), verified',x=list(x)); print(r['new_primal'],r['relgap'])
