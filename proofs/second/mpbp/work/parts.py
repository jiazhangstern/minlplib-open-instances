"""combine the arc-count parts of an instance: python parts.py 47 [seedtag]   -> bound and coverage"""
import re,glob,sys,collections
def parts(n,only=None):
    R={}      # (tlo,thi,slo,shi) -> (bound, log)
    best=max(float(l.split()[1]) for l in [open('work/sol/mpbp_%s.sol'%n).readline()])
    for f in glob.glob('runs/p%s*_*.log'%n):
        if only and not re.search(only,f): continue
        for l in open(f):
            m=re.match(r"RESULT mpbp_(\d+) (\w+) bound (\S+) best known (\S+) .*fix=T:(\d+):(\d+)(?:,S:(\d+):(\d+))?'",l)
            if m and m.group(1)==n:
                st,b,bk=m.group(2),float(m.group(3)),float(m.group(4)); assert st in ('optimal','infeasible','timelimit'),st
                if st=='infeasible': b=bk-5e-5*abs(bk)
                k=(int(m.group(5)),int(m.group(6)),int(m.group(7) or 0),int(m.group(8) or 9999)); 
                if k not in R or b<R[k][0]: R[k]=(b,f)
    def at(t):       # for every number s of fillings the best bound of a part that contains (t,s); then the worst s
        L=[(b,a,c if c<99 else 10**9) for (lo,hi,a,c),(b,f) in R.items() if lo<=t<=(hi if hi<999 else 10**9)]; return max(min([b for b,a,c in L if a<=s_<=c],default=1e99) for s_ in range(0,130))
    P={t:at(t) for t in range(0,1000)}; return best,P,R
if __name__=='__main__':
    for n in sys.argv[1].split(','):
        best,P,R=parts(n,sys.argv[2] if len(sys.argv)>2 else None); mx=max(P.values()); lo=[t for t in P if P[t]>best+1e-4*abs(best)]; print('mpbp_'+n,'best point %.4f'%best,'bound over all parts %.4f'%max(mx,best) if mx<1e98 else 'coverage incomplete','gap %.2e'%((max(mx,best)-best)/abs(best)),'open counts',{t:round(P[t],1) if P[t]<1e98 else None for t in lo[:24]})
