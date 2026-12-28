"""row families: every row of the collector (mass.H) remembers the place in the program that made it.  on() switches this on; report(...) lists, per place, how many rows were tested with true plans, how many had a nonzero activity, how many were tight, and the largest violation."""
import sys,linecache,os; sys.path[:0]=['work','.']
import numpy as np, mass
_old=mass.H.row
def row(s,d,l,u):
    f=sys._getframe(1); s.__dict__.setdefault('src',[]).append((os.path.basename(f.f_code.co_filename),f.f_lineno,f.f_code,f.f_lasti)); return _old(s,d,l,u)
PLANT=os.environ.get('PLANT','')          # control of the test itself: a planted error.  'over': a repeated variable overwrites instead of adding;  'FILE:LINE:K:FACTOR': coefficient K of the rows made there is multiplied by FACTOR
def bad(s,d,l,u):
    f=sys._getframe(1); d=list(d); fn,ln=os.path.basename(f.f_code.co_filename),f.f_lineno; s.__dict__.setdefault('src',[]).append((fn,ln,f.f_code,f.f_lasti))
    if PLANT=='over': d=list(dict(d).items())
    else:
        F,L,K,c=PLANT.split(':')
        if fn==F and ln==int(L) and len(d)>int(K): d[int(K)]=(d[int(K)][0],d[int(K)][1]*float(c))
    return _old(s,d,l,u)
def on(): mass.H.row=bad if PLANT else row
def text(k,_c={}):
    if k not in _c:
        fn,ln,co,li=k; p=list(co.co_positions())[li//2]; L=linecache.getline(co.co_filename,ln); _c[k]='%s:%d %s'%(fn,ln,(L.encode()[p[2]:p[3]].decode(errors='ignore') if p[2] is not None and p[1]==p[0] else L.strip())[:150])
    return _c[k]
class Stat:
    def __init__(s): s.D={}
    def add(s,m,x,plan='',n=None):
        """activities of the rows of collector m at the point x (all columns); returns the largest violation"""
        st=np.array(m.st); v=np.array(m.v)*x[np.array(m.ix)]; c=np.concatenate([[0.],np.cumsum(v)]); a=c[st[1:]]-c[st[:-1]]; ab=np.concatenate([[0.],np.cumsum(abs(v))]); w=ab[st[1:]]-ab[st[:-1]]; lo=np.array(m.rl); hi=np.array(m.ru); e=np.maximum(lo-a,a-hi); worst=0.
        for r,k in enumerate(m.src[:len(lo)]):
            t=text(k); q=s.D.setdefault(t,[0,0,0,-1e30,'']); q[0]+=1; q[1]+=w[r]>1e-9; q[2]+=e[r]>-1e-3
            if e[r]>q[3]: q[3]=float(e[r]); q[4]=plan
            worst=max(worst,float(e[r]))
        return worst
    def report(s,out=print):
        for t,q in sorted(s.D.items()): out('  rows %7d nonzero %7d tight %7d worst %+.1e  %s'%(q[0],q[1],q[2],q[3],t))
