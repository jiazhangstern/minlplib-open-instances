"""python pq/two/nanchk.py cert/A.npz [boxes/*.json] : no pole and no undefined number is hidden in the bounds of disc().  Python's max(x,nan) returns x, so this is checked separately: (1) for the table, (2) for the small circles near tau=1, around every box centre in the given files (centres of all proved boxes with tau>.95, all five radii)."""
import sys,json; sys.path[:0]=['pq','pq/two']; from boxw import *
def ok(t0,rho,arcs,h):
    rad=2*np.sin(np.pi/(2*arcs))*rho*(1+1e-9)+1e-15
    for k in range(arcs//2+1):
        a=np.pi*2*k/arcs; z=acb(arb(t0+rho*np.cos(a),rad),arb(rho*np.sin(a),rad)); p=1-z; A=p+z*T1;B=p*T1+z*(T1*T1/2);C=p+z*T2;E=p*T2+z*(T2*T2/2)
        if (A*E-B*C).contains(0): return False
        R,al,be,ga,ov,oU=scalars(z,h,acb(1))
        if not all(np.isfinite(up(x)) for x in [R,*al,*be,*[x for w in ga for x in w],*ov.values(),*[x for w in oU.values() for x in w]]): return False
    return True
if __name__=='__main__':
    b=Box(sys.argv[1],8); tot=bad=big=0
    for i in range(129):
        for rho in RHOS:
            v=b.tab[str(i)][str(rho)]
            if v is None: continue
            tot+=1; bad+=(not ok(i/128,rho,1536 if rho>.15 else 768,b.h)) or any(x!=x for x in v); big+=any(x==inf for x in v)      # inf: overflow, such a circle is never chosen
    print('table entries',tot,'bad',bad,'infinite (never used)',big,flush=True)
    T={x[0] for f in sys.argv[2:] for q in json.load(open(f))['R'] for x in q['rec'] if x[0]>.95}; bad=0
    for t in T: bad+=not all(ok(t,rh,512,b.h) for rh in (.004,.002,.001,.0005,.00025))
    print('centres above .95:',len(T),'with a bad small circle:',bad)
