"""source amounts for cases with three sources and two qualities: (amount, quality-1 amount, quality-2 amount) of a content or transfer determines the amounts of the three sources (3x3 system), which are >= 0.
add(m,cm): one row per source for every tank content and every transfer out of a tank, widened by TH; plus, for mc=True, McCormick rows of the proportional outflow for every source: share of the source in the outflow = share in the content"""
import sys; sys.path[:0]=['work','.']
from cls import *
TH=1e-5
def inverse(cm):
    Q=quals(cm); assert len(cm.S)==3 and len(Q)==2; M=np.array([[1.]*3]+[[v-min(qs) for v in qs] for qs,U in Q]); return np.linalg.inv(M)      # source amounts = inverse * (amount, QI of quality 1, QI of quality 2)
def tanks(cm):
    """tanks whose source rows are asked for: key (9,b) of cm.VV with 1 (amounts >= 0) or 2 (and McCormick rows)"""
    return {b:int(max(v)) for (q,b),v in getattr(cm,'VV',{}).items() if q==9 and v}
def add(m,cm,mc=False,only=None):
    V=inverse(cm); n=0; mc_=mc
    for (b,t),v in m.I_.items() if hasattr(m,'I_') else m.inv.items():
        if only is not None and b not in only: continue
        for s in range(3): m.row([(v,V[s,0])]+[(m.QI[q][b,t],V[s,1+q]) for q in range(2)],-TH,inf); n+=1
    for i in m.Qf[0]:
        if only is not None:
            if cm.arcs[i][1] not in only: continue
            mc=only[cm.arcs[i][1]]>1
        for s in range(3): m.row([(m.f[i],V[s,0])]+[(m.Qf[q][i],V[s,1+q]) for q in range(2)],-TH,inf); n+=1
        if mc:
            a=cm.arcs[i]; b,t=a[1],a[3]; cp=cm.cap[b,t-1]; F=min(a[6],cp); R=F/cp; L=lambda s,f,Q:[(f,V[s,0])]+[(Q[q],V[s,1+q]) for q in range(2)]
            for s in range(3):          # x_s = p*f, A_s = p*I, 0<=p<=1, e = f/I >= f/cp ... : x_s >= R*A_s - (F-f)   and   (f-x_s) >= R*(I-A_s) - (F-f)
                x=L(s,m.f[i],[m.Qf[q][i] for q in range(2)]); A=L(s,m.inv[b,t-1],[m.QI[q][b,t-1] for q in range(2)])
                m.row(x+[(m.f[i],-1.)]+[(j,-R*c) for j,c in A],-F-TH,inf)
                m.row([(j,-c) for j,c in x]+[(m.inv[b,t-1],-R)]+[(j,R*c) for j,c in A],-F-TH,inf); n+=2
    return n
