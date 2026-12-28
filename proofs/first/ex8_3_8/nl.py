"""Minimal AMPL .nl (text) reader: expression DAG, evaluation, exact quadratic extraction."""
from common import *
import math
from fractions import Fraction
UN={13:'floor',14:'ceil',15:'abs',16:'neg',37:'tanh',38:'tan',39:'sqrt',40:'sinh',41:'sin',42:'log10',43:'log',44:'exp',45:'cosh',46:'cos',49:'atan',51:'asin',53:'acos'}
BI={0:'+',1:'-',2:'*',3:'/',4:'mod',5:'^',48:'atan2',76:'^',77:'sq',78:'^'}
class NLP: pass
def _bin2text(raw):
    import struct
    p=0; H=[]
    for _ in range(10): q=raw.index(b'\n',p); H.append(raw[p:q].decode('latin-1')); p=q+1
    n,m=int(H[1].split()[0]),int(H[1].split()[1]); out=H
    I=struct.Struct('<i'); D=struct.Struct('<d'); S=struct.Struct('<h')
    def i4():
        nonlocal p; v=I.unpack_from(raw,p)[0]; p+=4; return v
    def f8():
        nonlocal p; v=D.unpack_from(raw,p)[0]; p+=8; return v
    def ex():
        nonlocal p; todo=1
        while todo:
            c=chr(raw[p]); p+=1; todo-=1
            if c=='n': out.append('n%r'%f8())
            elif c=='s': out.append('n%d'%S.unpack_from(raw,p)[0]); p+=2
            elif c=='l': out.append('n%d'%i4())
            elif c=='v': out.append('v%d'%i4())
            elif c=='o':
                o=i4(); out.append('o%d'%o)
                if o in (54,11,12): k=i4(); out.append(str(k)); todo+=k
                elif o in UN or o==77: todo+=1
                elif o in BI: todo+=2
                else: raise ValueError('bop %d'%o)
            else: raise ValueError(('bexpr',c,p))
    def bd(k):
        nonlocal p
        for _ in range(k):
            t=chr(raw[p]); p+=1
            out.append(t+''.join(' %r'%f8() for _ in range({'0':2,'1':1,'2':1,'3':0,'4':1}[t])))
    while p<len(raw):
        c=chr(raw[p]); p+=1
        if c=='C': out.append('C%d'%i4()); ex()
        elif c=='O': a=i4(); out.append('O%d %d'%(a,i4())); ex()
        elif c=='V':
            a,b,d=i4(),i4(),i4(); out.append('V%d %d %d'%(a,b,d))
            for _ in range(b): j=i4(); out.append('%d %r'%(j,f8()))
            ex()
        elif c in 'JG':
            a,b=i4(),i4(); out.append('%s%d %d'%(c,a,b))
            for _ in range(b): j=i4(); out.append('%d %r'%(j,f8()))
        elif c=='b': out.append('b'); bd(n)
        elif c=='r': out.append('r'); bd(m)
        elif c in 'xd':
            a=i4(); out.append('%s%d'%(c,a))
            for _ in range(a): j=i4(); out.append('%d %r'%(j,f8()))
        elif c=='k': a=i4(); out.append('k%d'%a); out.extend(str(i4()) for _ in range(a))
        else: raise ValueError(('bseg',c,p))
    return out
def read(name, path=None):
    raw=open(path or NL+name+'.nl','rb').read()
    L=[l.split('#')[0].strip() for l in (_bin2text(raw) if raw[:1]==b'b' else raw.decode('latin-1').split('\n'))]
    h=[list(map(int,l.split())) for l in L[1:10]]
    P=NLP(); P.name=name; P.n,P.m,no=h[0][0],h[0][1],h[0][2]
    nlvc,nlvo,nlvb=h[3][:3]; nbv,niv,nlvbi,nlvci,nlvoi=h[5][:5]
    ncexp=sum(h[8]) if len(h)>8 else 0
    P.ce=[None]*ncexp; P.con=[None]*P.m; P.obj=None; P.J=[{} for _ in range(P.m)]; P.g={}; P.sense='min'
    P.x0=[None]*P.n; P.lb=[-math.inf]*P.n; P.ub=[math.inf]*P.n; P.cl=[-math.inf]*P.m; P.cu=[math.inf]*P.m
    i=[10]; suf=[]
    num=lambda s: float(s)
    def expr():
        # iterative-safe recursion via explicit parse (depth rarely large except sums)
        t=L[i[0]]; i[0]+=1; c=t[0]
        if c=='n': return ('n',t[1:])
        if c=='s' or c=='l': return ('n',t[1:])
        if c=='v': return ('v',int(t[1:].split()[0]))
        o=int(t[1:])
        if o==54:
            k=int(L[i[0]]); i[0]+=1; return ('+',)+tuple(expr() for _ in range(k))
        if o in (11,12):
            k=int(L[i[0]]); i[0]+=1; return ('min' if o==11 else 'max',)+tuple(expr() for _ in range(k))
        if o in UN: return (UN[o],expr())
        if o==77: return ('^',expr(),('n','2'))
        if o in BI: a=expr(); b=expr(); return (BI[o],a,b)
        raise ValueError('op %d'%o)
    def bnd(k,lo,hi):
        for j in range(k):
            s=L[i[0]].split(); i[0]+=1; t=s[0]
            if t=='0': lo[j],hi[j]=num(s[1]),num(s[2])
            elif t=='1': hi[j]=num(s[1])
            elif t=='2': lo[j]=num(s[1])
            elif t=='4': lo[j]=hi[j]=num(s[1])
    while i[0]<len(L):
        t=L[i[0]]; i[0]+=1
        if not t: continue
        c=t[0]
        if c=='C': P.con[int(t[1:])]=expr()
        elif c=='O':
            a=t[1:].split(); P.sense='max' if a[1]=='1' else 'min'; P.obj=expr()
        elif c=='V':
            a=list(map(int,t[1:].split())); lin={}
            for _ in range(a[1]): s=L[i[0]].split(); i[0]+=1; lin[int(s[0])]=s[1]
            e=expr(); P.ce[a[0]-P.n]=('+',e)+tuple(('*',('n',v),('v',k)) for k,v in lin.items())
        elif c in 'JG':
            a=list(map(int,t[1:].split())); D=P.J[a[0]] if c=='J' else P.g
            for _ in range(a[1]): s=L[i[0]].split(); i[0]+=1; D[int(s[0])]=num(s[1])
        elif c=='b': bnd(P.n,P.lb,P.ub)
        elif c=='r': bnd(P.m,P.cl,P.cu)
        elif c=='x':
            for _ in range(int(t[1:].split()[0])): s=L[i[0]].split(); i[0]+=1; P.x0[int(s[0])]=num(s[1])
        elif c=='k': i[0]+=int(t[1:])
        elif c=='S':
            a=t[1:].split(); suf.append((int(a[0])&3,a[2],{int(l.split()[0]):float(l.split()[1]) for l in L[i[0]:i[0]+int(a[1])]})); i[0]+=int(a[1])
        elif c=='d': i[0]+=int(t[1:])
        else: raise ValueError(t)
    # special ordered sets come as suffixes: sosno > 0 means SOS1, < 0 SOS2; ref gives the order. Any other suffix must be looked at, not skipped
    P.sos=[]; no_={}; rf_={}
    for kind,nme,v in suf:
        if kind==0 and nme=='sosno': no_=v
        elif kind==0 and nme=='ref': rf_=v
        else: raise ValueError('%s: suffix %s not handled'%(name,nme))
    for q in sorted(set(no_.values())): P.sos.append((1 if q>0 else 2,sorted((j for j in no_ if no_[j]==q),key=lambda j:rf_.get(j,j))))
    # discrete vars per NL ordering
    n1=max(nlvc,nlvo); D=set()
    D|=set(range(nlvb-nlvbi,nlvb)); D|=set(range(nlvc-nlvci,nlvc)); D|=set(range(nlvo-nlvoi,nlvo)) if nlvo>nlvc else set()
    D|=set(range(P.n-nbv-niv,P.n)); P.int=sorted(D)
    f=(path or NL+name+'.nl')[:-3]
    P.vn=[s.strip() for s in open(f+'.col')] if os.path.exists(f+'.col') else ['x%d'%k for k in range(P.n)]
    P.cn=[s.strip() for s in open(f+'.row')] if os.path.exists(f+'.row') else ['e%d'%k for k in range(P.m)]
    return P
F1={'neg':lambda a:-a,'sqrt':math.sqrt,'sin':math.sin,'cos':math.cos,'log':math.log,'exp':math.exp,'abs':abs,'tanh':math.tanh,'tan':math.tan,'log10':math.log10,'atan':math.atan}
def ev(e,x,P):
    o=e[0]
    if o=='n': return float(e[1])
    if o=='v': return x[e[1]] if e[1]<P.n else ev(P.ce[e[1]-P.n],x,P)
    if o=='+': return math.fsum(ev(a,x,P) for a in e[1:])
    a=[ev(b,x,P) for b in e[1:]]
    if o=='-': return a[0]-a[1]
    if o=='*': return a[0]*a[1]
    if o=='/': return a[0]/a[1]
    if o=='^': return a[0]**a[1] if a[1]!=int(a[1]) else a[0]**int(a[1])
    if o=='min': return min(a)
    if o=='max': return max(a)
    return F1[o](a[0])
def objective(P,x): return (ev(P.obj,x,P) if P.obj else 0)+math.fsum(c*x[j] for j,c in P.g.items())
def activity(P,k,x): return (ev(P.con[k],x,P) if P.con[k] else 0)+math.fsum(c*x[j] for j,c in P.J[k].items())
def violation(P,x):
    v=0
    for k in range(P.m):
        a=activity(P,k,x); v=max(v,P.cl[k]-a,a-P.cu[k])
    for j in range(P.n): v=max(v,P.lb[j]-x[j],x[j]-P.ub[j])
    for j in P.int: v=max(v,abs(x[j]-round(x[j])))
    for t,S in P.sos:                                                          # all but one (or two neighbours) must be zero
        a=[abs(x[j]) for j in S]; w=[max([0.]+a[:k]+a[k+t:]) for k in range(max(1,len(a)-t+1))]; v=max(v,min(w))
    return v
def poly(e,P,cap=200000):
    """polynomial as {sorted tuple of var idx: float}; None if not polynomial"""
    o=e[0]
    if o=='n': c=float(e[1]); return {():c} if c else {}
    if o=='v': return {(e[1],):1.0} if e[1]<P.n else poly(P.ce[e[1]-P.n],P)
    def add(a,b,s=1.0):
        for k,v in b.items(): a[k]=a.get(k,0)+s*v
        return a
    def mul(a,b):
        r={}
        for k,v in a.items():
            for l,w in b.items(): t=tuple(sorted(k+l)); r[t]=r.get(t,0)+v*w
        return r
    if o=='+':
        r={}
        for a in e[1:]:
            p=poly(a,P)
            if p is None: return None
            add(r,p)
        return r
    if o=='neg': p=poly(e[1],P); return None if p is None else {k:-v for k,v in p.items()}
    if o in '-*/^':
        a=poly(e[1],P); b=poly(e[2],P)
        if a is None or b is None: return None
        if o=='-': return add(dict(a),b,-1.0)
        if o=='*': return mul(a,b)
        if o=='/':
            return {k:v/b[()] for k,v in a.items()} if set(b)=={()} else None
        if set(b)<= {()}:
            q=b.get((),0)
            if q==int(q) and q>=0:
                r={():1.0}
                for _ in range(int(q)): r=mul(r,a)
                return r
    return None
def full_poly(P,k=None):
    e=P.obj if k is None else P.con[k]; lin=P.g if k is None else P.J[k]
    p=poly(e,P) if e else {}
    if p is None: return None
    p=dict(p)
    for j,c in lin.items(): p[(j,)]=p.get((j,),0)+c
    return {t:c for t,c in p.items() if c!=0}
def readsol(name,p=None):
    import glob
    out={}
    for f in sorted(glob.glob(SOL+name+'.p*.sol')):
        d={}
        for l in open(f):
            s=l.split()
            if len(s)>=2 and not l.startswith(('#','=','objective','solution')):
                try: d[s[0]]=float(s[1])
                except: pass
        out[os.path.basename(f)]=d
    return out
def solx(P,d): return [d.get(v,0.0) for v in P.vn]
import sys; sys.setrecursionlimit(100000)
if __name__=='__main__':
    for n in sys.argv[1:]:
        P=read(n); print(n,P.n,P.m,P.sense,'int',len(P.int))
        for f,d in readsol(n).items():
            x=solx(P,d); print('  ',f,objective(P,x),'viol',violation(P,x),'missing',sum(v not in d for v in P.vn))
