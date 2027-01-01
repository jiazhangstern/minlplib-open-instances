"""own reader and evaluator of the original .nl file (shares no code with the other programs of this folder except the own_* tests)"""
import re,numpy as np
class NL:
    def __init__(s,fn):
        L=[l.split('#')[0].strip() for l in open(fn)]; s.n,s.m=map(int,L[1].split()[:2]); s.C={}; s.J={}; s.G=[]; i=10
        while i<len(L):
            l=L[i]
            if not l: i+=1; continue
            k=l[0]
            if k in 'CO':
                c=int(l[1:].split()[0]); s.pos=i+1; e=s.ex(L); i=s.pos
                if k=='C': s.C[c]=e
                else: s.obj=e; s.maxi=l.split()[1]=='1'
            elif k=='x': i+=1+int(l[1:])
            elif k=='r': s.R=[L[i+1+j].split() for j in range(s.m)]; i+=1+s.m
            elif k=='b': s.B=[L[i+1+j].split() for j in range(s.n)]; i+=1+s.n
            elif k=='k': i+=1+int(l[1:])
            elif k in 'JG':
                c,q=map(int,l[1:].split()); T=[(int(a),float(b)) for a,b in (L[i+1+j].split() for j in range(q))]; i+=1+q
                if k=='J': s.J[c]=T
                else: s.G=T
            else: raise ValueError(l)
        s.lo=np.full(s.n,-np.inf); s.hi=np.full(s.n,np.inf)
        for j,b in enumerate(s.B): s.lo[j],s.hi[j]=s.rng(b)
        s.rl=np.empty(s.m); s.ru=np.empty(s.m)
        for j,b in enumerate(s.R): s.rl[j],s.ru[j]=s.rng(b)
    @staticmethod
    def rng(b):
        v=[float(q) for q in b[1:]]; k=b[0]; I=np.inf
        return (v[0],v[1]) if k=='0' else (-I,v[0]) if k=='1' else (v[0],I) if k=='2' else (-I,I) if k=='3' else (v[0],v[0])
    def ex(s,L):
        """expression -> polynomial {tuple of variables: coefficient}"""
        t=L[s.pos]; s.pos+=1
        if t[0]=='n': return {():float(t[1:])}
        if t[0]=='v': return {(int(t[1:]),):1.}
        o=int(t[1:])
        if o==54: q=int(L[s.pos]); s.pos+=1; A=[s.ex(L) for _ in range(q)]; return s.add(A)
        if o==0: return s.add([s.ex(L),s.ex(L)])
        if o==1: a=s.ex(L); b=s.ex(L); return s.add([a,{k:-v for k,v in b.items()}])
        if o==16: return {k:-v for k,v in s.ex(L).items()}
        if o==2:
            a=s.ex(L); b=s.ex(L); r={}
            for k,v in a.items():
                for k2,v2 in b.items(): q=tuple(sorted(k+k2)); r[q]=r.get(q,0.)+v*v2
            return r
        raise ValueError('operator %d'%o)
    @staticmethod
    def add(A):
        r={}
        for a in A:
            for k,v in a.items(): r[k]=r.get(k,0.)+v
        return r
    def row(s,c):
        r=dict(s.C.get(c,{})); 
        for j,v in s.J.get(c,[]): r[(j,)]=r.get((j,),0.)+v
        return {k:v for k,v in r.items() if v}
    def val(s,p,x): return sum(v*np.prod([x[j] for j in k]) if k else v for k,v in p.items())
    def viol(s,x):
        w=max(0,np.max(s.lo-x),np.max(x-s.hi)); 
        for c in range(s.m): a=s.val(s.row(c),x); w=max(w,s.rl[c]-a,a-s.ru[c])
        return w
    def objective(s,x): return s.val(s.obj,x)+sum(v*x[j] for j,v in s.G)
