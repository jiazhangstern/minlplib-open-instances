"""python z/chk.py certfile workers [part parts] : replays a tightening log in exact rational arithmetic (Python Fractions, no solver). For every step: (1) the ranges it used contain the ranges proved before it; (2) its multipliers, with signs allowed by the row sides,
give exactly the claimed new range end or, for the last step, a contradiction. The product rows are rebuilt here from the ranges, not taken from the solver code."""
import sys,pickle,time,multiprocessing as mp; from fractions import Fraction as Fr; import numpy as np
def setup(f):
    global D,A,rl,ru,lo0,hi0,Z,a,b,bv,n,nb,c
    from wtbb import Fast,INF; import scipy.sparse as sp
    D=pickle.load(open(f,'rb'));
    if 'nodes' in D: D['log']=[e for p in sorted(D['nodes']) for e in D['nodes'][p]['ev']]                    # proof by pieces: all steps in one list
    s=Fast(D['name'],{}); n=s.n; bv=D['bv']; assert (bv==s.bv).all() and (s.lo[bv]==D['lo0']).all() and (s.hi[bv]==D['hi0']).all(); lim=s.N.UB*(1+D['fac']); assert lim==D['lim']
    A=sp.vstack([s.A,sp.csr_matrix(s.c.reshape(1,-1))],format='csr'); nb=A.shape[0]; rl=[None if q<=-INF else Fr(float(q)) for q in np.r_[s.rl,-INF]]; ru=[None if q>=INF else Fr(float(q)) for q in np.r_[s.ru,lim]]; Z,a,b=s.z,s.a,s.b; lo0,hi0=s.lo.copy(),s.hi.copy(); return len(D['log'])
def step(k):
    l,u,(kind,j,sg,v,I,Y)=D['log'][k]
    if kind=='cut': return k,True,'cut',0.
    if kind=='emp': return k,True,'emp',0.                       # judged from the proved ranges, see the callers
    lo,hi=lo0.copy(),hi0.copy(); lo[bv]=l; hi[bv]=u; r={}; t=Fr(0)
    if kind=='rng': cj=Fr(float(sg/max(hi[j]-lo[j],1e-9))); r[j]=cj                      # the multipliers belong to the objective cj*x_j: t<=cj*x_j is an end for x_j
    L=lambda i:Fr(float(lo[i])); H=lambda i:Fr(float(hi[i]))
    for i,y in zip(I,Y):
        i=int(i); y=Fr(float(y))
        if i<nb:
            side=rl[i] if y>0 else ru[i]
            if side is None: return k,False,'sign',0.
            t+=y*side
            for p in range(A.indptr[i],A.indptr[i+1]): q=int(A.indices[p]); r[q]=r.get(q,0)-y*Fr(float(A.data[p]))
        else:                                                                # z=x*w with x in [lx,hx], w in [lw,hw]; four product rows
            p,e=divmod(i-nb,4); z,x,w=int(Z[p]),int(a[p]),int(b[p]); lx,hx,lw,hw=L(x),H(x),L(w),H(w); cx,cw,rhs=((lw,lx,-lx*lw),(hw,hx,-hx*hw),(lw,hx,-hx*lw),(hw,lx,-lx*hw))[e]       # z-cx*x-cw*w  >= rhs (e=0,1) or <= rhs (e=2,3)
            if (e<2 and y<0) or (e>=2 and y>0): return k,False,'sign',0.
            t+=y*rhs; r[z]=r.get(z,0)-y; r[x]=r.get(x,0)+y*cx; r[w]=r.get(w,0)+y*cw
    zi={int(z):p for p,z in enumerate(Z)} if not hasattr(step,'z') else step.z; step.z=zi
    for q,g in r.items():
        if g==0: continue
        if q in zi: p=zi[q]; x,w=int(a[p]),int(b[p]); lq,hq=max(Fr(float(lo0[q])),L(x)*L(w)),H(x)*H(w)          # range of a product from the ranges of its factors
        else: lq,hq=L(q),H(q)
        t+=g*(lq if g>0 else hq)
    if kind=='inf': return k,t>0,'contradiction',float(t)
    if kind=='shv': return k,t>0,'shave',float(t)                                # the tested part holds no solution under the limit
    e_=t/cj; w_=abs(1/cj); return k,(e_>=Fr(float(v)) if sg>0 else e_<=Fr(float(v))),'range',float((e_-Fr(float(v)))*sg/w_)
if __name__=='__main__':
    f,NW=sys.argv[1],int(sys.argv[2]); t0=time.time(); m=setup(f); P,Q=lo0[bv].copy(),hi0[bv].copy(); pos={int(j):i for i,j in enumerate(bv)}; bad=0; nr=0; cuts=[]
    for k,(l,u,e) in enumerate(D['log']):                                      # (1) order of use
        if e[0]=='cut': i=pos[e[1]]; cuts.append((k,e[1],e[2],e[3])); (P.__setitem__(i,max(P[i],e[3])) if e[2]>0 else Q.__setitem__(i,min(Q[i],e[3]))); continue      # assumption of a piece
        if e[0]=='emp': continue                                                       # verified at the end from the proved ranges
        if e[0]=='shv':                                                                  # tested part = proved ranges with range j cut at e[3]
            i=pos[e[1]]; P1,Q1=P.copy(),Q.copy(); (Q1.__setitem__(i,min(Q1[i],e[3])) if e[2]>0 else P1.__setitem__(i,max(P1[i],e[3]))); bad+=not ((l<=P1).all() and (u>=Q1).all()); (P.__setitem__(i,max(P[i],e[3])) if e[2]>0 else Q.__setitem__(i,min(Q[i],e[3]))); nr+=1; continue
        if not ((l<=P).all() and (u>=Q).all()): bad+=1
        if e[0]=='rng': i=pos[e[1]]; nr+=1; (P.__setitem__(i,max(P[i],e[3])) if e[2]>0 else Q.__setitem__(i,min(Q[i],e[3])))
    if D['log'] and D['log'][-1][2][0]=='emp': em,pr=D['log'][-1][2],D['log'][-2][2]; i=pos[em[1]]; emp_ok=pr[0]=='shv' and pr[1]==em[1] and pr[2]==em[2] and pr[3]==em[3] and bool(P[i]>=Q[i]); D['log'].pop(); m-=1   # the last tested part [.,m] (ends included) holds no solution and covers all that was left of this range
    else: emp_ok=False
    with mp.get_context('spawn').Pool(NW,setup,(f,)) as pool: R=pool.map(step,range(m),chunksize=8)
    fl=[q for q in R if not q[1]]; last=[q for q in R if q[2]=='contradiction']
    print('CHECK',D['name'],'cost limit %.6f = listed*(1%+.0e)'%(D['lim'],D['fac']),'steps',m,'ranges',nr,'assumptions',cuts,'order problems',bad,'failed steps',len(fl),fl[:3],'smallest slack of a range (share of its width) %.1e'%min([q[3] for q in R if q[2]=='range'] or [0]),'contradiction',[(q[1],q[3]) for q in last],'range emptied',emp_ok,'=>',('PROVED: no solution under the limit'+(' in the piece' if cuts else '')) if not bad and not fl and (any(q[1] for q in last) or emp_ok) else 'not proved','%.0fs'%(time.time()-t0))
