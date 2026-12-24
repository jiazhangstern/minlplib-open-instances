"""ann_cumene_tanh = explicit function of 5 inputs.  Generates C: interval value + interval gradient (forward mode) of every model variable on a box, mean-value tightening, all variable bounds and the one inequality checked."""
import sys,subprocess; from show import *; from wno import rowvars
P=read('ann_cumene_tanh'); X=min([solx(P,z) for z in readsol('ann_cumene_tanh').values()],key=lambda x:objective(P,x)); vn=P.vn; id_={v:j for j,v in enumerate(vn)}; IN=[id_[v] for v in ('x723','x724','x725','x726','x727')]; UB=objective(P,X)
known=set(IN); R=[rowvars(P,k) for k in range(P.m)]; done=set(); order=[]; ch=True
while ch:
    ch=False
    for k in range(P.m):
        if k in done or P.cl[k]!=P.cu[k]: continue
        u=R[k]-known
        if len(u)==1: j=u.pop(); known.add(j); order.append((k,j)); done.add(k); ch=True
        assert u or k in done
left=[k for k in range(P.m) if k not in done]; assert len(left)==1 and len(R[left[0]])==1; q=next(iter(R[left[0]])); c=float(P.J[left[0]][q]); lo_,up_=sorted((P.cl[left[0]]/c,P.cu[left[0]]/c)); lb=list(map(float,P.lb)); ub=list(map(float,P.ub)); lb[q]=max(lb[q],lo_); ub[q]=min(ub[q],up_); ob=[j for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c]; assert len(ob)==1 and vn[ob[0]]=='objvar'; ob=ob[0]
def has(t,j): return t==('v',j) or any(isinstance(b,tuple) and has(b,j) for b in t[1:])
L=[];cnt=[0]
def tmp(): cnt[0]+=1; return 't%d'%cnt[0]
def gen(t):
    """emit code for expression t (no unknown inside), return name of an I struct"""
    o=t[0]
    if o=='v': return 'v[%d]'%t[1]
    r=tmp()
    if o=='n': L.append('I %s; cst(&%s,%r);'%(r,r,float(t[1]))); return r
    a=[gen(b) for b in t[1:]]
    if o=='+':
        L.append('I %s=%s;'%(r,a[0])); [L.append('acc(&%s,&%s,1.0);'%(r,b)) for b in a[1:]]
    elif o=='-': L.append('I %s=%s; acc(&%s,&%s,-1.0);'%(r,a[0],r,a[1]))
    elif o=='neg': L.append('I %s; cst(&%s,0.0); acc(&%s,&%s,-1.0);'%(r,r,r,a[0]))
    elif o=='*': L.append('I %s; mul(&%s,&%s,&%s);'%(r,r,a[0],a[1]))
    elif o=='tanh': L.append('I %s; th(&%s,&%s);'%(r,r,a[0]))
    else: raise ValueError(o)
    return r
def split(t,j):
    """t = A*x_j + B with A,B expressions free of x_j (A None if absent)"""
    if not has(t,j): return None,t
    o=t[0]
    if t==('v',j): return ('n','1'),None
    if o=='+' or o=='-':
        A=[];B=[]
        for i,b in enumerate(t[1:]):
            x,y=split(b,j); sg=(o=='-' and i==1); A+=[('neg',x) if sg else x] if x is not None else []; B+=[('neg',y) if sg else y] if y is not None else []
        return (A[0] if len(A)==1 else ('+',*A)),(None if not B else B[0] if len(B)==1 else ('+',*B))
    if o=='neg': x,y=split(t[1],j); return ('neg',x),(None if y is None else ('neg',y))
    if o=='*':
        i=1 if has(t[1],j) else 2; assert not has(t[3-i],j); x,y=split(t[i],j); return ('*',x,t[3-i]),(None if y is None else ('*',y,t[3-i]))
    raise ValueError(o)
for k,j in order:
    con=P.con[k] if P.con[k] and P.con[k]!=('n','0') and not(P.con[k][0]=='n' and float(P.con[k][1])==0) else None; lin={i:float(c) for i,c in P.J[k].items() if c}; r=tmp(); L.append('I %s; cst(&%s,%r);'%(r,r,float(P.cl[k])))          # rhs - other terms
    A,B=split(con,j) if con else (None,None)
    if B is not None: L.append('acc(&%s,&%s,-1.0);'%(r,gen(B)))
    for i,cc in lin.items():
        if i!=j: L.append('acc(&%s,&v[%d],%r);'%(r,i,-cc))
    if A is None: L.append('scl(&v[%d],&%s,%r);'%(j,r,1/lin[j]))
    else:
        assert not lin.get(j); L.append('if(!dv(&v[%d],&%s,&%s)) return 2;'%(j,r,gen(A)))
    L.append('if(!fin(&v[%d],%r,%r,dx)) return 0;'%(j,lb[j] if lb[j]>-1e19 else -1e300,ub[j] if ub[j]<1e19 else 1e300))
body='\n'.join(L).replace(' inf',' 1e300')

import numpy as np
# multipliers of the bounds active at the listed point: least-squares KKT on the 5 inputs (derivatives by the generated code are checked against these later)
def ev(x):
    v=[None]*P.n
    for j,a in zip(IN,x): v[j]=float(a)
    for k,j in order:
        def val(t):
            o=t[0]
            if o=='n': return float(t[1])
            if o=='v': return v[t[1]]
            a=[val(b) for b in t[1:]]; return sum(a) if o=='+' else a[0]-a[1] if o=='-' else -a[0] if o=='neg' else a[0]*a[1] if o=='*' else np.tanh(a[0])
        con=P.con[k]; lin={i:float(c) for i,c in P.J[k].items() if c}; A,B=split(con,j) if con else (None,None); r=float(P.cl[k])-(val(B) if B is not None else 0)-sum(c*v[i] for i,c in lin.items() if i!=j); v[j]=r/(lin.get(j,0)+(val(A) if A is not None else 0))
    return np.array(v)
x0=np.array([X[j] for j in IN]); v0=ev(x0); W=np.array([ub[j]-lb[j] for j in IN]); JJ=np.array([(ev(x0+1e-5*W*e)-ev(x0-1e-5*W*e))/2e-5 for e in np.eye(5)]).T     # d v / d (scaled input)
act=[(j,1) for j in range(P.n) if lb[j]>-1e19 and v0[j]-lb[j]<1e-6*(1+abs(lb[j]))]+[(j,-1) for j in range(P.n) if ub[j]<1e19 and ub[j]-v0[j]<1e-6*(1+abs(ub[j]))]; tz={j for k,j in order if P.con[k] and 'tanh' in str(P.con[k])}; act=[(j,sg) for j,sg in act if abs(JJ[j]).max()>1e-6 and j not in tz]      # a saturated tanh is not a real constraint
from scipy.optimize import nnls
G=np.array([sg*JJ[j] for j,sg in act]).T.reshape(5,-1); mu,res=nnls(G,JJ[ob]) if act else (np.zeros(0),np.linalg.norm(JJ[ob])); print('active',[(vn[j],sg,float(m)) for (j,sg),m in zip(act,mu)],'gradient of f (scaled)',np.round(JJ[ob],3),'KKT residual %.2e'%res)
MU=[(j,float(sg*m),lb[j] if sg>0 else ub[j]) for (j,sg),m in zip(act,mu) if m>1e-9]
C='''#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#define D 5
#define H2 15
#define E 1e-13
typedef struct {double l,h,c; double g[D],a[D],b[D],p[H2],q[H2];} I;   /* range, centre value, centre gradient, gradient range [a,b], Hessian range [p,q] */
static inline void cst(I*r,double x){memset(r,0,sizeof(I));r->l=r->h=r->c=x;}
static inline void acc(I*r,const I*x,double k){ r->c+=k*x->c; for(int i=0;i<D;i++) r->g[i]+=k*x->g[i]; if(k>=0){r->l+=k*x->l;r->h+=k*x->h;for(int i=0;i<D;i++){r->a[i]+=k*x->a[i];r->b[i]+=k*x->b[i];}for(int i=0;i<H2;i++){r->p[i]+=k*x->p[i];r->q[i]+=k*x->q[i];}} else {r->l+=k*x->h;r->h+=k*x->l;for(int i=0;i<D;i++){r->a[i]+=k*x->b[i];r->b[i]+=k*x->a[i];}for(int i=0;i<H2;i++){r->p[i]+=k*x->q[i];r->q[i]+=k*x->p[i];}} }
static inline void scl(I*r,const I*x,double k){I z;cst(&z,0);acc(&z,x,k);*r=z;}
#define mn(x,y) ((x)<(y)?(x):(y))
#define mx(x,y) ((x)>(y)?(x):(y))
static inline void im(double a,double b,double c,double d,double*l,double*h){double p=a*c,q=a*d,r=b*c,s=b*d; double u=mn(p,q),v=mn(r,s),w=mx(p,q),z=mx(r,s); *l=mn(u,v); *h=mx(w,z);}
static inline void mul(I*r,const I*x,const I*y){I z; z.c=x->c*y->c; im(x->l,x->h,y->l,y->h,&z.l,&z.h); double p,q,s,t; int n=0;
 for(int i=0;i<D;i++){z.g[i]=x->g[i]*y->c+y->g[i]*x->c; im(x->a[i],x->b[i],y->l,y->h,&p,&q); im(y->a[i],y->b[i],x->l,x->h,&s,&t); z.a[i]=p+s;z.b[i]=q+t;}
 for(int i=0;i<D;i++) for(int j=i;j<D;j++,n++){ double L,U; im(x->p[n],x->q[n],y->l,y->h,&L,&U); im(y->p[n],y->q[n],x->l,x->h,&p,&q); L+=p;U+=q; im(x->a[i],x->b[i],y->a[j],y->b[j],&p,&q); L+=p;U+=q; im(x->a[j],x->b[j],y->a[i],y->b[i],&p,&q); z.p[n]=L+p;z.q[n]=U+q;} *r=z;}
/* z=f(x): f1,f2 ranges of f',f''; centre derivative d */
static inline void comp(I*z,const I*x,double d,double l1,double h1,double l2,double h2){ int n=0; double p,q; for(int i=0;i<D;i++){z->g[i]=d*x->g[i]; im(x->a[i],x->b[i],l1,h1,&z->a[i],&z->b[i]);} for(int i=0;i<D;i++) for(int j=i;j<D;j++,n++){ double L,U; im(x->p[n],x->q[n],l1,h1,&L,&U); if(i==j){double u=x->a[i],v=x->b[i]; double hi=mx(u*u,v*v),lo=(u<=0&&v>=0)?0:mn(u*u,v*v); p=lo;q=hi;} else im(x->a[i],x->b[i],x->a[j],x->b[j],&p,&q); double s,t; im(p,q,l2,h2,&s,&t); z->p[n]=L+s; z->q[n]=U+t;} }
static inline int dv(I*r,const I*x,const I*y){ if(y->l<=0&&y->h>=0) return 0; I w; w.c=1/y->c; w.l=1/y->h; w.h=1/y->l; double s1=w.l*w.l,s2=w.h*w.h; comp(&w,y,-w.c*w.c,-mx(s1,s2),-mn(s1,s2),2*w.l*w.l*w.l,2*w.h*w.h*w.h); mul(r,x,&w); return 1;}
static inline double f2(double t){return -2*t*(1-t*t);}
static inline void th(I*r,const I*x){ I z; z.c=tanh(x->c); z.l=tanh(x->l); z.h=tanh(x->h); double d1=1-z.l*z.l,d2=1-z.h*z.h,dl=mn(d1,d2),dh=(x->l<=0&&x->h>=0)?1.0:mx(d1,d2); double e1=f2(z.l),e2=f2(z.h),el=mn(e1,e2),eh=mx(e1,e2); const double T=0.57735026918962576,V=0.76980035891950105; if(z.l<=T&&z.h>=T) el=-V; if(z.l<=-T&&z.h>=-T) eh=V; comp(&z,x,1-z.c*z.c,dl,dh,el,eh); *r=z;}
static inline void tight(I*r,const double*dx){ double M[D][D]; int n=0; for(int i=0;i<D;i++) for(int j=i;j<D;j++,n++) M[i][j]=M[j][i]=mx(fabs(r->p[n]),fabs(r->q[n])); double s=0,t=0; for(int i=0;i<D;i++){double e=0; for(int j=0;j<D;j++) e+=M[i][j]*dx[j]; e*=1+1e-12; double A=r->g[i]-e,B=r->g[i]+e; if(A>r->a[i]) r->a[i]=A; if(B<r->b[i]) r->b[i]=B; s+=fabs(r->g[i])*dx[i]; t+=.5*e*dx[i];} double pad=E*(1+fabs(r->c)+s+t); double lo=r->c-s-t-pad,hi=r->c+s+t+pad; r->l-=pad; r->h+=pad; if(lo>r->l) r->l=lo; if(hi<r->h) r->h=hi; }
#ifndef NOVIOL
#define CHK(x) if((x)>VIOL) VIOL=(x);
#else
#define CHK(x)
#endif
static inline int fin(I*r,double lb,double ub,const double*dx){ tight(r,dx); CHK(lb-r->c) CHK(r->c-ub) if(r->h<lb-1e-9*(1+fabs(lb))||r->l>ub+1e-9*(1+fabs(ub))) return 0; return 1;}
static int eval(const double*lo,const double*hi,I*v){ double dx[D]; const int in[D]={%s}; for(int i=0;i<D;i++){I*r=&v[in[i]];cst(r,0.5*(lo[i]+hi[i]));dx[i]=0.5*(hi[i]-lo[i])*(1+1e-15);r->l=lo[i];r->h=hi[i];r->g[i]=r->a[i]=r->b[i]=1;}
%s
/* Lagrangian: objective minus multipliers times the slack of the bounds active at the listed point */
I z=v[OB]; %s tight(&z,dx); v[NV]=z; return 1;}
'''%(','.join(map(str,IN)),body,' '.join('{I q; scl(&q,&v[%d],%r); acc(&z,&q,1.0); z.l+=%r; z.h+=%r; z.c+=%r;}'%(j,-m,m*b,m*b,m*b) for j,m,b in MU))
open('anncum_gen.h','w').write(C.replace('typedef struct','#include "anncum_id.h"\ntypedef struct',1)); open('anncum_id.h','w').write('#define NV %d\n#define OB %d\nstatic const double LO[5]={%s},HI[5]={%s},XL[5]={%s};\n#define UBV %r\n'%(P.n,ob,','.join(repr(lb[j]) for j in IN),','.join(repr(ub[j]) for j in IN),','.join(repr(float(X[j])) for j in IN),UB))
main='''#include "anncum_gen.h"
int main(){ I*v=malloc((NV+1)*sizeof(I)); int s=eval(XL,XL,v); printf("point %d obj %.10f lagr %.10f\\n",s,v[OB].c,v[NV].c);
 for(double w=1;w>1e-3;w/=2){double a[5],b[5]; for(int i=0;i<5;i++){double h=w*(HI[i]-LO[i])/2; a[i]=fmax(LO[i],XL[i]-h); b[i]=fmin(HI[i],XL[i]+h);} s=eval(a,b,v); printf("w %.5f status %d obj >= %.4f  lagr >= %.4f\\n",w,s,v[OB].l,v[NV].l);}
 clock_t t=clock(); double a[5],b[5]; for(int i=0;i<5;i++){a[i]=XL[i]-1e-4;b[i]=XL[i]+1e-4;} double z=0; for(int k=0;k<2000;k++){a[0]+=1e-9;eval(a,b,v);z+=v[OB].l;} printf("%.1f us per box %g\\n",(clock()-t)*1e6/CLOCKS_PER_SEC/2000,z); return 0;}
'''
open('anncum_t.c','w').write(main); print('listed',UB,'lines',len(L))
