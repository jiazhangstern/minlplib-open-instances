"""bayes2: own branch and bound with a rounding-safe bound at every node.
min sum_k |x_k g_k|, g_k = sum_i a_ik (1-v_i), v_i = o_i/E_i, E = A x, x>=0, linear rows. Node box: x in [l,u], v in [vl,vu].
LP in scaled variables X=x/1e3, G=1e3*g, W=1e4*|x g|/10 ...; the bound used is recomputed from the LP multipliers with every rounding error added (Neumaier-Shcherbina), so solver tolerances do not matter.
python byb.py name limit seconds workers"""
import sys,os,time,heapq,pickle,signal,multiprocessing as mp; import numpy as np, highspy
def data(nm):
    sys.argv=['by2.py',nm,'0','0','1']; ns={}; import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): exec(open('by2.py').read().split("if __name__=='__main__' and tl>0:")[0],ns)
    # coefficients exactly as printed in the library file: denominators E_i from the share definitions, c_k from the balance rows
    P=ns['P']; A=np.zeros((10,10)); T={}
    def num(e): return e[1] if e[0]=='n' else None
    def terms(e):
        if e[0]=='+': return [t for q in e[1:] for t in terms(q)]
        assert e[0]=='*'; q=[z for z in e[1:] if z[0]=='n']; v=[z for z in e[1:] if z[0]=='v']; assert len(q)==1 and len(v)==1; return [(v[0][1],q[0][1])]
    for k in range(P.m):
        e=P.con[k]
        if not e or e[0]=='n': continue
        assert e[0]=='-' and P.cl[k]==P.cu[k]==0; (kk,w),=terms(e[1]); m=e[2]; assert m[0]=='*'
        if m[1][0]=='v': pv,D=m[1][1],terms(m[2])
        else: z=m[1]; pv=[q[1] for q in z[1:] if q[0]=='v' and q[1]>=10][0]; D=[(m[2][1],[q[1] for q in z[1:] if q[0]=='n'][0])]
        i,k0=ns['mem'][pv]; assert k0==kk and dict(D)[kk]==w
        for j,w_ in D: assert T.setdefault((i,j),w_)==w_; A[i,j]=float(w_)
    assert abs(A-ns['A']).max()<1e-13; data.text=T; data.c=ns['c'].copy(); return A,ns['o'],ns['cons'],ns['X'][:10].copy(),ns['f']
class Box:
    """LP over (x 10, v 7, g 10, w 10); all rows as  a.y >= b"""
    def __init__(s,nm):
        s.A,s.o,s.cons,s.x0,s.f=data(nm); s.I=[i for i in range(10) if s.o[i]>0]; s.m=len(s.I); s.n=30+s.m; s.nv=s.m
        s.sx,s.sg,s.sw=1e3,1e-3,1e-4                                          # x=sx*X, g=sg*G, w=sw*W  (x*g = sx*sg*X*G = X*G ; W=1e4*X*G)
        s.h=highspy.Highs(); s.h.setOptionValue('output_flag',False); s.h.setOptionValue('threads',1); s.h.setOptionValue('simplex_iteration_limit',3000); s.h.setOptionValue('primal_feasibility_tolerance',1e-9); s.h.setOptionValue('dual_feasibility_tolerance',1e-9)
        # E_i <= upper bound from the row sum k x_k = 1e4: max over k of 1e4*A_ik/k ; lower bound from vertices is 0 for i>0
        s.Emax=np.array([max(1e4*s.A[i,k]/(k+1) for k in range(10))*(1+1e-12) for i in range(10)])
    def fbbt(s,l,u,vl,vu,it=6):
        """interval tightening; every quotient is widened by 1e-13 times the size of the numbers that went into it"""
        w=1e-13; A=s.A
        for _ in range(it):
            for a,lo,hi in s.cons:
                a=np.array(a); J=np.nonzero(a)[0]; mx=float((a*u).sum())
                if np.isfinite(hi): mn=float((a*l).sum()); e=w*(abs(hi)+mn); u[J]=np.minimum(u[J],(hi-mn+e)/a[J]+l[J]*(1+w))
                if np.isfinite(lo): e=w*(abs(lo)+mx); l[J]=np.maximum(l[J],(lo-mx-e)/a[J]+u[J]*(1-w))
                if (l>u).any(): return False
            for j,i in enumerate(s.I):
                J=np.nonzero(A[i])[0]; a=A[i,J]; mn,mx=float((a*l[J]).sum()),float((a*u[J]).sum()); vl[j]=max(vl[j],s.o[i]/(mx*(1+w))*(1-w)) if mx>0 else np.inf; vu[j]=min(vu[j],s.o[i]/(mn*(1-w))*(1+w)) if mn>0 else vu[j]
                if vl[j]>vu[j]: return False
                El,Eu=s.o[i]/vu[j]*(1-w),s.o[i]/vl[j]*(1+w); u[J]=np.minimum(u[J],(Eu-mn+w*(Eu+mn))/a+l[J]*(1+w)); l[J]=np.maximum(l[J],(El-mx-w*(El+mx))/a+u[J]*(1-w))
                if (l>u).any(): return False
            np.maximum(l,0,out=l)
        return True
    def grange(s,vl,vu):
        AI=s.A[s.I]; t=data.c; return t-(AI.T@vu)*(1+1e-14)-1e-15, t-(AI.T@vl)*(1-1e-14)+1e-15
    def rows(s,l,u,vl,vu,xt=None):
        m=s.m; R=[]; B=[]; X=np.eye(s.n); iX=lambda k:k; iV=lambda j:10+j; iG=lambda k:10+m+k; iW=lambda k:20+m+k
        def add(d,b):
            r=np.zeros(s.n)
            for j,c in d: r[j]+=c
            R.append(r); B.append(b)
        for a,lo,hi in s.cons:
            z=[(iX(k),a[k]*s.sx) for k in range(10) if a[k]]; sc=1/1e3
            if np.isfinite(lo): add([(j,c*sc) for j,c in z],lo*sc)
            if np.isfinite(hi): add([(j,-c*sc) for j,c in z],-hi*sc)
        AI=s.A[s.I]; El=(AI*l).sum(1); Eu=(AI*u).sum(1)
        for j,i in enumerate(s.I):
            a,b=s.o[i]/vu[j],s.o[i]/vl[j]; a=max(a,El[j]); b=min(b,Eu[j]); o=s.o[i]; sc=1.
            for e in np.unique(np.r_[a,b,np.sqrt(max(a,1e-12)*b),[(AI[j]@xt)] if xt is not None else []]):                 # tangent of o/E at e: v >= 2o/e - o E/e^2  (valid for every e>0)
                if e<=0: continue
                c=o/e/e; add([(iV(j),1.)]+[(iX(k),c*AI[j,k]*s.sx) for k in range(10) if AI[j,k]],2*o/e*(1-1e-15))
            if a>0 and np.isfinite(vu[j]): c=o/(a*b); add([(iV(j),-1.)]+[(iX(k),-c*AI[j,k]*s.sx) for k in range(10) if AI[j,k]],-(o/a+o/b)*(1+1e-14))   # secant: v <= o(1/a+1/b) - o E/(ab)
        t=s.A.sum(0)
        for k in range(10):                                                   # G_k = (t_k - sum A_ik v_i)/sg
            z=[(iG(k),1.)]+[(iV(j),AI[j,k]/s.sg) for j in range(m) if AI[j,k]]; add(z,t[k]/s.sg); add([(j,-c) for j,c in z],-t[k]/s.sg)
        gl,gu=s.grange(vl,vu); L,U,GL,GU=l/s.sx,u/s.sx,gl/s.sg,gu/s.sg
        for k in range(10):                                                   # W >= 1e4*X*G and W >= -1e4*X*G by McCormick
            q=1/s.sw
            if np.isfinite(GL[k]):
                add([(iW(k),1.),(iG(k),-q*L[k]),(iX(k),-q*GL[k])],-q*L[k]*GL[k]); add([(iW(k),1.),(iG(k),q*U[k]),(iX(k),q*GL[k])],q*U[k]*GL[k])
            if np.isfinite(GU[k]):
                add([(iW(k),1.),(iG(k),-q*U[k]),(iX(k),-q*GU[k])],-q*U[k]*GU[k]); add([(iW(k),1.),(iG(k),q*L[k]),(iX(k),q*GU[k])],q*L[k]*GU[k])
        lo=np.r_[L,vl,GL,np.zeros(10)]; hi=np.r_[U,vu,GU,np.full(10,s.wmax)]; return np.array(R),np.array(B),lo,hi
    def solve(s,l,u,vl,vu,xt=None):
        """returns status, safe bound on sum|x g| in natural units, point"""
        import scipy.sparse as sp
        R,B,lo,hi=s.rows(l,u,vl,vu,xt); sc=1/np.maximum(abs(R).max(1),1e-300); sc=2.**np.round(np.log2(sc)); R=R*sc[:,None]; B=B*sc; M=sp.csr_matrix(R); lp=highspy.HighsLp(); lp.num_col_=s.n; lp.num_row_=len(B); c=np.r_[np.zeros(s.n-10),np.ones(10)]; lp.col_cost_=c; lp.col_lower_=lo; lp.col_upper_=np.where(np.isfinite(hi),hi,highspy.kHighsInf); lp.row_lower_=B; lp.row_upper_=np.full(len(B),highspy.kHighsInf); lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data
        s.h.clearSolver(); s.h.passModel(lp); s.h.run(); st=s.h.modelStatusToString(s.h.getModelStatus())
        if st=='Optimal':
            S=s.h.getSolution(); y=np.maximum(np.array(S.row_dual),0); x=np.array(S.col_value); return st,s.safe(R,B,lo,hi,c,y)*s.sw,x,(R,B,lo,hi,y)
        if st=='Infeasible':
            ok,ray=s.h.getDualRay()[1:3] if len(s.h.getDualRay())>2 else (False,None)
            if ok and ray is not None:
                y=np.array(ray,float); 
                for sg_ in (1,-1):
                    yy=np.maximum(sg_*y,0); mx=yy.max()
                    if mx>0 and s.safe(R,B,lo,hi,np.zeros(s.n),yy/mx)>0: return 'Infeasible',np.inf,None,None
            return 'Unsure',-np.inf,None,None
        return st,-np.inf,None,None
    def safe(s,R,B,lo,hi,c,y):
        """y>=0: c.x >= y.B + sum_j min over the box of (c-R'y)_j x_j ; all rounding bounded by n*eps*sum of absolute values. Row data themselves carry relative errors of a few eps, covered by the factor 40."""
        eps=2.3e-16; d=c-R.T@y; ed=40*eps*(abs(c)+abs(R).T@y); dl,du=d-ed,d+ed
        with np.errstate(invalid='ignore'):
            H=np.where(np.isfinite(hi),hi,1e300); t=np.minimum(np.minimum(dl*lo,du*lo),np.minimum(dl*H,du*H))
        e0=40*eps*(abs(B)@y+abs(t).sum()); return float(y@B+t.sum()-e0)
