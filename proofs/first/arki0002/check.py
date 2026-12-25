"""python check.py T0 T1 : bound from the two proved piece minima, and checks against the original model.
Half h: min sum_k (y_k-t_k)^2 with y = sum of 6 pieces.  For any w: (y-t)^2 >= w (y-t) - w^2/4, so the half costs >= -sum w^2/4 - w.t + 6 min_piece sum_e w_e tanh((p_i+n_j)/2).
The constant is computed in exact rational arithmetic from the stored w and rounded down."""
import sys; from fractions import Fraction as Fr; exec(open('ark_cg.py').read().split("if __name__")[0]); T=[float(a) for a in sys.argv[1:3]]; tot=Fr(0); W=[]
for h in (0,1):
    L_=[l.split() for l in open('w%d.txt'%h)][1:]; e=np.array([[int(a),int(b)] for a,b,_ in L_]); w=[float(z) for _,_,z in L_]; assert (e==H[h]['e']).all(); t=H[h]['t']; D=-sum(Fr(a)**2 for a in w)/4-sum(Fr(a)*Fr(float(b)) for a,b in zip(w,t)); b=D+6*Fr(T[h]); tot+=b; W.append(np.array(w)); print('half',h,'constant %.9f'%float(D),'piece minimum proved',T[h],'bound %.9f'%float(b))
print('BOUND %.9f'%float(tot))
rng=np.random.default_rng(1); lo=9; gap=9; mm=9     # original evaluator: random points and points near the best one; the pieces must respect their proved minima
for it in range(300):
    x=L+(U-L)*rng.random(480) if it%3==0 else np.where(rng.random(480)<.5,L,U) if it%3==1 else np.clip(tb+rng.normal(size=480)*.2*rng.random(),L,U)
    X=np.zeros(n); X[par]=x
    for J,c in lin[:912]: z=[j for j in J if j in sg][0]; X[z]=sum(X[j] for j in J if j!=z); X[sg[z]]=np.tanh(X[z]/2)
    for J,c in lin[912:]: y=[j for j in J if j in tgt][0]; X[y]=sum(X[j] for j in J if j!=y)
    assert violation(P,list(X))<1e-9; o=objective(P,list(X)); lo=min(lo,o); s_=0
    for h in (0,1):
        for m in H[h]['maps']: v=W[h]@f(x[m[0]][H[h]['e'][:,0]]+x[m[1]][H[h]['e'][:,1]]); mm=min(mm,v-T[h]); s_+=v
        s_+=-(W[h]**2).sum()/4-W[h]@H[h]['t']
    gap=min(gap,o-s_)
print('300 feasible points of the original model: smallest objective %.6f, objective minus its lower estimate >= %.2e, piece value minus proved minimum >= %.2e'%(lo,gap,mm)); print('best point %.10f'%objective(P,list(Xb)),'violation %.1e'%violation(P,list(Xb)))
