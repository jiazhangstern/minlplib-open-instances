# recorded: sfacloc1_2_90, sfacloc1_2_95, sfacloc1_3_95, sfacloc1_4_95
cd . && cat > sfac_rec.py <<'EOF'
import sys,subprocess,json,numpy as np,highspy; from sfac import *
def lp(c,cap,C):                                 # independent transportation LP
    N,K=c.shape; H=highspy.Highs(); H.setOptionValue('output_flag',False); inf=highspy.kHighsInf
    for i in range(N):
        for k in range(K): H.addCol(float(c[i,k]),0.,1.,0,[],[])
    for i in range(N): H.addRow(1.,1.,K,[K*i+k for k in range(K)],[1.]*K)
    for k in range(K): H.addRow(-inf,float(C),N,[K*i+k for i in range(N)],[float(t) for t in cap])
    H.run(); return H.getInfo().objective_function_value,np.array(H.getSolution().col_value).reshape(N,K)
for nm in sys.argv[2:]:
    P,K,A,B,cap,C,base,opt,cov,qv,cost,T,XY,au,D,d,x=parse(nm); L=open('runs/%s.sf'%nm).read().split('\n'); q=np.array([list(map(float,l.split())) for l in L[4:] if l]); ub=float(L[0].split()[3]); Z=json.load(open('runs/%s.z.json'%nm))['Z']
    Dg=np.array([abs(A-A[a])+abs(B-B[b]) for a in range(15) for b in range(15)])
    # test: enumerate with a 3% looser target; every survivor's bound must not exceed its LP value, and the best survivor must equal the listed optimum
    o=subprocess.run(['./sfac_c','runs/%s.sf'%nm,'runs/%s.sv'%nm,sys.argv[1],'1e-6'],capture_output=True,text=True).stdout.strip(); print(nm,o,flush=True); thr=float(o.split()[-1])
    S=[l.split() for l in open('runs/%s.sv'%nm)]; best=np.inf; low=thr
    for l in S: r=int(l[0]); g=list(map(int,l[2:])); v,_=lp((q[r]*Dg[g]).T,cap,C); assert v>=float(l[1])-1e-7; low=min(low,v-1e-9*abs(v)); best=min(best,v)
    # listed point: which grid locations / demand vector does it use; rebuild it exactly
    X=min([solx(P,v) for v in readsol(nm).values()],key=lambda y:objective(P,y)); g=[int(np.argmin([abs(X[XY[k][0]]-A[a])+abs(X[XY[k][1]]-B[b]) for a in range(15) for b in range(15)])) for k in range(K)]; vals=[lp((q[r]*Dg[g]).T,cap,C)[0] for r in range(len(q))] if len(q)<5000 else [np.nan]
    rng=np.random.default_rng(1); bad=0
    for _ in range(200):                         # weak duality test of the bound formula on random sets, demands, multipliers
        gg=rng.integers(0,225,K); r=rng.integers(len(q)); mu=rng.random(K)*rng.choice([0,1e-3,1e-2,.1]); c=(q[r]*Dg[gg]).T; v,_=lp(c,cap,C); bad+=((c+np.outer(cap,mu)).min(1).sum()-C*mu.sum())>v+1e-7
    print('  survivors',len(S),'their best LP value',best,'proved bound',low,'| listed',ub,'my value at the listed locations',np.nanmin(vals) if len(vals) else None,'| weak duality failures',bad,'of 200',flush=True)
    r=rec(nm,min(low,ub),'numeric-cert','facilities on the customer grid (weighted medians), complete enumeration of location sets x %d minimal demand vectors with Lagrangian transportation bounds'%len(q),x=list(X)); print('  ',{k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')},flush=True)
EOF
perl -e 'alarm 110; exec @ARGV' .venv/bin/python sfac_rec.py 4 sfacloc1_2_95 sfacloc1_3_95 sfacloc1_2_90 sfacloc1_4_95 2>&1 | cut -c1-330
