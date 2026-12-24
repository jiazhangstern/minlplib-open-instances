"""python wn2walk.py T pickle : moves the feasible point wn2pt_T.npy of the original model to the levels of a reduced solution in small steps (levels held), then releases them"""
from wn2 import *; from wno import *; from ipo import Loc
T=int(sys.argv[1]); b=pickle.load(open(sys.argv[2],'rb'))[1]; Lv=np.array(b[2],float); P=read('waterno2_%02d'%T); x=np.load('runs/w2/wn2pt_%02d.npy'%T); I=P.int; bal={1800.:[],720.:[],1600.:[]}
for k in range(P.m):
    J={j:float(c) for j,c in dict(P.J[k]).items() if c}
    for A in bal:
        if A in J.values() and -A in J.values(): bal[A].append(J)
lev={}
for A,l in ((1800.,0),(720.,1),(1600.,2)):                      # order the balances by their chain: the level that leaves one hour enters the next
    nx={}
    for J in bal[A]: nx[next(j for j,c in J.items() if c==-A)]=next(j for j,c in J.items() if c==A)
    st=[j for j in nx if j not in nx.values()]
    if not st: nx={}; [nx.__setitem__(next(j for j,c in J.items() if c==A),next(j for j,c in J.items() if c==-A)) for J in bal[A]]; st=[j for j in nx if j not in nx.values()]
    j=st[0]; t=0; seq=[j]
    while j in nx: j=nx[j]; seq.append(j)
    v=[x[j] for j in seq]
    if abs(v[0]-Lv[0][l])>1e-6 and abs(v[-1]-Lv[0][l])<1e-6: seq=seq[::-1]
    print('tank',l,'chain length',len(seq),'levels now',np.round([x[j] for j in seq],3),'wanted',np.round(Lv[:,l],3))
    for t,j in enumerate(seq): lev[j]=(t+(T+1-len(seq)),l)
old={j:x[j] for j in lev}; fx={j:float(round(x[j])) for j in I}; loc=Loc(P,1e-9,1500,30.); print('largest level change',max((abs(Lv[lev[j]]-old[j]),lev[j]) for j in lev))
for a in (.1,.25,.4,.55,.7,.85,1.):
    mv={j:old[j]+a*(Lv[lev[j]]-old[j]) for j in lev if abs(Lv[lev[j]]-old[j])>.02}
    y=loc(x,fix={**mv,**fx}); print('step',a,'%.6f'%y[1],'%.1e'%y[2]); 
    if y[2]<1e-5: x=y[0]
y=loc(x,fix=fx); x=np.array(y[0]); print('released %.6f violation %.1e'%(objective(P,x),violation(P,x)))
if violation(P,x)<1e-8: np.save('runs/w2/wn2pt_%02d_new.npy'%T,x)
