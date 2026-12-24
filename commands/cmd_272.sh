# recorded: powerflow2383wpp
cd . && pkill -f "pf2383" ; pgrep -fl "python - $" | head -2; cat > elsw.py <<'EOF'
"""elsw.py name seconds workers : elastic relaxation with switches (perspective reverse-cone cuts), best-first branching on switches; lower bound on total imbalance"""
from elas import *; import heapq; from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
def swcuts(k,lo,hi):
    for z,((a,b),on,off) in k.sw.items():
        t0,t1=k.th[a,b]; f=(t0+t1)/2; d=(t1-t0)/2*(1+1e-9)+1e-12; wa,wb=k.bus[a],k.bus[b]; la,ua,lb,ub=(math.sqrt(max(lo[wa],0)),math.sqrt(hi[wa]),math.sqrt(max(lo[wb],0)),math.sqrt(hi[wb])); c=math.cos(d); sa,sb=la+ua,lb+ub
        for (xa,xb) in ((la,lb),(ua,ub)):
            R=c*(xa*lb*ub/sb+xb*la*ua/sa-xa*xb)
            k.L.append(({on[2]:math.cos(f),on[3]:math.sin(f),on[1]:-c*xa/sb,on[0]:-c*xb/sa,z:-R+1e-10},-1e-10,INF)); k.L.append(({off[2]:math.cos(f),off[3]:math.sin(f),off[1]:-c*xa/sb,off[0]:-c*xb/sa,z:R},R-1e-10,INF))
        for g in (on,off): k.L.append(({g[3]:1.,g[2]:-math.tan(t1)*(1+1e-12)},-INF,1e-12)); k.L.append(({g[3]:1.,g[2]:-math.tan(t0)*(1+1e-12)},-1e-12,INF))
K=None
def setup(nm): 
    global K,P; P,K=build(nm)
def node(fx,tl=300):
    k=copy.copy(K); k.lo=list(K.lo); k.hi=list(K.hi); k.L=list(K.L)
    for z,v in fx: k.lo[z]=k.hi[z]=float(v)
    cuts(k,k.lo,k.hi); swcuts(k,k.lo,k.hi); lo,hi=tighten(k); bad=lo>hi+1e-9
    if bad.any(): lo,hi=np.array(k.lo),np.array(k.hi)
    st,val,y,lam,Zs,xs=relax2(k,lo,hi,tl=tl); lb=check2(k,lo,hi,y,lam,Zs); zs={z:float(xs[z]) for z in K.sw}
    if not lb==lb: lb=-INF
    return fx,lb,val,st,zs
if __name__=='__main__':
    nm,TL,NW=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); setup(nm); t=time.time(); fx,lb,val,st,zs=node(()); fr=[z for z,v in zs.items() if .02<v<.98]; print(nm,'root',st,'violation %.6f checked %.6f'%(val,lb),'fractional',len(fr),'of',len(zs),'%.0fs'%(time.time()-t),flush=True)
    if lb>1e-4: print('RESULT INFEASIBLE at the root, violation at least',lb); sys.exit()
    H=[(-1e9,0,(),zs)]; cnt=1; done=1; low=INF; dp=0
    with ProcessPoolExecutor(NW,initializer=setup,initargs=(nm,)) as ex:
        R={}
        while (H or R) and time.time()-t<TL:
            while H and len(R)<2*NW:
                l,_,fx,zs=heapq.heappop(H); d=dict(fx); c=[(abs(v-.5),z) for z,v in zs.items() if z not in d]
                if not c: print('LEAF OPEN',fx); continue
                z=min(c)[1]
                for v in (0,1): R[ex.submit(node,fx+((z,v),))]=1
            fin,_=wait(R,return_when=FIRST_COMPLETED)
            for q in fin:
                R.pop(q); fx,lb,val,st,zs=q.result(); done+=1; dp=max(dp,len(fx))
                if lb>1e-4: low=min(low,lb)
                else: cnt+=1; heapq.heappush(H,(-len(fx),cnt,fx,zs))
                if done%20==0: print('  nodes',done,'open',len(H)+len(R),'deepest',dp,'last %.5f'%lb,'%.0fs'%(time.time()-t),flush=True)
    print('RESULT',nm,'nodes',done,'open',len(H)+len(R),'smallest violation',low,'INFEASIBLE' if not H and not R else 'UNFINISHED')
EOF
.venv/bin/python - <<'EOF'
from ledger import *
n='powerflow2383wpp'; r=rec(n,float('inf'),'numeric-cert','infeasible: any point violates the power balances by at least 0.109 in total (elastic cone relaxation with reverse-cone cuts from the angle and voltage ranges, bound re-evaluated from the raw rows, elas.py). Agrees with the XPRESS result for the rectangular twin powerflow2383wpr, whose rows all appear in this model (prsame.py)'); r['infeasible']=True; r['closed']=True; json.dump(r,open(RES+n+'.json','w'),indent=1); print(r['closed'])
EOF
export OMP_NUM_THREADS=1; (perl -e 'alarm 110; exec @ARGV' .venv/bin/python elsw.py transswitch0057p 90 3 2>&1 | grep -v "^  for\|Warn" | tail -4 | cut -c1-300) & (perl -e 'alarm 112; exec @ARGV' .venv/bin/python elsw.py transswitch2383wpp 95 3 2>&1 | grep -v "^  for\|Warn" | tail -5 | cut -c1-300) & sleep 1; for i in $(seq 1 112); do [ $(pgrep -f "elsw.py trans" | wc -l) -eq 0 ] && break; sleep 1; done
