"""ranges of every price and state over all paths with profit >= listed (SCIP dual bounds), repeated; then the concavity test with those ranges"""
import pind; from pind import *; import pyscipopt as ps,multiprocessing as mp,time,pickle
V=['p','td','s','cs','d','r']
def job(a):
    kind,t,sg,bd,TL=a; m=ps.Model(); m.hideOutput(); v={}
    for k in V:
        for i in range(T): v[k,i]=m.addVar('%s%d'%(k,i),lb=bd[k][0][i],ub=bd[k][1][i])
    ob=0
    for i in range(T):
        g=lambda k,z: v[k,i-1] if i else z
        ph=m.addVar(lb=float(np.exp(-LN*bd['cs'][1][i])),ub=float(np.exp(-LN*bd['cs'][0][i]))); m.addCons(ph==ps.exp(-LN*v['cs',i])); m.addCons(v['td',i]==.87*g('td',TD0)-.13*v['p',i]+float(dem[i])); m.addCons(v['s',i]==.75*g('s',S0)+(1.1+.1*v['p',i])*ph); m.addCons(v['cs',i]==g('cs',CS0)+v['s',i]); m.addCons(v['d',i]==v['td',i]-v['s',i]); m.addCons(v['r',i]==g('r',R0)-v['d',i])
        iv=m.addVar(lb=1/bd['r'][1][i],ub=1/bd['r'][0][i]); m.addCons(iv*v['r',i]==1); J=m.addVar(lb=None); m.addCons(J<=v['d',i]*v['p',i]-250*v['d',i]*iv); ob=ob+float(beta[i])*J
    m.addCons(ob>=BEST-1e-3); m.setObjective(sg*v[kind,t],'minimize'); m.setParam('limits/time',TL); m.setParam('limits/gap',.01); m.setParam('numerics/feastol',1e-7); m.optimize(); return kind,t,sg,m.getDualbound()
def start():
    tdm=[];td=TD0
    for t in range(T): td=.87*td+dem[t]; tdm.append(td)
    tdm=np.array(tdm); cs=np.cumsum(tdm); hi=[];sp=S0
    for t in range(T): ph=np.exp(-LN*cs[t]); hi.append((tdm[t]-.75*sp-1.1*ph)/(.13+.1*ph)); sp=.75*sp+1.1*ph
    return dict(p=[np.zeros(T),np.array(hi)],td=[np.zeros(T),tdm],s=[np.zeros(T),tdm.copy()],cs=[np.zeros(T),cs],d=[np.zeros(T),tdm.copy()],r=[R0-cs,np.full(T,R0)])
if __name__=='__main__':
    NW,TL,RD=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); bd=start(); bd['r'][0]=np.maximum(bd['r'][0],50.); pool=mp.get_context('fork').Pool(NW); t0=time.time()
    for rd in range(RD):
        L=[(k,t,sg,bd,TL) for k in (('cs','p') if rd%2==0 else ('s','td','d','r')) for t in range(T) for sg in (1,-1)]; new={k:[a.copy(),b.copy()] for k,(a,b) in bd.items()}
        for k,t,sg,b in pool.imap_unordered(job,L):
            if sg>0: new[k][0][t]=max(new[k][0][t],b-1e-6*(1+abs(b)))
            else: new[k][1][t]=min(new[k][1][t],-b+1e-6*(1+abs(b)))
        bd=new; pickle.dump(bd,open('runs/recheck_pind_bd.pkl','wb')); print('round',rd,'%.0fs'%(time.time()-t0),'p width',np.round(bd['p'][1]-bd['p'][0],1),'cs width',np.round(bd['cs'][1]-bd['cs'][0],1),flush=True)
