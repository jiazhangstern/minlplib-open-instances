"""python pq/two/control.py cert/A.npz : the checker must reject (1) a bound above the known optimum, whatever link carries the change, (2) a certificate for changed observations"""
import sys; sys.path[:0]=['pq','pq/two']; from boxw import *; import tempfile,os
f=sys.argv[1]; d=dict(np.load(f)); NE=int(d['NE']); opt={100:.19746528602,200:.19746529647}[NE]; T=tempfile.mkdtemp()
def test(name,e,link):
    g=T+'/c.npz'; np.savez(g,**e); b=Box(g,link)
    for i in (0,1,2) if NE==200 else (2,1,3,0,4):      # the best rates of 200 elements have tau near .024 to .05
        x=cover(b,i,i+1,32,400)
        neg=[z for z in x['bad'] if z[2]<0 and z[2]!=-9.]
        if neg: print(name,'REJECTED at link %d, tau %.5f theta %.3f: smallest eigenvalue %.2e'%((link,)+neg[0]),flush=True); return
    print(name,'NOT REJECTED (PROBLEM or time limit)',flush=True)
e=dict(d); e['v']=opt+2e-5; test('v = optimum + 2 (in units of the objective), link 1 carries it:',e,1)
e=dict(d); a=(opt+2e-5-float(d['v'])); F=d['F'].copy(); F[:4,0,0]+=a; e['v']=opt+2e-5; e['F']=F; test('the same, shifted to link 5:',e,5)
e=dict(d); Y=d['Y'].copy(); Y[3,2]*=1.02; e['Y']=Y; test('one observation of stage 3 changed by 2%:',e,3)
