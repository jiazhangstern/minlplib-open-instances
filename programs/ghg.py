from nl import *; import subprocess
P=read('ghg_3veh')
def pol(row,var,vs):
    """x_var = polynomial in vs"""
    k=P.cn.index(row); p=full_poly(P,k); s=p.pop((var,)); r=P.cu[k]; out={}
    for t,c in p.items(): e=[0,0,0]; [e.__setitem__(vs.index(i),e[vs.index(i)]+1) for i in t]; out[tuple(e)]=-c/s
    out[0,0,0]=out.get((0,0,0),0.)+r/s; return out
PL=[pol(r,v,[0,1,2]) for r,v in (('e2',4),('e3',5),('e4',84),('e5',85),('e6',86),('e30',6),('e31',7))]
AL=P.cu[P.cn.index('e7')]; BL=P.cl[P.cn.index('e9')]
def query(qs,nt=4,tol=2e-5,mx=2000000,tmo=100):
    t='\n'.join('%d\n'%len(p)+'\n'.join('%d %d %d %.17g'%(k+(c,)) for k,c in p.items()) for p in PL)+'\n%.17g %.17g\n'%(AL,BL)+'\n'.join('%.17g %.17g %.17g %.17g'%tuple(q) for q in qs)+'\n'
    o=subprocess.run(['nice','-n','5','./ghg',str(nt),str(tol),str(mx)],input=t,capture_output=True,text=True,timeout=tmo).stdout.split('\n'); return np.array([[float(a) for a in l.split()] for l in o if l])
M=lambda s:33.7894914681534-np.exp(-2.9595e-2*s)*(33.7894914681534+s)
if __name__=='__main__':
    X=min((solx(P,q) for q in readsol('ghg_3veh').values()),key=lambda x:objective(P,x) if violation(P,x)<1e-6 else 1e9); a,b=X[42],X[43]; print('limits',AL,BL,'cuts',a,b); t=time.time() if 'time' in globals() else 0
    r=query([(0,a,0,a),(a,b,a,b),(b,200,b,200),(0,200,0,200)],nt=4); w=[M(a)-M(0),M(b)-M(a),M(200)-M(b),M(200)]
    for k in range(4): print('lb %.9f ub %.9f nodes %d'%tuple(r[k,:3]),r[k,3:],'cost',r[k,0]*w[k],r[k,1]*w[k],'listed',[X[87],X[91],X[95],0][k])
    print('sum lb',sum(r[k,0]*w[k] for k in range(3)),'ub',sum(r[k,1]*w[k] for k in range(3)),'listed',objective(P,X))
