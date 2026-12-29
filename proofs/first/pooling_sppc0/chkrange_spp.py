"""Certified upper limits of deliveries y(l,t) for all points better than the cutoff; writes ub_y_<b>.json and ub_t_<b>.json.     chkrange_spp.py INST CUTOFF
For every delivery whose range matters: max y(l,t) over the relaxation without splits and with the row cost <= CUTOFF; proved value from weak duality with a bound of the rounding error (as in vtree.py)."""
import sys,json; b,CUT=sys.argv[1],float(sys.argv[2]); sys.argv=['x',b]
import vtree; from vtree import *
json.dump([],open(HERE+'ub_y_%s.json'%b,'w')); json.dump([],open(HERE+'ub_t_%s.json'%b,'w')); m=model(b); nw=m['nw']; pc=m['pc']; m['A']=sp.vstack([m['A'],sp.csr_matrix(m['c'])]).tocsr(); m['rhs']=np.r_[m['rhs'],CUT]; out=[]
ter=[]          # terminals that carry (almost) nothing in every point better than the cutoff
for t in range(len(json.load(open(HERE+'net_%s.json'%b))['tu'])):
    k=dict(m); c=np.zeros(m['n']); zt=np.array(json.load(open(HERE+'net_%s.json'%b))['zt']); c[:nw][m['T']==t]=-1.; c[nw:nw+m['nz']][zt==t]=-1.; k['c']=c; F=Leaf(k); v,er=F.value([]); w=-v
    if w<1e-2: ter.append([t,float(np.nextafter(max(w,0.),np.inf))]); print('terminal',t,'receives at most %.2e'%ter[-1][1],'in total')
for (l,t),u in sorted(m['UY'].items()):
    if t in [q[0] for q in ter]: continue          # these deliveries are left at their plain limits
    k=dict(m); c=np.zeros(m['n']); c[np.where((m['L']==l)&(m['T']==t))[0]]=-1.; k['c']=c; F=Leaf(k); v,er=F.value([]); w=-v
    if w<u-1e-3: out.append([int(l),int(t),float(np.nextafter(w,np.inf))]); print('pool',l,'terminal',t,'plain limit',u,'certified %.6f'%w,'rounding error at most %.1e'%er)
json.dump(out,open(HERE+'ub_y_%s.json'%b,'w')); json.dump(ter,open(HERE+'ub_t_%s.json'%b,'w')); print(len(out),'limits below the plain ones')
