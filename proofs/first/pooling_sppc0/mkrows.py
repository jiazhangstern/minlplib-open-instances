"""rows of the network that the checker uses (those that carry a price in at least 0.5% of the sampled nodes), all capacity-times-mix rows and all certified delivery limits: vrows_<b>.npy     mkrows.py INST CUT
Any choice of rows is valid; leaving out rows only weakens the relaxation."""
import json; from sbb import *
b,CUT=sys.argv[1],float(sys.argv[2]); P=build(b,CUT); av=sys.argv; sys.argv=['x',b]; from net import get; N=get(b); d=np.load(HERE+'rowuse_%s.npz'%b); k=np.where(d['U']>=.005*d['n'])[0]; m=P['M'].shape[0]
A=N.A.tocsr(); sub=A[:,np.r_[P['kw'],N.nw+P['kz']]].tocsr(); keep=np.where(np.diff(sub.indptr)>0)[0]; nA=len(keep); assert m==nA+P['ny'],(m,nA,P['ny'])
q=json.load(open(HERE+'net_%s.json'%b)); nq=len(set(zip(q['l'],q['i']))); nu=len(json.load(open(HERE+'ub_y_%s.json'%b))); use=keep[k[k<nA]]; r=np.r_[use,np.arange(A.shape[0],A.shape[0]+nq+nu)]; np.save(HERE+'vrows_%s.npy'%b,r); print(b,'network rows used',len(use),'of',A.shape[0],'all rows',len(r))
