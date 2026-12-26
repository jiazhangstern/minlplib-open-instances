"""python z/join.py file : puts the steps kept by z/pwq.py in FILE_ev/ back into one file FILE_full.pkl for z/chkp.py"""
import sys,pickle,gzip
f=sys.argv[1]; D=pickle.load(open(f,'rb')); E=f.replace('.pkl','_ev')
for p,n in D['nodes'].items():
    if n.get('nev'): n['ev']=pickle.load(gzip.open(E+'/n%s.gz'%p,'rb')); assert len(n['ev'])==n['nev']
pickle.dump(D,open(f.replace('.pkl','_full.pkl'),'wb')); print('pieces',len(D['nodes']),'steps',sum(len(n['ev']) for n in D['nodes'].values()),'waiting',len(D['todo']))
