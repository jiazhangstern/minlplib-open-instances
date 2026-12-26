"""python unpack32.py dir file : puts the parts made by pack32.py together for z/chkp.py"""
import sys,glob,pickle,lzma,numpy as np
D=pickle.load(open(sys.argv[1]+'/tree.pkl','rb')); lo0,hi0=D['lo0'],D['hi0']
def dec(q,b): x=b.copy(); x[q[0]]=q[1]; return x
for f in glob.glob(sys.argv[1]+'/steps*.xz'):
    for p,ev in pickle.load(lzma.open(f)).items(): D['nodes'][p]['ev']=[(dec(l,lo0),dec(u,hi0),e) for l,u,e in ev]
assert all(n['ev'] is not None for n in D['nodes'].values()); pickle.dump(D,open(sys.argv[2],'wb')); print('pieces',len(D['nodes']),'steps',sum(len(n['ev']) for n in D['nodes'].values()))
