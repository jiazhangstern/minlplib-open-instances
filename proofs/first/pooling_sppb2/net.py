"""cached Net + points"""
import sys,os,pickle,time
S=os.path.dirname(os.path.abspath(__file__))+'/'          # working files live next to the programs
R=os.environ.get('MINLPROOT') or os.path.abspath(S+'../../../programs'); R=R.rstrip('/')+'/'          # folder with nl.py and pool2.py
sys.path[:0]=[R]
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
def get(b='b5'):
    f=S+'net_%s.pkl'%b
    from pool2 import Net
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    N=Net('pooling_spp'+b); pickle.dump(N,open(f,'wb')); return N
