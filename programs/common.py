import pandas as pd, numpy as np, re, os, math
ROOT=os.path.dirname(os.path.abspath(__file__)); NL=ROOT+'/data/minlplib/x_nl/minlplib/nl/'; SOL=ROOT+'/data/minlplib/x_sol/minlplib/sol/'
def table():
    d=pd.read_csv(ROOT+'/data/minlplib/instancedata.csv',sep=';',low_memory=False)
    d['disc']=d.nbinvars.fillna(0)+d.nintvars.fillna(0)
    p,b=d.primalbound.astype(float),d.dualbound.astype(float)
    ab=(p-b).abs(); mn=np.minimum(p.abs(),b.abs())
    d['relgap']=np.where(p.isna()|b.isna()|~np.isfinite(p)|~np.isfinite(b),np.inf,np.where(ab<=1e-6,0,np.where((p*b<=0)|(mn==0),np.inf,ab/mn.replace(0,np.nan))))
    d['fam']=d.name.str.replace(r'[_\-]?\d.*$','',regex=True)
    return d
def opennc():
    d=table(); return d[(d.relgap>1e-4)&(d.convex.astype(str)!='True')].copy()

# listed solver bounds that a verified feasible point refutes: instance -> value of that point (nuclearve, nuclearvf: SECQUOIA points, re-evaluated in nucvchk.py; the other two: arXiv/M41)
REFUTED={'ghg_3veh':None,'nuclear14':None,'nuclearve':-1.0398216799417,'nuclearvf':-1.0245314218441}
