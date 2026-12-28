import pandas as pd, numpy as np, re, os, math
ROOT=os.path.dirname(os.path.abspath(__file__)); _D=os.environ.get('MINLPLIB') or next((p for p in [ROOT+'/data/minlplib']+[os.path.join(ROOT,*['..']*k,'programs','data','minlplib') for k in range(1,7)] if os.path.isdir(p)),ROOT+'/data/minlplib'); NL=_D+'/x_nl/minlplib/nl/'; SOL=_D+'/x_sol/minlplib/sol/'      # model files: get_data.py fills programs/data/minlplib
def table():
    d=pd.read_csv(_D+'/instancedata.csv',sep=';',low_memory=False)
    d['disc']=d.nbinvars.fillna(0)+d.nintvars.fillna(0)
    p,b=d.primalbound.astype(float),d.dualbound.astype(float)
    ab=(p-b).abs(); mn=np.minimum(p.abs(),b.abs())
    d['relgap']=np.where(p.isna()|b.isna()|~np.isfinite(p)|~np.isfinite(b),np.inf,np.where(ab<=1e-6,0,np.where((p*b<=0)|(mn==0),np.inf,ab/mn.replace(0,np.nan))))
    d['fam']=d.name.str.replace(r'[_\-]?\d.*$','',regex=True)
    return d
def opennc():
    d=table(); return d[(d.relgap>1e-4)&(d.convex.astype(str)!='True')].copy()
