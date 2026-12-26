import numpy as np,subprocess,sys
nm,cf=sys.argv[1:3]; C=dict(np.load(cf)); I=np.eye(20)
def t(name,**k):
    D=dict(C); D.update(k); np.savez('neg_tmp.npz',**D); r=subprocess.run([sys.executable,'tverify.py',nm,'neg_tmp.npz'],capture_output=True,text=True); l=[x for x in r.stdout.split('\n') if 'PROVED' in x]; e=[x for x in r.stderr.strip().split('\n') if x][-2:]; print(name,'->',l[0] if l else 'REJECTED: '+' '.join(e)[:120])
t('form M + 0.002 I (not negative on equilibrium fields)',M=C['M']+.002*I); t('form 1.05 M',M=1.05*C['M']); g=np.random.default_rng(0); t('volume price + 5 %',lam=C['lam']*1.05); t('copies disturbed',mu=C['mu']+g.normal(size=C['mu'].shape)*1e-3); t('reference field scaled by 1.01 (no equilibrium)',fs=C['fs']*1.01); t('displacements scaled by .98',v=C['v']*.98)
