import sys; exec(open('ark_cg.py').read().split("if __name__")[0])
for h in (0,1):
    d=np.load('runs/ark_s%d.npz'%h); e=H[h]['e']; w=np.round(d['w'],9); t=H[h]['t']; D=-(w**2).sum()/4-w@t; m=min(w@f(x[e[:,0]]+x[20+e[:,1]]) for x in d['pts']); print(h,'mix value %.6f'%d['v'],'gap at save %.6f'%d['gap'],'D %.9f'%D,'local min %.7f'%m,'bound if exact %.6f'%(D+6*m)); open('runs/ps%d.txt'%h,'w').write('76\n'+''.join('%d %d %.17g\n'%(a,b,q) for (a,b),q in zip(e,w)))
