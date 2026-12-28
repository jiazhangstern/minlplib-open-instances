"""python asm.py out.sol : best halves runs/pt<half>_*.npy put into the original model, checked with violation() and objective()"""
exec(open('ark_cg.py').read().split("if __name__")[0]); import glob
x=np.zeros(480); tot=0
for h in (0,1):
    b=(9,None)
    for q in glob.glob('runs/pt%d_*.npy'%h):
        a=np.clip(np.load(q).reshape(6,40),np.r_[np.zeros(20),-np.ones(20)],np.r_[np.ones(20),np.zeros(20)]); e=H[h]['e']; v=((f(a[:,e[:,0]]+a[:,20+e[:,1]]).sum(0)-H[h]['t'])**2).sum()
        if v<b[0]: b=(v,a,q)
    print('half',h,'%.10f'%b[0],b[2]); tot+=b[0]
    for k,m in enumerate(H[h]['maps']): x[m[0]]=b[1][k,:20]; x[m[1]]=b[1][k,20:]
X=np.zeros(n); X[par]=x
for J,c in lin[:912]: z=[j for j in J if j in sg][0]; X[z]=sum(X[j] for j in J if j!=z); X[sg[z]]=np.tanh(X[z]/2)
for J,c in lin[912:]: y=[j for j in J if j in tgt][0]; X[y]=sum(X[j] for j in J if j!=y)
X=list(map(float,X)); print('sum of halves %.10f'%tot,'objective %.12f'%objective(P,X),'violation %.2e'%violation(P,X)); np.save(sys.argv[1]+'.npy',X)
