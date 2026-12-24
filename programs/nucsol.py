from nucdat import *
def bestx(nm):
    P=read(nm); c=[]
    for q in readsol(nm).values():
        x=np.array(solx(P,q)); c.append((objective(P,x),violation(P,x),x))
    f=os.path.expanduser('../proofs/second/results/sol/'+nm+'.sol')
    if os.path.exists(f):
        d={l.split()[0]:float(l.split()[1]) for l in open(f) if len(l.split())>=2 and l[0]!='#'}; x=np.array([d.get(v,0.) for v in P.vn]); c.append((objective(P,x),violation(P,x),x))
    return min((t for t in c if t[1]<1e-6),key=lambda t:t[0])
if __name__=='__main__':
    for nm in sys.argv[1:]:
        A,n,T,a=data(nm); v,vi,x=bestx(nm); K=np.array([[x[A['pr'][r]] for r in s] for s in A['steps']]); R=np.array([[x[r] for r in s] for s in A['steps']]); 
        al=abs(list(a)[0]); 
        # order nodes in each step like last: use burn rows
        nxt={}
        for k,t,nz in A['burn']:
            (kn,_),=nz.items(); kv=[q for c,q in t if len(q)==1][0][0]; nxt[kv]=kn
        prev={b:a_ for a_,b in nxt.items()}; inv={A['pr'][r]:r for r in A['R']}; KK=[];PP=[]
        for r in A['last']:
            kv=A['pr'][r]; ch=[kv]
            while ch[-1] in prev: ch.append(prev[ch[-1]])
            ch=ch[::-1]; KK.append([x[c] for c in ch]); PP.append([x[c]*x[inv[c]] for c in ch])
        KK=np.array(KK); PP=np.array(PP); print('==',nm,'obj',v,'viol %.1e'%vi,'T',KK.shape[1],'sum p',PP.sum(0).round(4),'k_t',[round(x[k],5) for k in A['kk']]); o=np.argsort(-KK[:,0]); print('  K1',KK[o,0].round(4)); print('  KT',KK[o,-1].round(4)); print('  p1*n',(PP[o,0]*n).round(3)); print('  pT*n',(PP[o,-1]*n).round(3)); print('  sum p_T K_T',(PP[:,-1]*KK[:,-1]).sum(),'1/sum p/K',1/(PP[:,-1]/KK[:,-1]).sum(),'c.p',PP[:,-1]@A['G'].sum(0),'max p*n',PP.max()*n,'mean K1',KK[:,0].mean(),'mean KT',KK[:,-1].mean())
