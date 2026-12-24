# recorded: gams03
cd . && cat >> gams03.py <<'EOF'
# rebuild the optimal seating and evaluate it in the original model
pick={b:(s_,g) for (b,s_,g),i in w.items() if sol[i]>.5}; size={b:pick[b][0] if b in pick else 0 for b in range(B)}; best={}
def down(b,parent):              # table restricted to the chosen sizes: value per vector of b with |x_b|=size, plus argmax children
    idx=np.nonzero(S[b]==size[b])[0]; T=Q[b][idx].astype(np.int64); arg={}
    for c in [c for c in G[b] if c!=parent]:
        ic,Tc,ac=down(c,b); M=W[(b,c)] if (b,c) in W else W[c,b].T; Y=V[b][idx]@M@V[c][ic].T+Tc[None,:]; k=Y.argmax(1); T=T+Y.max(1); arg[c]=(ic,k,ac)
    return idx,T,arg
def setx(b,i,idx,arg): best[b]=V[b][idx[i]]; [setx(c,k[i],ic,ac) for c,(ic,k,ac) in arg.items()]
for nd,_,_ in cols: idx,T,arg=down(nd[0],None); setx(nd[0],int(T.argmax()),idx,arg)
x=np.zeros(P.n)
for b in range(B):
    g=pick[b][1]; x[ix(b,g,0):ix(b,g,0)+5]=best[b]; x[2000+20*b+g]=1
print('rebuilt: objective',objective(P,x),'violation',violation(P,x),'integral',bool((x==np.round(x)).all()))
if violation(P,x)==0: r=rec('gams03',b_,'numeric','exact integer DP value tables per tree component of groups, then MILP over size tuples and tables (HiGHS), integral objective',x=list(x),optimal=objective(P,x)==b_); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
perl -e 'alarm 112; exec @ARGV' .venv/bin/python gams03.py 60 4 2>&1 | tail -4 | cut -c1-300; tail -1 runs/mcbb_32.log | cut -c1-100; tail -1 runs/mcbb_38.log | cut -c1-100
