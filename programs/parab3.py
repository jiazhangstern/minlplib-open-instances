"""parabol_p, step 2: concave state costs -w y^2 replaced by their chords on the proved ranges, then the Shor dual."""
import re; src=open('parab.py').read(); head,main=src.split("if __name__=='__main__':\n"); exec(head)
z=np.load('runs/parab_rng.npz'); neg=z['neg']; nv=z['nv']; assert all(dd[k]<0 for k in neg) and all(dd[k]>=0 for k in range(len(ii)) if k not in set(neg.tolist())) and all(Q is not None for _ in [0])
q0,c00,Q0=q.copy(),c0,Q.copy(); w=-dd[neg]; Mn=M[[ii[k] for k in neg]]; mn=m0[[ii[k] for k in neg]]; S=z['yl']+z['yh']; Pn=z['yl']*z['yh']
Q=Q+(Mn.T*w)@Mn; q=q+2*(w*mn)@Mn; c0=c0+float(w@mn**2)                        # remove -w y^2
q=q-(w*S)@Mn; c0=c0-float(w@(S*mn))+float(w@Pn)                               # add -w((l+h)y-lh)
for i in nv: a=-r0[(V[i],V[i])]; l_,h_=z['lo'][i],z['hi'][i]; Q[i,i]+=a; q[i]-=a*(l_+h_); c0+=a*l_*h_
g0=lambda v:v@Q@v+q@v+c0+w2@uv(v)**2+w1@uv(v); print('minorant at listed point',g0(v0),'true',v0@Q0@v0+q0@v0+c00+w2@uv(v0)**2+w1@uv(v0),'eigs',np.linalg.eigvalsh(Q)[[0,-1]],flush=True)
import textwrap; exec(textwrap.dedent(main).replace("'runs/parab.npz'","'runs/parab3.npz'"))
