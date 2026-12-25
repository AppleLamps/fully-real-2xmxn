# Break test: unequal amplitudes r_i. Prediction: real count = m + 2 * (#crossings with opposite slopes), for m x m.
import sys
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from certify import newton, F_np
def run(m,seed,eps=1e-4):
    r=np.random.default_rng(seed); ph=np.sort(r.uniform(0,np.pi,m)); amp=r.uniform(0.3,1.0,m)
    N=400000; t=np.arange(N)*np.pi/N
    F=amp[:,None]*np.abs(np.cos(t[None,:]-ph[:,None]))
    opp=0; same=0
    for i in range(m):
        for j in range(i):
            d=F[i]-F[j]; k=np.where(np.sign(d)!=np.sign(np.roll(d,-1)))[0]
            for q in k:
                if F[i,q]<1e-3: continue
                si=F[i,(q+1)%N]-F[i,q]; sj=F[j,(q+1)%N]-F[j,q]
                if si*sj<0: opp+=1
                else: same+=1
    pred=m+2*opp
    A=np.diag(amp*np.cos(ph))+eps*r.normal(size=(m,m)); B=np.diag(amp*np.sin(ph))+eps*r.normal(size=(m,m)); T=np.stack([A,B])
    S=np.concatenate([np.linalg.svd(np.cos(q)[:,None,None]*A+np.sin(q)[:,None,None]*B,compute_uv=False) for q in np.array_split(t,50)])
    cnt=0
    for i in range(m):
        s=S[:,i]; ds=np.roll(s,-1)-s; idx=np.where(np.sign(ds)!=np.sign(np.roll(ds,1)))[0]
        cnt+=sum(1 for k in idx if s[k]>20*np.pi/N)
    return pred,cnt,opp,same
for m in (3,4,5,6):
    for s in range(3): print(m,s,'predicted real %d, counted %d, (opposite crossings %d, same-sign %d), full count %d'%(*run(m,s),m*(2*m-1)))
