"""Near-diagonal pencil construction for 2 x m x n with m <= n.
Usage: python construct.py m n eps seed output.json   (example: python construct.py 5 5 1e-3 1 my_2x5x5.json)
A0 = diag(cos p_i), B0 = diag(sin p_i) (padded with zero columns), plus eps*E.
Real singular tuples <-> critical points of the singular-value curves of M(t) = A cos t + B sin t, t in [0, pi).
Finds them on a grid, refines with Newton on the full system, writes the tensor and Newton starting points for certify.py."""
import sys, json
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from certify import newton, F_np, fo3
m,n,eps,seed=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); out=sys.argv[5]
r=np.random.default_rng(seed)
ph=np.sort((np.arange(m)+0.35*r.uniform(-1,1,m))*np.pi/m)
A=np.zeros((m,n));B=np.zeros((m,n))
for i in range(m): A[i,i]=np.cos(ph[i]); B[i,i]=np.sin(ph[i])
A+=eps*r.normal(size=(m,n)); B+=eps*r.normal(size=(m,n))
T=np.stack([A,B]); a,b,c=T.shape; target=fo3(2,m,n)
N=200000; t=np.arange(N)*np.pi/N
S=np.concatenate([np.linalg.svd(np.cos(q)[:,None,None]*A+np.sin(q)[:,None,None]*B,compute_uv=False) for q in np.array_split(t,50)])
sols=[]
def add(u):
    if u is None or not np.all(np.isfinite(u)) or np.max(np.abs(F_np(T,u,a,b,c)))>1e-11: return
    if abs(u[a:a+b]@u[a:a+b]-1)>1e-8 or abs(u[-1])<1e-10: return
    for blk in (slice(0,a),slice(a,a+b),slice(a+b,a+b+c)):
        v=u[blk]; k=np.argmax(np.abs(v))
        if v[k]<0: u[blk]=-v; u[-1]=-u[-1]
    if all(np.max(np.abs(u-w))>1e-8 for w in sols): sols.append(u)
for i in range(min(m,n)):
    s=S[:,i]; ds=np.roll(s,-1)-s; idx=np.where(np.sign(ds)!=np.sign(np.roll(ds,1)))[0]
    for k in idx:
        if s[k]<1e-3*eps and m==n: continue          # zero of det: not a tuple
        tk=t[k]; M=np.cos(tk)*A+np.sin(tk)*B; U,sv,Vt=np.linalg.svd(M)
        x=np.array([np.cos(tk),np.sin(tk)]); y=U[:,i]; z=Vt[i]
        add(newton(T,np.concatenate([x,y,z,[sv[i]]]),a,b,c))
print('format',(2,m,n),'eps',eps,'FO count',target,'real tuples found',len(sols),flush=True)
json.dump(dict(T=T.tolist(),seeds=[u.tolist() for u in sols],phases=ph.tolist(),eps=eps,seed=seed),open(out,'w'))
