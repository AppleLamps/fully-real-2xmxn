"""Independent certificate that a dyadic-rational real order-3 tensor T has
c(n) distinct, nondegenerate, real singular vector tuples (Krawczyk interval test).
Written separately from sv.py/svd.py: own Newton, own Jacobian, mpmath interval arithmetic.
Usage: python certify.py tensor.json [output_folder]
  tensor.json holds 'T' (a 2-slice or 3-slice array of numbers) and optionally 'seeds'
  (starting points for Newton). Writes <name>_cert.json into output_folder (default: current folder).
"""
import sys, os, json, itertools
import numpy as np
np.seterr(all="ignore")  # random complex starts can overflow; those starts are discarded
from mpmath import iv, mp, mpf
mp.prec = 140; iv.prec = 140
SC = 2**30

def fo3(a,b,c):
    # coefficient of h1^(a-1) h2^(b-1) h3^(c-1) in prod_k (S_k^{n_k}-h_k^{n_k})/(S_k-h_k), S_k = sum_{j!=k} h_j
    import sympy as sp
    h=sp.symbols('h1:4'); n=(a,b,c); P=1
    for k in range(3):
        S=sum(h[j] for j in range(3) if j!=k)
        P*=sum(S**i*h[k]**(n[k]-1-i) for i in range(n[k]))
    return int(sp.Poly(sp.expand(P),*h).coeff_monomial(h[0]**(a-1)*h[1]**(b-1)*h[2]**(c-1)))

def F_np(T,u,a,b,c):
    x,y,z,s=u[:a],u[a:a+b],u[a+b:a+b+c],u[-1]
    return np.concatenate([np.einsum('ijk,j,k->i',T,y,z)-s*x, np.einsum('ijk,i,k->j',T,x,z)-s*y,
                           np.einsum('ijk,i,j->k',T,x,y)-s*z, [x@x-1]])
def J_np(T,u,a,b,c):
    x,y,z,s=u[:a],u[a:a+b],u[a+b:a+b+c],u[-1]; N=a+b+c+1; J=np.zeros((N,N),dtype=u.dtype)
    Mz=np.einsum('ijk,k->ij',T,z); My=np.einsum('ijk,j->ik',T,y); Mx=np.einsum('ijk,i->jk',T,x)
    A,B,C=slice(0,a),slice(a,a+b),slice(a+b,a+b+c)
    J[A,A]=-s*np.eye(a); J[A,B]=Mz; J[A,C]=My; J[A,-1]=-x
    J[B,A]=Mz.T; J[B,B]=-s*np.eye(b); J[B,C]=Mx; J[B,-1]=-y
    J[C,A]=My.T; J[C,B]=Mx.T; J[C,C]=-s*np.eye(c); J[C,-1]=-z
    J[-1,A]=2*x
    return J

def newton(T,u,a,b,c,it=60):
    for _ in range(it):
        J=J_np(T,u,a,b,c)
        try: d=np.linalg.solve(J,-F_np(T,u,a,b,c))
        except np.linalg.LinAlgError: return None
        u=u+d
        if np.max(np.abs(d))<1e-15: break
    return u

def find_all(T,a,b,c,target,rng,maxtries=300000):
    sols=[]
    def canon(u):
        u=u.copy(); x,y,z=u[:a],u[a:a+b],u[a+b:a+b+c]
        for blk in (slice(0,a),slice(a,a+b),slice(a+b,a+b+c)):
            v=u[blk]; i=np.argmax(np.abs(v))
            if (v[i].real if np.iscomplexobj(v) else v[i])<0: u[blk]=-v; u[-1]=-u[-1]
        return u
    for t in range(maxtries):
        u0=rng.normal(size=a+b+c+1)+1j*rng.normal(size=a+b+c+1)
        u=newton(T.astype(complex),u0,a,b,c)
        if u is None or not np.all(np.isfinite(u)) or np.max(np.abs(F_np(T,u,a,b,c)))>1e-10: continue
        if abs(u[-1])<1e-9: continue
        u=canon(u)
        if all(np.max(np.abs(u-w))>1e-7 for w in sols): sols.append(u)
        if len(sols)>=target: break
    return sols

def ivT(Tq): return [[[iv.mpf(int(Tq[i][j][k]))/SC for k in range(len(Tq[0][0]))] for j in range(len(Tq[0]))] for i in range(len(Tq))]

def F_iv(T,u,a,b,c):
    x,y,z,s=u[:a],u[a:a+b],u[a+b:a+b+c],u[-1]; out=[]
    for i in range(a): out.append(sum(T[i][j][k]*y[j]*z[k] for j in range(b) for k in range(c))-s*x[i])
    for j in range(b): out.append(sum(T[i][j][k]*x[i]*z[k] for i in range(a) for k in range(c))-s*y[j])
    for k in range(c): out.append(sum(T[i][j][k]*x[i]*y[j] for i in range(a) for j in range(b))-s*z[k])
    out.append(sum(xi*xi for xi in x)-1); return out
def J_iv(T,u,a,b,c):
    x,y,z,s=u[:a],u[a:a+b],u[a+b:a+b+c],u[-1]; N=a+b+c+1; Z=iv.mpf(0)
    J=[[Z]*N for _ in range(N)]
    for i in range(a):
        J[i][i]=-s; J[i][-1]=-x[i]
        for j in range(b): J[i][a+j]=sum(T[i][j][k]*z[k] for k in range(c))
        for k in range(c): J[i][a+b+k]=sum(T[i][j][k]*y[j] for j in range(b))
    for j in range(b):
        J[a+j][a+j]=-s; J[a+j][-1]=-y[j]
        for i in range(a): J[a+j][i]=sum(T[i][j][k]*z[k] for k in range(c))
        for k in range(c): J[a+j][a+b+k]=sum(T[i][j][k]*x[i] for i in range(a))
    for k in range(c):
        J[a+b+k][a+b+k]=-s; J[a+b+k][-1]=-z[k]
        for i in range(a): J[a+b+k][i]=sum(T[i][j][k]*y[j] for j in range(b))
        for j in range(b): J[a+b+k][a+j]=sum(T[i][j][k]*x[i] for i in range(a))
    for i in range(a): J[-1][i]=2*x[i]
    return J

def krawczyk(Tiv,Tf,u,a,b,c,r):
    N=len(u); Y=np.linalg.inv(J_np(Tf,u,a,b,c))
    xt=[iv.mpf(float(v)) for v in u]                 # exact midpoints (doubles)
    X=[iv.mpf([float(v)-r,float(v)+r]) for v in u]
    Fx=F_iv(Tiv,xt,a,b,c); JX=J_iv(Tiv,X,a,b,c)
    Yi=[[iv.mpf(float(Y[i,j])) for j in range(N)] for i in range(N)]
    K=[]
    for i in range(N):
        t=xt[i]-sum(Yi[i][j]*Fx[j] for j in range(N))
        for j in range(N):
            m=(iv.mpf(1) if i==j else iv.mpf(0))-sum(Yi[i][l]*JX[l][j] for l in range(N))
            t+=m*(X[j]-xt[j])
        K.append(t)
    ok=all(K[i].a>X[i].a and K[i].b<X[i].b for i in range(N))
    return ok

def main(path, outdir='.'):
    d=json.load(open(path)); T=np.array(d['T'],dtype=float); a,b,c=T.shape
    Tq=np.round(T*SC).astype(np.int64); Tf=Tq/SC; Tiv=ivT(Tq.tolist())
    cn=fo3(a,b,c); rng=np.random.default_rng(12345)
    if 'seeds' in d:   # starting points supplied by the search code; only used as Newton starts
        real=[]
        for u0 in d['seeds']:
            u=newton(Tf,np.array(u0),a,b,c)
            if u is not None and np.all(np.isfinite(u)) and np.max(np.abs(F_np(Tf,u,a,b,c)))<1e-11 and abs(u[-1])>1e-12 and all(np.max(np.abs(u-w))>1e-8 for w in real): real.append(u)
        print(path,'format',(a,b,c),'FO count',cn,'Newton from supplied starts gave',len(real))
    else:
        sols=find_all(Tf,a,b,c,cn,rng)
        print(path,'format',(a,b,c),'FO count',cn,'complex solutions found',len(sols))
        real=[np.real(u) for u in sols if np.max(np.abs(np.imag(u)))<1e-9]
    print('real among them',len(real))
    def ok_root(w): return w is not None and np.all(np.isfinite(w)) and np.max(np.abs(F_np(Tf,w,a,b,c)))<1e-11
    real=[w if ok_root(w) else u for u,w in ((u,newton(Tf,u,a,b,c)) for u in real)]
    r=1e-12; okall=True
    for u in real:
        if not krawczyk(Tiv,Tf,u,a,b,c,r): okall=False; print('Krawczyk FAILED at',u)
    # disjointness of all 8 sign images of the boxes
    imgs=[]
    for u in real:
        for e in itertools.product([1,-1],repeat=3):
            v=u.copy(); v[:a]*=e[0]; v[a:a+b]*=e[1]; v[a+b:a+b+c]*=e[2]; v[-1]*=e[0]*e[1]*e[2]; imgs.append(v)
    imgs=np.array(imgs); mind=min(np.max(np.abs(imgs[i]-imgs[j])) for i in range(len(imgs)) for j in range(i))
    disjoint = mind>4*r
    verdict = okall and disjoint and len(real)==cn
    print('all boxes verified:',okall,'| min separation %.3e (need > %.1e):'%(mind,4*r),disjoint)
    print('CERTIFIED: %d distinct nondegenerate real singular tuples = FO count %d -> %s'%(len(real),cn,verdict))
    out=dict(format=[a,b,c],scale=SC,Tq=Tq.tolist(),fo_count=cn,real_certified=len(real) if okall and disjoint else None,
             verdict=bool(verdict),solutions=[u.tolist() for u in real],box_radius=r)
    os.makedirs(outdir, exist_ok=True)
    json.dump(out,open(os.path.join(outdir,os.path.basename(path).replace('.json','_cert.json')),'w'))
    return verdict, (len(real) if okall and disjoint else 0), cn
if __name__=='__main__': main(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else '.')
