"""All problem definitions and explicit feature helpers for this case."""
from __future__ import annotations


# --- analytic.py ---
"""Analytic spatial jets and periodic partition derivatives for Brinkman."""
import math
import numpy as np
import torch
from methods.adsp.coordinate_jets import periodic_tanh_jet_2d
KEYS=((0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3))
def keys(order): return [k for k in KEYS if sum(k)<=order]
def product(a,b,order):
    out={(i,j):sum(math.comb(i,k)*math.comb(j,l)*a[k,l]*b[i-k,j-l]
                   for k in range(i+1) for l in range(j+1)) for i,j in keys(order)}
    if order >= 2:
        # Same mixed derivative assembled with opposite product grouping and
        # summation order.  These paths are used only for diagnostics.
        t=(a[1,1]*b[0,0], a[1,0]*b[0,1], a[0,1]*b[1,0], a[0,0]*b[1,1])
        out['_xy_path']=((t[0]+t[1])+t[2])+t[3]
        out['_yx_path']=(t[3]+t[2])+(t[1]+t[0])
    return out
periodic_jet = periodic_tanh_jet_2d
def gauss_1d(n, *, device='cpu', dtype=None):
    """Gauss-Legendre nodes and weights mapped from [-1,1] to [0,1]."""
    if n < 1: raise ValueError('Gauss order must be positive')
    q,w=np.polynomial.legendre.leggauss(n)
    dtype=torch.get_default_dtype() if dtype is None else dtype
    return (torch.as_tensor((q+1)/2,dtype=dtype,device=device),
            torch.as_tensor(w/2,dtype=dtype,device=device))


def gauss(n, *, device='cpu', dtype=None):
    """Tensor Gauss quadrature on the periodic unit square."""
    q,w=gauss_1d(n,device=device,dtype=dtype)
    X,Y=torch.meshgrid(q,q,indexing='ij');WX,WY=torch.meshgrid(w,w,indexing='ij')
    return torch.stack((X.flatten(),Y.flatten()),1),(WX*WY).flatten()

def trig_jet(x,modes,order):
    return {k:sum(a*(2*math.pi*i)**k[0]*(2*math.pi*j)**k[1]*torch.sin(2*math.pi*(i*x[:,0]+j*x[:,1])+p+sum(k)*math.pi/2)
                  for a,i,j,p in modes) for k in keys(order)}
def partition(x,i,j,delta,order):
    if not 0<delta<.25:raise ValueError('periodic overlap delta must be in (0,.25)')
    def bump(t,c):
        a=math.sin(math.pi*(.25+delta))**2;v=t-c;s=1-torch.sin(math.pi*v)**2/a
        inside=s>0;ss=torch.where(inside,s,torch.ones_like(s));f=torch.where(inside,torch.exp(-1/ss),torch.zeros_like(s))
        out=[f]
        if order==0:return out
        s1=-math.pi*torch.sin(2*math.pi*v)/a;h1=s1/ss**2;out.append(f*h1)
        if order==1:return out
        s2=-2*math.pi**2*torch.cos(2*math.pi*v)/a;h2=s2/ss**2-2*s1*s1/ss**3;out.append(f*(h2+h1*h1))
        if order==2:return out
        s3=4*math.pi**3*torch.sin(2*math.pi*v)/a;h3=s3/ss**2-6*s1*s2/ss**3+6*s1**3/ss**4
        out.append(f*(h3+3*h1*h2+h1**3));return out
    def eta(t,index):
        bs=[bump(t,c) for c in (.25,.75)];s=[bs[0][k]+bs[1][k] for k in range(order+1)];iv=[1/s[0]]
        if order>=1:iv.append(-s[1]/s[0]**2)
        if order>=2:iv.append(2*s[1]**2/s[0]**3-s[2]/s[0]**2)
        if order>=3:iv.append(-6*s[1]**3/s[0]**4+6*s[1]*s[2]/s[0]**3-s[3]/s[0]**2)
        return [sum(math.comb(k,l)*bs[index][l]*iv[k-l] for l in range(k+1)) for k in range(order+1)]
    a=eta(x[:,0],i);b=eta(x[:,1],j)
    return {(k,l):(a[k]*b[l])[:,None] for k,l in keys(order)}
def vector_from_stream(j,grad=False,lap=False):
    out={'U':torch.stack((j[0,1],-j[1,0]),2)}
    if grad:
        xy=j.get('_xy_path',j[1,1]); yx=j.get('_yx_path',j[1,1])
        out['Grad']=torch.stack((xy,j[0,2],-j[2,0],-yx),2).reshape(len(j[0,0]),-1,2,2)
        out['div']=out['Grad'][:,:,0,0]+out['Grad'][:,:,1,1]
    if lap:out['Lap']=torch.stack((j[2,1]+j[0,3],-j[3,0]-j[1,2]),2)
    return out







# --- features.py ---
"""Periodic global/local velocity and pressure bases with analytic derivatives."""
import torch
from methods.adsp.coordinate_jets import periodic_tanh_jet_2d, periodic_embedding_2d

METHODS=('AD-RaNN','ADSP-RaNN','AD3O-RaNN','AD3O-RaNN-phi','AD3O-RaNN-u')
def mother(m,seed,device='cpu'):
    g=torch.Generator().manual_seed(seed)
    return (2*torch.rand(m,4,generator=g)-1).to(device),(2*torch.rand(m,generator=g)-1).to(device)
def feature(x,pair,r,order,embedding=None):
    W,b=pair;scale=torch.stack((r[0],r[0],r[1],r[1]))
    return periodic_tanh_jet_2d(x,W*scale,b*r.mean(),order,embedding)
def training_cache(x,method,delta):
    cache={'embedding':periodic_embedding_2d(x,3)}
    if method.endswith(('-phi','-u')):
        cache['partitions']=[partition(x,k//2,k%2,delta,3) for k in range(4)]
    return cache
def blocks(x,pairs,r,method,delta,order=2,*,need_grad=True,need_div=True,cache=None):
    local=method.endswith(('-phi','-u'));out=[]
    if method=='AD-RaNN':
        q=feature(x,pairs[0],r[0],order,None if cache is None else cache['embedding']);z=torch.zeros_like(q[0,0])
        U=torch.cat((torch.stack((q[0,0],z),2),torch.stack((z,q[0,0]),2)),1)
        v={'U':U}
        if order>=1 and need_grad:
            g1=torch.stack((q[1,0],q[0,1],z,z),2).reshape(len(x),-1,2,2)
            g2=torch.stack((z,z,q[1,0],q[0,1]),2).reshape(len(x),-1,2,2)
            v['Grad']=torch.cat((g1,g2),1)
        if order>=1 and need_div:
            v['div']=torch.cat((q[1,0],q[0,1]),1)
        if order>=2:
            L=q[2,0]+q[0,2];v['Lap']=torch.cat((torch.stack((L,z),2),torch.stack((z,L),2)),1)
        return v
    for k,pair in enumerate(pairs):
        q=feature(x,pair,r[k],order+1,None if cache is None else cache['embedding'])
        if method.endswith('-phi'):
            q=product((partition(x,k//2,k%2,delta,order+1) if cache is None else cache['partitions'][k]),q,order+1)
        v=vector_from_stream(q,grad=order>=1 and need_grad,lap=order>=2)
        if not need_div:v.pop('div',None)
        if order>=1 and need_div and 'div' not in v:
            v['div']=q.get('_xy_path',q[1,1])-q.get('_yx_path',q[1,1])
        if method.endswith('-u'):
            c=partition(x,k//2,k%2,delta,order) if cache is None else cache['partitions'][k]
            if order>=1 and need_grad:
                dc=torch.stack((c[1,0],c[0,1]),2)
                v['Grad']=c[0,0][:,:,None,None]*v['Grad']+v['U'][:,:,:,None]*dc[:,:,None,:]
            v['U']=c[0,0][:,:,None]*v['U']
            if order>=1 and need_div:
                v['div']=c[1,0]*q[0,1]-c[0,1]*q[1,0]+c[0,0]*v['div']
            if order>=2:
                lc=c[2,0]+c[0,2]
                l1=c[0,0]*(q[2,1]+q[0,3])+2*(c[1,0]*q[1,1]+c[0,1]*q[0,2])+lc*q[0,1]
                l2=-(c[0,0]*(q[3,0]+q[1,2])+2*(c[1,0]*q[2,0]+c[0,1]*q[1,1])+lc*q[1,0])
                v['Lap']=torch.stack((l1,l2),2)
        out.append(v)
    result={key:torch.cat([v[key] for v in out],1) for key in ('U','Grad','div','Lap') if key in out[0]}
    if method.startswith('AD3O'):
        H=torch.eye(2,device=x.device,dtype=x.dtype).expand(len(x),2,2)
        result['U']=torch.cat((result['U'],H),1)
        if order>=1 and need_grad:
            # The two harmonic basis vectors are spatial constants.
            result['Grad']=torch.cat((result['Grad'],x.new_zeros((len(x),2,2,2))),1)
        if order>=1 and need_div:
            result['div']=torch.cat((result['div'],x.new_zeros((len(x),2))),1)
        if order>=2:result['Lap']=torch.cat((result['Lap'],x.new_zeros((len(x),2,2))),1)
    return result







# --- problem.py ---
"""Analytic periodic transition layers, independent of the numerical partition.

psi = A * S(x-shift_x) * S(y-shift_y),
S(t) = sin(2*pi*t) / sqrt(epsilon**2 + sin(2*pi*t)**2).
No local windows, partition operators, or random features enter this truth.
"""
import math
import torch

CASE_NAME = 'periodic_analytic_layers_v2'
EPSILON = .45
SHIFT = (.02, -.015)
AMPLITUDE = .12
HARMONIC = (1., -.75)
PMODES = ((.70,1,-2,.25), (.35,3,2,-.60))


def profile_jet(t, shift):
    """S and its first three spatial derivatives, by the analytic chain rule."""
    phase = 2*math.pi*(t-shift)
    z = torch.sin(phase)
    z1 = 2*math.pi*torch.cos(phase)
    z2 = -(2*math.pi)**2*z
    z3 = -(2*math.pi)**2*z1
    d = EPSILON**2 + z*z
    value = z/d.sqrt()
    v1 = EPSILON**2/d**1.5
    v2 = -3*EPSILON**2*z/d**2.5
    v3 = 3*EPSILON**2*(4*z*z-EPSILON**2)/d**3.5
    return (value, v1*z1, v2*z1*z1+v1*z2,
            v3*z1**3+3*v2*z1*z2+v1*z3)


def stream_jet(x, order=3):
    ex = profile_jet(x[:,0], SHIFT[0])
    ey = profile_jet(x[:,1], SHIFT[1])
    return {(i,j): AMPLITUDE*ex[i]*ey[j] for i,j in keys(order)}


def exact(x, alpha=1., nu=.01):
    j = stream_jet(x)
    p = trig_jet(x, PMODES, 1)
    u = torch.stack((j[0,1]+HARMONIC[0], -j[1,0]+HARMONIC[1]), 1)
    lap = torch.stack((j[2,1]+j[0,3], -j[3,0]-j[1,2]), 1)
    forcing = alpha*u-nu*lap+torch.stack((p[1,0],p[0,1]), 1)
    return u, p[0,0], forcing








