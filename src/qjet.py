"""Explicit boundary-factor jet interface.

A problem supplies an implementation of ``jet(x, order)``.  Method modules
consume this interface and never differentiate Q with autograd.
"""
from dataclasses import dataclass
from typing import Protocol, Any

class QJet(Protocol):
    def jet(self, x: Any, order: int):
        ...

def require_qjet(q, x, order):
    if q is None or not hasattr(q, "jet"):
        raise TypeError("a problem must provide an explicit Q jet")
    return q.jet(x, int(order))

@dataclass(frozen=True)
class ExplicitJet:
    values: dict
    def jet(self, x, order):
        return self.values[int(order)]

import math
from typing import Dict, Tuple
import torch

Key = Tuple[int, int]
ALL_KEYS = ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3))

def keys(order: int):
    return [k for k in ALL_KEYS if sum(k) <= order]

def product(a: Dict[Key, torch.Tensor], b: Dict[Key, torch.Tensor], order: int):
    out = {}
    for i, j in keys(order):
        out[i,j] = sum(
            math.comb(i,k) * math.comb(j,l) * a[k,l] * b[i-k,j-l]
            for k in range(i+1) for l in range(j+1)
        )
    if order >= 2 and (1, 1) in out:
        # Independent arithmetic paths used by structural diagnostics.
        t0=a[1,1]*b[0,0]; t1=a[1,0]*b[0,1]
        t2=a[0,1]*b[1,0]; t3=a[0,0]*b[1,1]
        out['_xy_path']=((t0+t1)+t2)+t3
        out['_yx_path']=(t3+t2)+(t1+t0)
    return out

def tanh_from_linear(z, zx, zy, order: int):
    """Explicit Cartesian derivatives of tanh(z) for affine z(x,y)."""
    t = torch.tanh(z)
    out = {(0,0): t}
    if order == 0:
        return out
    h1 = 1.0 - t*t
    out[1,0] = h1*zx
    out[0,1] = h1*zy
    if order == 1:
        return out
    h2 = -2.0*t*h1
    out[2,0] = h2*zx*zx
    out[1,1] = h2*zx*zy
    out[0,2] = h2*zy*zy
    if order == 2:
        return out
    h3 = h1*(6.0*t*t - 2.0)
    out[3,0] = h3*zx**3
    out[2,1] = h3*zx*zx*zy
    out[1,2] = h3*zx*zy*zy
    out[0,3] = h3*zy**3
    return out

import math
import torch

JET_KEYS = ('v','x','y','xx','xy','yx','yy','xxx','xxy','xyy','yyy')

def constant_jet(value, like):
    z=torch.zeros_like(like)
    return {'v':z+value,'x':z,'y':z,'xx':z,'xy':z,'yx':z,'yy':z,'xxx':z,'xxy':z,'xyy':z,'yyy':z}

def coordinate_jet(x, axis):
    z=torch.zeros_like(x[:,0]);o=constant_jet(0.,z);o['v']=x[:,axis]
    if axis==0:o['x']=torch.ones_like(z)
    else:o['y']=torch.ones_like(z)
    return o

def add_jet(*jets):
    return {k:sum(j[k] for j in jets) for k in JET_KEYS}

def scale_jet(a, c):
    return {k:c*a[k] for k in JET_KEYS}

def unary_jet(a, f0, f1, f2, f3):
    # Exact multivariate chain rule through third order for f(a(x,y)).
    o={'v':f0}
    o['x']=f1*a['x'];o['y']=f1*a['y']
    o['xx']=f2*a['x']*a['x']+f1*a['xx']
    o['xy']=f2*a['x']*a['y']+f1*a['xy']
    o['yx']=f2*a['y']*a['x']+f1*a['yx']
    o['yy']=f2*a['y']*a['y']+f1*a['yy']
    o['xxx']=f3*a['x']**3+3*f2*a['x']*a['xx']+f1*a['xxx']
    o['xxy']=f3*a['x']*a['x']*a['y']+f2*(a['xx']*a['y']+2*a['xy']*a['x'])+f1*a['xxy']
    o['xyy']=f3*a['x']*a['y']*a['y']+f2*(a['yy']*a['x']+2*a['xy']*a['y'])+f1*a['xyy']
    o['yyy']=f3*a['y']**3+3*f2*a['y']*a['yy']+f1*a['yyy']
    return o

def exp_jet(a):
    e=torch.exp(a['v']);return unary_jet(a,e,e,e,e)

def sin_jet(a):
    v=a['v'];return unary_jet(a,torch.sin(v),torch.cos(v),-torch.sin(v),-torch.cos(v))

def cos_jet(a):
    v=a['v'];return unary_jet(a,torch.cos(v),-torch.sin(v),-torch.cos(v),torch.sin(v))

def power_jet(a, p):
    v=a['v'];f0=v**p;f1=p*v**(p-1);f2=p*(p-1)*v**(p-2) if p>=2 else torch.zeros_like(v);f3=p*(p-1)*(p-2)*v**(p-3) if p>=3 else torch.zeros_like(v)
    return unary_jet(a,f0,f1,f2,f3)

def product_jet(a, b):
    o = {}
    o['v']=a['v']*b['v']; o['x']=a['x']*b['v']+a['v']*b['x']; o['y']=a['y']*b['v']+a['v']*b['y']
    o['xx']=a['xx']*b['v']+2*a['x']*b['x']+a['v']*b['xx']
    o['xy']=a['xy']*b['v']+a['x']*b['y']+a['y']*b['x']+a['v']*b['xy']
    o['yx']=a['yx']*b['v']+a['y']*b['x']+a['x']*b['y']+a['v']*b['yx']
    o['yy']=a['yy']*b['v']+2*a['y']*b['y']+a['v']*b['yy']
    o['xxx']=a['xxx']*b['v']+3*a['xx']*b['x']+3*a['x']*b['xx']+a['v']*b['xxx']
    o['xxy']=a['xxy']*b['v']+a['xx']*b['y']+2*a['xy']*b['x']+2*a['x']*b['xy']+a['y']*b['xx']+a['v']*b['xxy']
    o['xyy']=a['xyy']*b['v']+a['yy']*b['x']+2*a['xy']*b['y']+2*a['y']*b['xy']+a['x']*b['yy']+a['v']*b['xyy']
    o['yyy']=a['yyy']*b['v']+3*a['yy']*b['y']+3*a['y']*b['yy']+a['v']*b['yyy']
    return o


def log_distance_jet_2d(x, sources, order=3):
    """Explicit derivatives of log|x-s| through third order."""
    dx=x[:,None,0]-sources[None,:,0]; dy=x[:,None,1]-sources[None,:,1]
    r2=dx.square()+dy.square(); z=torch.complex(dx,dy)
    out={'v': .5*torch.log(r2)}
    names={1:('x','y'),2:('xx','xy','yy'),3:('xxx','xxy','xyy','yyy')}
    for n in range(1, order+1):
        coefficient=(((-1)**(n-1))*math.factorial(n-1)/z**n)
        for j,key in enumerate(names[n]): out[key]=(coefficient*(1j**j)).real
    if order >= 2:
        r4=r2.square()
        out['xy']=torch.div(-2.0*dx*dy,r4); out['yx']=torch.div(-2.0*dy*dx,r4)
    return out

log_jet = log_distance_jet_2d






