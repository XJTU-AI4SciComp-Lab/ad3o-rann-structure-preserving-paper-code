"""ADSP coordinate and periodic explicit jets."""
from __future__ import annotations
import math
import torch
from qjet import tanh_from_linear

def tanh_derivatives(z, order=3):
    t=torch.tanh(z); out=[t]
    if order>=1: out.append(1-t*t)
    if order>=2: out.append(-2*t*out[1])
    if order>=3: out.append(out[1]*(6*t*t-2))
    return tuple(out)

def log_distance_jet_2d(x: torch.Tensor, sources: torch.Tensor, order: int = 3):
    """Explicit derivatives of ``log|x-s|`` for arbitrary source points."""
    if order not in (0, 1, 2, 3):
        raise ValueError('order must be 0, 1, 2, or 3')
    dx=x[:,None,0]-sources[None,:,0]; dy=x[:,None,1]-sources[None,:,1]
    r2=dx.square()+dy.square(); z=torch.complex(dx,dy)
    out={'v': .5*torch.log(r2)}
    names={1:('x','y'), 2:('xx','xy','yy'), 3:('xxx','xxy','xyy','yyy')}
    for n in range(1, order+1):
        coefficient=(((-1)**(n-1))*math.factorial(n-1)/z**n)
        for j,key in enumerate(names[n]): out[key]=(coefficient*(1j**j)).real
    if order >= 2:
        r4=r2.square()
        out['xy']=torch.div(torch.mul(torch.mul(-2.0, dx), dy), r4)
        out['yx']=torch.div(torch.mul(torch.mul(-2.0, dy), dx), r4)
        # Independent arithmetic order for diagnostics; the regular entries
        # are retained for the analytic jet API.
        out['xy_path']=(-2.0 * (dx * dy)) / r4
        out['yx_path']=((-2.0 * dy) * dx) / r4
        out['lap_path_xx']=((dy * dy) - (dx * dx)) / r4
        out['lap_path_yy']=((dx * dx) - (dy * dy)) / r4
    return out

def periodic_embedding_2d(x: torch.Tensor, order: int = 3):
    """Precompute the periodic coordinate embedding and its pure derivatives."""
    t=2*math.pi*x; s=torch.sin(t); c=torch.cos(t)
    embedded=torch.stack((s[:,0],c[:,0],s[:,1],c[:,1]),1)
    dx={}; dy={}
    for n in range(1,order+1):
        factor=(2*math.pi)**n
        dx[n]=factor*torch.stack((torch.sin(t[:,0]+n*math.pi/2),
                                  torch.cos(t[:,0]+n*math.pi/2)),1)
        dy[n]=factor*torch.stack((torch.sin(t[:,1]+n*math.pi/2),
                                  torch.cos(t[:,1]+n*math.pi/2)),1)
    return embedded,dx,dy

def periodic_tanh_jet_2d(x: torch.Tensor, weights: torch.Tensor,
                          bias: torch.Tensor, order: int = 3, embedding=None):
    """Tanh features on the periodic sine/cosine embedding of the unit square."""
    if order not in (0, 1, 2, 3):
        raise ValueError('order must be 0, 1, 2, or 3')
    embedded,dx,dy = periodic_embedding_2d(x,order) if embedding is None else embedding
    zero=torch.zeros((len(x),len(weights)),device=x.device,dtype=x.dtype)
    affine={(i,j):zero for i in range(order+1) for j in range(order+1-i)}
    affine[0,0]=embedded@weights.T+bias
    for n in range(1,order+1):
        affine[n,0]=dx[n]@weights[:,:2].T
        affine[0,n]=dy[n]@weights[:,2:].T
    value,d1,*rest=tanh_derivatives(affine[0,0],max(1,order))
    out={(0,0):value}
    if order>=1: out.update({(1,0):d1*affine[1,0],(0,1):d1*affine[0,1]})
    if order>=2:
        d2=rest[0]
        out.update({(2,0):d2*affine[1,0]**2+d1*affine[2,0],
                    (1,1):d2*affine[1,0]*affine[0,1],
                    (0,2):d2*affine[0,1]**2+d1*affine[0,2]})
        # Keep two independently assembled mixed-derivative paths for
        # divergence diagnostics.  The ordinary jet remains unchanged.
        out['_xy_path'] = d2 * (affine[1,0] * affine[0,1])
        out['_yx_path'] = (d2 * affine[0,1]) * affine[1,0]
    if order>=3:
        d3=rest[1]
        ax,ay=affine[1,0],affine[0,1]
        out.update({(3,0):d3*ax**3+3*d2*ax*affine[2,0]+d1*affine[3,0],
                    (2,1):d3*ax*ax*ay+d2*(affine[2,0]*ay),
                    (1,2):d3*ax*ay*ay+d2*(affine[0,2]*ax),
                    (0,3):d3*ay**3+3*d2*ay*affine[0,2]+d1*affine[0,3]})
    return out
