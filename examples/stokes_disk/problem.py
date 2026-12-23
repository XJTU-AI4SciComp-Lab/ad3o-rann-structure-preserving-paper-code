"""All problem definitions and explicit feature helpers for this case."""
from __future__ import annotations


# --- basis.py ---
import torch
from qjet import product
from methods.ad.ad_tanh import centered_tanh_jet, FeatureBank


def clamped_scalar_jet(problem,x,bank:FeatureBank,r,order):
    return product(problem.boundary_factor_jet(x,order), centered_tanh_jet(x,bank,r,order), order)

def ad_velocity_basis(problem,x,bank,r,order=1):
    j=clamped_scalar_jet(problem,x,bank,r,order)
    z=torch.zeros_like(j[0,0]); phi=j[0,0]
    U=torch.cat((torch.stack((phi,z),2),torch.stack((z,phi),2)),dim=1)
    out={'U':U}
    if order>=1:
        gx,gy=j[1,0],j[0,1]
        G=torch.cat((torch.stack((gx,gy,z,z),2),torch.stack((z,z,gx,gy),2)),dim=1)
        out['Grad']=G.reshape(len(x),-1,2,2)
        out['div']=out['Grad'][:,:,0,0]+out['Grad'][:,:,1,1]
    return out

def ad3o_stream_basis(problem,x,bank,r,order=2):
    return clamped_scalar_jet(problem,x,bank,r,order)

def ad3o_velocity_basis(problem,x,bank,r,order=1):
    j=clamped_scalar_jet(problem,x,bank,r,order+1)
    U=torch.stack((j[0,1],-j[1,0]),dim=2)
    out={'U':U}
    if order>=1:
        xy=j.get('_xy_path',j[1,1]); yx=j.get('_yx_path',j[1,1])
        G=torch.stack((xy,j[0,2],-j[2,0],-yx),dim=2).reshape(len(x),-1,2,2)
        out['Grad']=G
        out['div']=G[:,:,0,0]+G[:,:,1,1]
    if order>=2:
        out['Lap']=torch.stack((j[2,1]+j[0,3],-j[3,0]-j[1,2]),dim=2)
    return out






# --- problem.py ---
import math
import numpy as np
import torch
from qjet import keys, product
from methods.ad.ad_tanh import direct_bias_tanh_jet
from collocation import cube_legendre

class DiskStokesProblem:
    """Problem-specific geometry and manufactured solution; no solver logic."""
    def __init__(self, nu=1e-2, truth_r0=1.0, truth_param_order=12, truth_param_chunk=512):
        self.nu=float(nu); self.truth_r0=float(truth_r0)
        self.param_pts,self.param_w = cube_legendre(int(truth_param_order),3,-1.0,1.0)
        self.param_w = self.param_w/8.0  # uniform probability measure on [-1,1]^3
        self.param_chunk=int(truth_param_chunk)


    def to(self, device):
        """Move cached parameter-quadrature tensors once; returns self."""
        self.param_pts = self.param_pts.to(device)
        self.param_w = self.param_w.to(device)
        return self

    @staticmethod
    def sample_feature_centers(rng, width):
        radius = np.sqrt(rng.random(width))
        angle = 2 * math.pi * rng.random(width)
        return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))

    @staticmethod
    def boundary_factor_jet(x, order):
        X=x[:,0,None]; Y=x[:,1,None]; d=1-X*X-Y*Y
        zero=torch.zeros_like(d)
        q={(0,0):d}
        if order>=1: q.update({(1,0):-2*X,(0,1):-2*Y})
        if order>=2: q.update({(2,0):zero-2,(1,1):zero,(0,2):zero-2})
        if order>=3: q.update({(3,0):zero,(2,1):zero,(1,2):zero,(0,3):zero})
        return product(q,q,order)  # d^2

    def exact_stream_jet(self,x,order=3):
        factor=self.boundary_factor_jet(x,order)
        acc={k:torch.zeros((len(x),1),dtype=x.dtype,device=x.device) for k in keys(order)}
        pts=self.param_pts.to(x); qw=self.param_w.to(x)
        for lo in range(0,len(pts),self.param_chunk):
            p=pts[lo:lo+self.param_chunk]; wt=qw[lo:lo+self.param_chunk]
            w=p[:,:2]*self.truth_r0; b=p[:,2]*self.truth_r0
            zeta=p[:,2]+0.3*p[:,0]-0.2*p[:,1]
            j=direct_bias_tanh_jet(x,w,b,order)
            coeff=(wt*zeta)[None,:]
            for k in acc: acc[k]+=(j[k]*coeff).sum(dim=1,keepdim=True)
        return product(factor,acc,order)

    def exact_velocity(self,x):
        j=self.exact_stream_jet(x,1)
        return torch.cat((j[0,1],-j[1,0]),dim=1)

    def forcing(self,x):
        j=self.exact_stream_jet(x,3)
        return -self.nu*torch.cat((j[2,1]+j[0,3],-(j[3,0]+j[1,2])),dim=1)

    @staticmethod
    def exact_pressure(x):
        return torch.zeros(len(x),dtype=x.dtype,device=x.device)

    @staticmethod
    def exact_pressure_gradient(x):
        return torch.zeros((len(x),2),dtype=x.dtype,device=x.device)










