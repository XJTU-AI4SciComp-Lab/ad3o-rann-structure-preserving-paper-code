"""AD3O tanh divergence processor with explicit jets."""
import torch
from qjet import tanh_from_linear

def basis_jet(points, weights, bias, order=2):
    w=torch.as_tensor(weights,device=points.device,dtype=points.dtype)
    b=torch.as_tensor(bias,device=points.device,dtype=points.dtype)
    z=points@w.T+b[None,:]
    return tanh_from_linear(z,w[:,0][None,:],w[:,1][None,:],order)

def process(jet):
    z=torch.zeros_like(jet['v'])
    U=torch.cat((torch.stack((jet['v'],z),-1),torch.stack((z,jet['v']),-1)),1)
    div=torch.cat((jet['x'],jet['y']),1)
    return {'U':U,'div':div}




