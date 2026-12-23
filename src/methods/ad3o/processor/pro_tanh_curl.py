"""AD3O tanh curl processor with explicit jets."""
import torch
from qjet import tanh_from_linear

def basis_jet(points, weights, bias, order=2):
    w=torch.as_tensor(weights,device=points.device,dtype=points.dtype)
    b=torch.as_tensor(bias,device=points.device,dtype=points.dtype)
    z=points@w.T+b[None,:]
    return tanh_from_linear(z,w[:,0][None,:],w[:,1][None,:],order)

def process(jet):
    U=torch.stack((jet['y'],-jet['x']),-1)
    curl=-(jet['xx']+jet['yy'])
    return {'U':U,'curl':curl}




