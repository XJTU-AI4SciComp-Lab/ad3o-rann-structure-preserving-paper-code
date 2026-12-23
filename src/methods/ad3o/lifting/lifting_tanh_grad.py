"""AD3O tanh-gradient lifting with explicit Q product rules."""
import torch
from qjet import product, tanh_from_linear
METHOD = "AD3O-tanh-grad"

def tanh_feature_jet(points, weights, bias, order=3):
    w=torch.as_tensor(weights,device=points.device,dtype=points.dtype)
    b=torch.as_tensor(bias,device=points.device,dtype=points.dtype)
    z=points@w.T+b[None,:]
    return tanh_from_linear(z,w[:,0][None,:],w[:,1][None,:],order)

def lift(qjet, feature_jet, order=2):
    return product(qjet, feature_jet, order)
