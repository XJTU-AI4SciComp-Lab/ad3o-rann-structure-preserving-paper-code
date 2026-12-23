"""ADSP stream-function method with explicit derivatives."""
import torch
from qjet import tanh_from_linear
METHOD = "ADSP-tanh-div"

def centered_tanh_jet(x, bank, scale, order=3):
    """Local explicit tanh jet for the divergence-free stream function."""
    r=torch.as_tensor(scale,device=x.device,dtype=x.dtype).reshape(-1,2)
    if r.shape[0]==1: r=r.expand(bank.width,-1)
    elif r.shape[0]==2:
        n=bank.width//2; r=torch.cat((r[:1].expand(n,-1),r[1:].expand(bank.width-n,-1)))
    else: raise ValueError('scale must have shape (2,) or (2,2)')
    w=bank.directions.to(x)*r; z=x@w.T-(w*bank.centers.to(x)).sum(1)
    return tanh_from_linear(z,w[:,0][None,:],w[:,1][None,:],order)

def stream_jet(x, bank, scale, order=3):
    return centered_tanh_jet(x, bank, scale, order)

def field_from_stream(jet):
    U=torch.stack((jet[(0,1)],-jet[(1,0)]),-1)
    return {"U":U, "div": jet[(1,1)]-jet[(1,1)]}
