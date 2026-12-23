"""Local AD3O processor: explicit divergence-form field assembly."""
import torch
from qjet import log_distance_jet_2d

def log_basis_jet(points, sources, order=2):
    return log_distance_jet_2d(points, sources, order)

def process(jet):
    """Build a block-diagonal vector field and its divergence from a jet."""
    v=jet['v']; z=torch.zeros_like(v)
    U=torch.cat((torch.stack((v,z),-1),torch.stack((z,v),-1)),1)
    return {'U':U, 'div':torch.cat((jet['x'],jet['y']),1)}
