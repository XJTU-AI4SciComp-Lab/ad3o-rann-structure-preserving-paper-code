"""Field-local AD3O processor: explicit curl field assembly."""
import torch

def process(jet):
    """Build the rotated gradient and scalar curl from explicit derivatives."""
    return {'U':torch.stack((jet['y'],-jet['x']),-1),
            'curl':-(jet['xx']+jet['yy'])}
