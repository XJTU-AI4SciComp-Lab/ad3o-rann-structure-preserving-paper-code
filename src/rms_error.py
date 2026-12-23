"""RMS aggregation for an already computed error sequence."""
import torch

def rms(values):
    x = torch.as_tensor(values, dtype=torch.get_default_dtype())
    return torch.sqrt(torch.mean(x.square()))




