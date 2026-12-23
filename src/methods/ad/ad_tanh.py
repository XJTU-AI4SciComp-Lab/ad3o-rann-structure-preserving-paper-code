"""Componentwise AD tanh basis and explicit Cartesian derivatives."""
from __future__ import annotations
import math
from dataclasses import dataclass
from collections.abc import Callable
import numpy as np
import torch
from qjet import tanh_from_linear
METHOD="AD-tanh"
@dataclass(frozen=True)
class FeatureBank:
    directions: torch.Tensor   # (m,2), fixed reference w^(0)
    centers: torch.Tensor      # (m,2), fixed reference b^(0) as centers

    @property
    def width(self) -> int:
        return int(self.directions.shape[0])

def sample_centered_tanh_bank(width: int, seed: int, low: float=-1.0, high: float=1.0,
                              device=None, center_sampler: Callable | None = None, dtype=None) -> FeatureBank:
    """Sample fixed reference directions and centers once; independent of r."""
    rng = np.random.default_rng(seed)
    dtype = dtype or torch.get_default_dtype()
    w0 = torch.tensor(rng.uniform(low, high, size=(width,2)), dtype=dtype, device=device)
    centers = rng.uniform(low, high, size=(width,2)) if center_sampler is None else center_sampler(rng, width)
    c0 = torch.as_tensor(centers, dtype=dtype, device=device)
    if c0.shape != (width, 2):
        raise ValueError('center sampler must return an (m, 2) array')
    return FeatureBank(w0, c0)

def centered_tanh_jet(x: torch.Tensor, bank: FeatureBank, r: torch.Tensor, order: int,
                      swap_half: bool = False):
    """Centered tanh features with one scale, swapped halves, or two scale groups."""
    r = r.to(x).reshape(-1, 2)
    if r.shape[0] not in (1, 2):
        raise ValueError('r must have shape (2,) or (2,2)')
    if r.shape[0] == 2:
        first = bank.width // 2
        scales = torch.cat((r[0:1].expand(first, -1),
                            r[1:2].expand(bank.width-first, -1)))
    elif swap_half:
        scales = r
        first = (bank.width + 1) // 2
        scales = torch.cat((scales.expand(first, -1),
                            scales.flip(1).expand(bank.width - first, -1)))
    else:
        scales = r
    z, scaled = _centered_linear_input(x, bank, scales)
    return tanh_from_linear(z, scaled[:,0][None,:], scaled[:,1][None,:], order)

def _centered_linear_input(x, bank, scales):
    scaled = bank.directions.to(x) * scales
    centers = bank.centers.to(x)
    return x @ scaled.T - (scaled * centers).sum(dim=1)[None, :], scaled

def direct_bias_tanh_jet(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, order: int):
    """tanh(w^T x+b), used for deterministic parameter-integral truth evaluation."""
    w = w.to(x); b = b.to(x)
    z = x @ w.T + b[None,:]
    return tanh_from_linear(z, w[:,0][None,:], w[:,1][None,:], order)

def tanh_derivatives(z: torch.Tensor, order: int = 3):
    """Derivatives of ``tanh(z)`` with respect to its scalar argument."""
    if order not in (0, 1, 2, 3):
        raise ValueError('order must be 0, 1, 2, or 3')
    value = torch.tanh(z)
    out = [value]
    if order >= 1:
        d1 = 1 - value.square(); out.append(d1)
    if order >= 2:
        out.append(-2 * value * d1)
    if order >= 3:
        out.append(d1 * (6 * value.square() - 2))
    return tuple(out)

def linear_tanh_jet_2d(z: torch.Tensor, weights: torch.Tensor, order: int = 3):
    """Explicit 2-D derivatives of tanh of an affine coordinate."""
    derivatives = tanh_derivatives(z, order)
    wx, wy = weights[:, 0][None, :], weights[:, 1][None, :]
    out = {'v': derivatives[0]}
    if order >= 1:
        out.update(x=derivatives[1]*wx, y=derivatives[1]*wy)
    if order >= 2:
        # Keep the two mixed-derivative paths computationally independent.
        # Reusing one ``wx*wy`` product can make curl/divergence diagnostics
        # appear exactly zero by construction.
        out.update(xx=derivatives[2]*wx.square(),
                   xy=torch.mul(torch.mul(derivatives[2], wx), wy),
                   yx=torch.mul(torch.mul(derivatives[2], wy), wx),
                   yy=derivatives[2]*wy.square())
    if order >= 3:
        out.update(xxx=derivatives[3]*wx**3, xxy=derivatives[3]*wx.square()*wy,
                   xyy=derivatives[3]*wx*wy.square(), yyy=derivatives[3]*wy**3)
    return out

def basis_jet(x, weights, bias, scale=1.0, order=2):
    """Evaluate affine tanh features for a method-level parameterization."""
    w=torch.as_tensor(weights,device=x.device,dtype=x.dtype)
    b=torch.as_tensor(bias,device=x.device,dtype=x.dtype)
    s=torch.as_tensor(scale,device=x.device,dtype=x.dtype)
    w=w*s.reshape(1,-1) if s.numel()==1 else w*s
    return direct_bias_tanh_jet(x, w, b, order)

