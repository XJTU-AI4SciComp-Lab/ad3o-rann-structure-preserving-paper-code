"""Reusable scalar-potential fit for numerical harmonic fields."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import time
import torch
import numpy as np
from scipy.linalg import lstsq as scipy_lstsq
from linear_solver import ridge_least_squares, ridge_objective

# Version 5 uses a summed adaptive objective, including auxiliary fits.
ALGORITHM_VERSION = 5


def harmonic_least_squares(A: torch.Tensor, b: torch.Tensor, ridge: float = 0.0,
                           solver: str = 'torch', rcond: float = 1e-12):
    """Solve scalar or multi-output harmonic fitting systems consistently."""
    with torch.no_grad():
        if ridge > 0:
            eye=torch.eye(A.shape[1],device=A.device,dtype=A.dtype)
            zeros=torch.zeros((A.shape[1],)+b.shape[1:],device=b.device,dtype=b.dtype)
            A=torch.cat((A,torch.sqrt(A.new_tensor(ridge))*eye)); b=torch.cat((b,zeros))
        if solver == 'scipy-gelsd':
            x,_,rank,s=scipy_lstsq(A.detach().cpu().numpy(),b.detach().cpu().numpy(),cond=rcond,lapack_driver='gelsd')
            coeff=torch.from_numpy(np.asarray(x)).to(device=A.device,dtype=A.dtype)
            cond=float(s[0]/s[-1]) if len(s) and s[-1]>0 else float('inf')
        elif solver == 'torch-svd' or (solver == 'torch' and A.is_cuda):
            U,s,Vh=torch.linalg.svd(A,full_matrices=False)
            keep=s>rcond*s[0]
            projected=U.mT@b
            if b.ndim == 1:
                scaled=torch.zeros_like(projected);scaled[keep]=projected[keep]/s[keep]
            else:
                scaled=torch.zeros_like(projected);scaled[keep]=projected[keep]/s[keep,None]
            coeff=Vh.mT@scaled;rank=int(keep.sum())
            cond=float((s[0]/s[-1]).cpu()) if len(s) and s[-1]>0 else float('inf')
        elif solver in ('torch','torch-gelsd'):
            if solver == 'torch-gelsd' and A.is_cuda:
                raise ValueError('torch-gelsd requires CPU tensors')
            answer=torch.linalg.lstsq(A,b,driver='gelsd',rcond=rcond)
            coeff=answer.solution; rank=int(answer.rank) if answer.rank.numel() else min(A.shape)
            s=answer.singular_values
            cond=float((s[0]/s[-1]).cpu()) if len(s) and s[-1]>0 else float('inf')
        else:
            raise ValueError(f'unknown least-squares solver: {solver}')
        if not torch.isfinite(coeff).all():
            raise FloatingPointError('least-squares solution contains nonfinite coefficients')
    return coeff,int(rank),cond


@dataclass
class HarmonicPotential:
    source: object
    coefficients: torch.Tensor
    metadata: dict | None = None

    @property
    def device(self):
        return self.coefficients.device

    @property
    def dtype(self):
        return self.coefficients.dtype

    def jet(self, points: torch.Tensor, order: int = 3):
        """Evaluate a constant plus source potentials and their derivatives."""
        raw = self.source.jet(points, order)
        return {
            key: value @ self.coefficients[1:] + (self.coefficients[0] if key == 'v' else 0)
            for key, value in raw.items()
        }


def fit_harmonic_potential(
    source,
    boundary_points: torch.Tensor,
    boundary_values: torch.Tensor,
    initial_raw: torch.Tensor,
    decode_parameters: Callable[[torch.Tensor], torch.Tensor],
    *,
    steps: int,
    lr: float,
    ridge: float,
    boundary_weight: float = 1.0,
):
    """Fit a harmonic scalar potential to prescribed boundary values.

    The caller supplies a source family whose potentials are harmonic in its
    domain. Geometry, source locations, and boundary data stay with the case.
    """
    if boundary_weight <= 0 or ridge < 0 or steps < 0:
        raise ValueError('boundary_weight must be positive; ridge and steps must be nonnegative')
    started = time.perf_counter()
    raw = initial_raw.detach().clone().requires_grad_(True)
    target = boundary_values.to(boundary_points)
    optimizer = torch.optim.Adam([raw], lr=lr)
    best = None
    history = []

    def system():
        values = source.jet(boundary_points, 0)['v']
        ones = torch.ones((len(boundary_points), 1), dtype=values.dtype, device=values.device)
        design = torch.cat((ones, values), dim=1)
        return boundary_weight * design, boundary_weight * target

    for step in range(steps + 1):
        parameters = decode_parameters(raw)
        source.set_p(parameters)
        design, rhs = system()
        coefficients = ridge_least_squares(design.detach(), rhs.detach(), ridge)
        residual = design @ coefficients - rhs
        loss = ridge_objective(residual, coefficients, ridge)
        value = float(loss.detach())
        history.append({'step': step, 'objective': value, 'parameters': parameters.detach().cpu().tolist()})
        if best is None or value < best[0]:
            best = (value, raw.detach().clone(), step)
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    source.set_p(decode_parameters(best[1]).detach())
    design, rhs = system()
    coefficients = ridge_least_squares(design.detach(), rhs.detach())
    info = {
        'best_step': best[2], 'best_objective': best[0],
        'matrix_shape': list(design.shape),
        'fit_time': time.perf_counter() - started,
    }
    return HarmonicPotential(source, coefficients.detach()), history, info



