"""Linear algebra entry points for the reorganized repository."""


__all__ = ["least_squares", "solve_symmetric", "ridge_least_squares", "ridge_objective"]


import math
import torch


def ridge_objective(residual: torch.Tensor, coefficients: torch.Tensor, ridge: float):
    """Sum weighted residual squares and the ridge coefficient penalty.

    No residual-count averaging is applied in any strong-form adaptive stage.
    The inner optimum is held fixed for the envelope gradient; the ridge
    penalty is still included when comparing candidate scales.
    """
    return residual.square().sum() + ridge * coefficients.detach().square().sum()


def solver_summary(compute_device, backend='torch', driver=None, solve_device=None):
    """Human-readable execution summary for experiment entry points."""
    compute = str(torch.device(compute_device))
    backend = str(backend)
    solve = str(solve_device or ('cpu' if backend.startswith('scipy') else compute))
    name = 'scipy.linalg.lstsq' if backend.startswith('scipy') else 'torch.linalg.lstsq'
    if backend == 'torch' and torch.device(solve).type == 'cuda' and driver == 'svd':
        name = 'torch.linalg.svd'
    suffix = f' | driver = {driver}' if driver else ''
    return f'device = {compute} | least squares = {name}{suffix} | solve device = {solve}'


def _svd_least_squares(A: torch.Tensor, b: torch.Tensor, rcond: float):
    """Rank-revealing least squares using truncated SVD; works on CPU and CUDA."""
    U, s, Vh = torch.linalg.svd(A, full_matrices=False)
    if s.numel() == 0:
        shape = (A.shape[1],) if b.ndim == 1 else (A.shape[1], b.shape[1])
        return torch.zeros(shape, dtype=A.dtype, device=A.device)
    cutoff = float(rcond) * s.max()
    keep = s > cutoff
    if b.ndim == 1:
        coeff = U.mT @ b
        scaled = torch.zeros_like(coeff)
        scaled[keep] = coeff[keep] / s[keep]
        return Vh.mT @ scaled
    coeff = U.mT @ b
    scaled = torch.zeros_like(coeff)
    scaled[keep, :] = coeff[keep, :] / s[keep, None]
    return Vh.mT @ scaled


def least_squares(A: torch.Tensor, b: torch.Tensor, rcond: float = 1e-12, backend: str = 'torch'):
    """Dense least squares with the same rank-truncation intent on CPU and CUDA.

    CPU uses LAPACK GELSD. CUDA uses an explicit truncated SVD because CUDA's
    torch.linalg.lstsq driver is not rank-revealing for the near-singular
    randomized-feature systems used here.
    """
    if backend == 'scipy':
        import numpy as np
        from scipy.linalg import lstsq
        x,_,_,_=lstsq(A.detach().cpu().numpy(),b.detach().cpu().numpy(),cond=rcond,
                      lapack_driver='gelsd',check_finite=False)
        return torch.as_tensor(np.asarray(x),device=A.device,dtype=A.dtype)
    if backend != 'torch': raise ValueError('linear backend must be torch or scipy')
    if A.device.type == 'cuda':
        return _svd_least_squares(A, b, rcond)
    return torch.linalg.lstsq(A, b, driver='gelsd', rcond=rcond).solution


def solve_symmetric(A: torch.Tensor, b: torch.Tensor, rcond: float = 1e-12, backend: str = 'torch'):
    return least_squares(A, b, rcond, backend)


def ridge_least_squares(A: torch.Tensor, b: torch.Tensor, ridge: float = 0.0, rcond: float = 1e-12,
                        backend: str = 'torch'):
    """Solve a dense least-squares problem, optionally with Tikhonov rows."""
    if ridge < 0:
        raise ValueError('ridge must be nonnegative')
    with torch.no_grad():
        if ridge:
            eye = torch.eye(A.shape[1], dtype=A.dtype, device=A.device)
            A = torch.cat((A, math.sqrt(ridge) * eye), dim=0)
            b = torch.cat((b, torch.zeros((A.shape[1],) + b.shape[1:], dtype=b.dtype, device=b.device)))
        return least_squares(A, b, rcond, backend)


def normalized_ridge_least_squares(A: torch.Tensor, b: torch.Tensor,
                                    ridge: float = 0.0, rcond: float = 1e-12,
                                    diagnostics: bool = True):
    """Column-normalized least squares, returning coefficients and diagnostics."""
    scale = torch.linalg.vector_norm(A, dim=0).clamp_min(1e-14)
    normalized = A / scale
    if diagnostics and ridge == 0:
        with torch.no_grad():
            if normalized.device.type == 'cuda':
                U,singular,Vh=torch.linalg.svd(normalized,full_matrices=False)
                cutoff=rcond*singular[0] if singular.numel() else 0.0
                keep=singular>cutoff
                projected=U.mT@b
                scaled=torch.zeros_like(projected)
                if b.ndim==1:scaled[keep]=projected[keep]/singular[keep]
                else:scaled[keep,:]=projected[keep,:]/singular[keep,None]
                solution=Vh.mT@scaled
                rank=int(keep.sum())
            else:
                answer=torch.linalg.lstsq(normalized,b,driver='gelsd',rcond=rcond)
                solution=answer.solution;singular=answer.singular_values;rank=int(answer.rank)
            condition=(float(singular[0]/singular[-1])
                       if singular.numel() and singular[-1]>0 else None)
        unscaled=solution/scale if solution.ndim==1 else solution/scale[:,None]
        return unscaled, {'rank':rank,'condition':condition,
                                'singular_values':singular.detach().cpu(),
                                'column_scale':scale.detach()}
    solution = ridge_least_squares(normalized, b, ridge, rcond)
    coefficients = solution/scale if solution.ndim==1 else solution/scale[:,None]
    if diagnostics:
        with torch.no_grad():
            singular = torch.linalg.svdvals(normalized)
            cutoff = rcond * singular[0] if singular.numel() else 0.0
            rank = int((singular > cutoff).sum()) if singular.numel() else 0
            condition = (float(singular[0] / singular[-1])
                         if singular.numel() and singular[-1] > 0 else None)
    else:
        singular = torch.empty(0, dtype=A.dtype)
        rank = 0
        condition = None
    return coefficients, {'rank': rank, 'condition': condition,
                          'singular_values': singular.detach().cpu(),
                          'column_scale': scale.detach()}

from dataclasses import dataclass
from typing import Callable, Dict, Tuple
import torch
import math

@dataclass
class AdaptResult:
    r: torch.Tensor
    history: list

def observed_log_slope(n1, e1, n2, e2):
    if min(n1, n2, e1, e2) <= 0:
        return None
    return float(math.log(e1 / e2) / math.log(n1 / n2))

def optimize_log_scale(
    objective: Callable[[torch.Tensor], torch.Tensor],
    r_init,
    r_min,
    r_max,
    steps: int,
    lr: float,
) -> AdaptResult:
    """Generic low-dimensional r adaptation; reference random parameters stay fixed."""
    r0 = torch.as_tensor(r_init, dtype=torch.get_default_dtype())
    lo = torch.as_tensor(r_min, dtype=r0.dtype, device=r0.device)
    hi = torch.as_tensor(r_max, dtype=r0.dtype, device=r0.device)
    theta = torch.log(r0).clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    best = None
    history = []
    # State numbering: step 0 is the untouched initial value; step k is the
    # state after exactly k optimizer updates.
    for k in range(steps + 1):
        r = torch.clamp(theta.exp(), lo, hi)
        loss = objective(r)
        value = float(loss.detach())
        if best is None or value < best[0]:
            best = (value, r.detach().clone())
        row = {'step': k, 'objective': value,
               'r_x': float(r[0].detach()), 'r_y': float(r[1].detach())}
        if k == steps:
            history.append(row)
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = theta.grad.detach().clone()
        row.update(grad_log_r_x=float(grad[0]), grad_log_r_y=float(grad[1]))
        history.append(row)
        opt.step()
    return AdaptResult(best[1], history)




