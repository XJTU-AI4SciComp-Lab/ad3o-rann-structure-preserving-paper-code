"""Collocation and evaluation-point generation.

All routines return points and quadrature/Monte-Carlo weights.  Error formulas
are implemented in evaluation.py and therefore do not depend on the sampling rule.
"""
import torch


def gauss_disk(*, radial: int, angular: int, device=None, dtype=None):
    return disk_polar_gauss(radial, angular, device=device, dtype=dtype)

def gauss_circle(*, angular: int, device=None, dtype=None):
    return unit_circle_gauss(angular, device=device, dtype=dtype)

def gauss_box(*, n: int, device=None, dtype=None):
    return cube_legendre(n, device=device, dtype=dtype)

def monte_carlo(points: torch.Tensor, measure: float):
    n = int(points.shape[0])
    return points, torch.full((n,), float(measure) / max(n, 1), device=points.device, dtype=points.dtype)


def cylindrical_shell_interior(r_inner, r_outer, length, n, device='cpu', generator=None):
    q = torch.rand((n, 3), device=device, generator=generator)
    r = torch.sqrt(r_inner**2 + (r_outer**2-r_inner**2)*q[:, 0])
    theta = 2*torch.pi*q[:, 1]
    return torch.stack((r*theta.cos(), r*theta.sin(), length*q[:, 2]), 1)


def cylindrical_shell_boundary(r_inner, r_outer, length, n, device='cpu', generator=None):
    q = torch.rand((4, n, 2), device=device, generator=generator)
    points, normals = [], []
    for i, (r, sign) in enumerate(((r_inner, -1), (r_outer, 1))):
        t = 2*torch.pi*q[i, :, 0]
        points.append(torch.stack((r*t.cos(), r*t.sin(), length*q[i, :, 1]), 1))
        normals.append(torch.stack((sign*t.cos(), sign*t.sin(), torch.zeros_like(t)), 1))
    for i, (z, sign) in enumerate(((0., -1), (length, 1)), 2):
        r = torch.sqrt(r_inner**2+(r_outer**2-r_inner**2)*q[i, :, 0])
        t = 2*torch.pi*q[i, :, 1]
        points.append(torch.stack((r*t.cos(), r*t.sin(), torch.full_like(r, z)), 1))
        normals.append(torch.stack((torch.zeros_like(r), torch.zeros_like(r), torch.full_like(r, sign)), 1))
    return torch.cat(points), torch.cat(normals)


def cylindrical_shell_gauss(r_inner, r_outer, length, nr, nt, nz, device='cpu'):
    r, wr = _legendre_interval(nr, r_inner, r_outer, device)
    t, wt = _legendre_interval(nt, 0, 2*math.pi, device)
    z, wz = _legendre_interval(nz, 0, length, device)
    R, T, Z = torch.meshgrid(r, t, z, indexing='ij')
    w = wr[:, None, None]*wt[None, :, None]*wz[None, None, :]*R
    return torch.stack((R*T.cos(), R*T.sin(), Z), -1).reshape(-1, 3), w.reshape(-1)


def cylindrical_shell_boundary_gauss(r_inner, r_outer, length, nt, nz, nr, device='cpu'):
    r, wr = _legendre_interval(nr, r_inner, r_outer, device)
    t, wt = _legendre_interval(nt, 0, 2*math.pi, device)
    z, wz = _legendre_interval(nz, 0, length, device)
    points, normals, weights = [], [], []
    for radius, sign in ((r_inner, -1), (r_outer, 1)):
        T, Z = torch.meshgrid(t, z, indexing='ij')
        points.append(torch.stack((radius*T.cos(), radius*T.sin(), Z), -1).reshape(-1, 3))
        normals.append(torch.stack((sign*T.cos(), sign*T.sin(), torch.zeros_like(T)), -1).reshape(-1, 3))
        weights.append((radius*wt[:, None]*wz[None, :]).reshape(-1))
    R, T = torch.meshgrid(r, t, indexing='ij')
    for height, sign in ((0., -1), (length, 1)):
        points.append(torch.stack((R*T.cos(), R*T.sin(), torch.full_like(R, height)), -1).reshape(-1, 3))
        normals.append(torch.stack((torch.zeros_like(R), torch.zeros_like(R), torch.full_like(R, sign)), -1).reshape(-1, 3))
        weights.append((R*wr[:, None]*wt[None, :]).reshape(-1))
    return torch.cat(points), torch.cat(normals), torch.cat(weights)


def cylindrical_shell_cut_gauss(r_inner, r_outer, length, nr, nz, device='cpu'):
    r, wr = _legendre_interval(nr, r_inner, r_outer, device)
    z, wz = _legendre_interval(nz, 0, length, device)
    R, Z = torch.meshgrid(r, z, indexing='ij')
    points = torch.stack((R, torch.zeros_like(R), Z), -1).reshape(-1, 3)
    normals = torch.zeros_like(points); normals[:, 1] = 1
    return points, normals, (wr[:, None]*wz[None, :]).reshape(-1)

def mean_points(points: torch.Tensor, weights: torch.Tensor):
    return points, weights

def mean_weights(points: torch.Tensor, weights: torch.Tensor):
    """Normalize weights for a weighted mean without changing sample points."""
    points = torch.as_tensor(points)
    weights = torch.as_tensor(weights, device=points.device, dtype=points.dtype).reshape(-1)
    if points.shape[0] != weights.numel():
        raise ValueError("points and weights must have the same number of samples")
    return weights / weights.sum().clamp_min(torch.finfo(weights.dtype).eps)


import math
import numpy as np
import torch


def _legendre_interval(n: int, a: float, b: float, device=None, dtype=None):
    q, w = np.polynomial.legendre.leggauss(n)
    x = 0.5 * (b - a) * q + 0.5 * (a + b)
    wt = 0.5 * (b - a) * w
    return (
        torch.tensor(x, dtype=dtype or torch.get_default_dtype(), device=device),
        torch.tensor(wt, dtype=dtype or torch.get_default_dtype(), device=device),
    )


def disk_polar_gauss(n_radial: int, n_angular: int, device=None, dtype=None):
    r, wr = _legendre_interval(n_radial, 0.0, 1.0, device=device, dtype=dtype)
    th, wt = _legendre_interval(n_angular, 0.0, 2.0 * math.pi, device=device, dtype=dtype)
    R, T = torch.meshgrid(r, th, indexing='ij')
    W = wr[:, None] * wt[None, :] * R
    x = torch.stack((R * torch.cos(T), R * torch.sin(T)), dim=-1).reshape(-1, 2)
    return x, W.reshape(-1)


def unit_circle_gauss(n_angular: int, device=None, dtype=None):
    th, w = _legendre_interval(n_angular, 0.0, 2.0 * math.pi, device=device, dtype=dtype)
    x = torch.stack((torch.cos(th), torch.sin(th)), dim=1)
    return x, w


def cube_legendre(n: int, dim: int = 3, a: float = -1.0, b: float = 1.0, device=None, dtype=None):
    q, w = _legendre_interval(n, a, b, device=device, dtype=dtype)
    grids = torch.meshgrid(*([q] * dim), indexing='ij')
    wg = torch.meshgrid(*([w] * dim), indexing='ij')
    pts = torch.stack([g.reshape(-1) for g in grids], dim=1)
    weights = torch.ones(pts.shape[0], dtype=q.dtype, device=device)
    for z in wg:
        weights *= z.reshape(-1)
    return pts, weights

import torch


def synchronize(device=None):
    """Synchronize CUDA before wall-clock measurements; no-op on CPU."""
    dev = torch.device(device) if device is not None else None
    if dev is None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elif dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def resolve_device(spec: str | None) -> torch.device:
    """Resolve a configured torch device without silently changing it.

    Supported examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1', and 'auto'.
    'auto' selects CUDA when available, otherwise CPU.
    """
    name = 'cpu' if spec is None else str(spec).strip().lower()
    if name == 'auto':
        if not torch.cuda.is_available():
            return torch.device('cpu')
        # Respect the CUDA runtime's current/visible device instead of
        # hard-coding a physical or logical GPU index.
        index = torch.cuda.current_device()
        resolved = torch.device('cuda', index)
        torch.cuda.set_device(resolved)
        if torch.cuda.current_device() != index:
            raise RuntimeError(f"Failed to activate configured CUDA device '{resolved}'")
        return resolved
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device '{name}' was requested, but torch.cuda.is_available() is False")
        # An unindexed CUDA request follows PyTorch's current device.
        # Explicit indexed requests never query the previous current device,
        # which avoids accidentally initializing CUDA device 0.
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device '{name}' was requested, but only {torch.cuda.device_count()} CUDA device(s) are visible")
        resolved = torch.device(f'cuda:{index}')
        # Keep implicit CUDA work in libraries and future tensor creation on
        # the same GPU as all explicitly placed tensors.
        torch.cuda.set_device(resolved)
        if torch.cuda.current_device() != index:
            raise RuntimeError(f"Failed to activate configured CUDA device '{resolved}'")
        return resolved
    return device



