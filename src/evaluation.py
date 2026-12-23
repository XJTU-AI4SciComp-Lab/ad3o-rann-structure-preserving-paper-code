"""Unified weighted error calculations."""
from __future__ import annotations
import torch

def _check(values, weights):
    values = torch.as_tensor(values)
    weights = torch.as_tensor(weights, device=values.device, dtype=values.dtype).reshape(-1)
    if values.shape[0] != weights.numel():
        raise ValueError("values and weights must have the same number of points")
    return values, weights

def l2_error(numerical, exact, weights):
    e, w = _check(torch.as_tensor(numerical) - torch.as_tensor(exact), weights)
    density = e.square() if e.ndim == 1 else e.square().sum(dim=tuple(range(1, e.ndim)))
    return torch.sqrt(torch.sum(w * density))

def absolute_l2_error(numerical, exact, weights):
    """Weighted absolute L2 error for scalar or component-valued fields."""
    return l2_error(numerical, exact, weights)

def relative_l2_error(numerical, exact, weights, floor=1e-30):
    value = l2_error(numerical, exact, weights)
    norm = l2_error(torch.zeros_like(torch.as_tensor(exact)), exact, weights)
    return value / torch.clamp(norm, min=floor)

def structure_error(structure, weights):
    return l2_error(structure, torch.zeros_like(torch.as_tensor(structure)), weights)

def component_errors(numerical, exact, weights):
    """Return one weighted L2 error per field component."""
    a, b = torch.as_tensor(numerical), torch.as_tensor(exact)
    if a.shape != b.shape or a.ndim < 2:
        raise ValueError("component_errors expects [n_points, n_components] arrays")
    w = torch.as_tensor(weights, device=a.device, dtype=a.dtype).reshape(-1)
    if w.numel() != a.shape[0]:
        raise ValueError("values and weights must have the same number of points")
    return torch.sqrt(torch.sum(w[:, None] * (a - b).square(), dim=0))

def div_error(numerical, exact, weights):
    return l2_error(numerical, exact, weights)

def curl_error(numerical, exact, weights):
    return l2_error(numerical, exact, weights)

def h1_error(numerical_jet, exact_jet, weights, keys=None):
    """Weighted H1 error for multi-index jets, excluding higher derivatives."""
    if keys is None:
        keys = tuple(key for key in exact_jet if sum(key) <= 1)
    return h2_error(numerical_jet, exact_jet, weights, keys=keys)

def h2_error(numerical_jet, exact_jet, weights, keys=None):
    keys = tuple(keys) if keys is not None else tuple(exact_jet.keys())
    total = None
    for key in keys:
        term = l2_error(numerical_jet[key], exact_jet[key], weights).square()
        total = term if total is None else total + term
    return torch.sqrt(total) if total is not None else torch.zeros(())

def boundary_error(numerical, exact, weights):
    return l2_error(numerical, exact, weights)

def flux_error(numerical_flux, exact_flux, weights):
    return l2_error(numerical_flux, exact_flux, weights)

def circulation_error(numerical, exact):
    return torch.abs(torch.as_tensor(numerical) - torch.as_tensor(exact))

def stokes_h2_error(numerical_jet, exact_jet, weights, keys=None):
    """2-D H2 norm with the Hessian Frobenius norm (multi-index jets).

    The unique mixed derivative (1, 1) represents both Hessian entries.
    """
    keys = tuple(keys) if keys is not None else tuple(exact_jet.keys())
    total = None
    for key in keys:
        multiplicity = 2 if key == (1, 1) else 1
        term = multiplicity * l2_error(numerical_jet[key], exact_jet[key], weights).square()
        total = term if total is None else total + term
    return torch.sqrt(total) if total is not None else torch.zeros(())

def evaluate_all(numerical, exact, weights, *, div=None, exact_div=None,
                 curl=None, exact_curl=None, numerical_jet=None,
                 exact_jet=None, boundary=None, exact_boundary=None,
                 flux=None, exact_flux=None, circulation=None,
                 exact_circulation=None):
    """Single dispatch point used by experiments and error reporting."""
    out = {'l2': absolute_l2_error(numerical, exact, weights),
           'relative_l2': relative_l2_error(numerical, exact, weights)}
    if div is not None: out['div'] = div_error(div, exact_div if exact_div is not None else torch.zeros_like(torch.as_tensor(div)), weights)
    if curl is not None: out['curl'] = curl_error(curl, exact_curl if exact_curl is not None else torch.zeros_like(torch.as_tensor(curl)), weights)
    if numerical_jet is not None and exact_jet is not None:
        out['h1'] = h1_error(numerical_jet, exact_jet, weights)
        out['h2'] = stokes_h2_error(numerical_jet, exact_jet, weights)
    if boundary is not None: out['boundary'] = boundary_error(boundary, exact_boundary if exact_boundary is not None else torch.zeros_like(torch.as_tensor(boundary)), weights)
    if flux is not None: out['flux'] = flux_error(flux, exact_flux if exact_flux is not None else torch.zeros_like(torch.as_tensor(flux)), weights)
    if circulation is not None and exact_circulation is not None: out['circulation'] = circulation_error(circulation, exact_circulation)
    return out



