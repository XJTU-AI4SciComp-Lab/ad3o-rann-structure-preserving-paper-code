"""Case-specific method assembly and evaluation adapter."""
from __future__ import annotations
from reporting import record
from .problem import *
from evaluation import absolute_l2_error, relative_l2_error, component_errors, div_error, curl_error, h1_error, h2_error, stokes_h2_error, boundary_error, flux_error, circulation_error
import methods.ad.ad_tanh as AD_TANH_METHOD
import methods.adsp.adsp_tanh_div as ADSP_DIV_METHOD
import methods.ad3o.lifting.lifting_tanh_grad as AD3O_LIFT_METHOD
import methods.ad3o.processor.pro_tanh_div as AD3O_PROC_METHOD


# --- visualize.py ---
from pathlib import Path
import numpy as np
import torch
from plot import save_component_triptych


def save_solution_figure(problem, cfg: dict, state: dict, path):
    vis = cfg.get('visualization', {})
    n = int(vis.get('grid_size', 161))
    x = np.linspace(-1.0, 1.0, n)
    y = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(x, y, indexing='xy')
    pts = np.stack((xx.reshape(-1), yy.reshape(-1)), axis=1)
    mask = (xx ** 2 + yy ** 2) < 1.0 + 1.0e-14
    device = state['c'].device
    tpts = torch.tensor(pts, dtype=torch.get_default_dtype(), device=device)
    exact_u = problem.exact_velocity(tpts).detach().cpu().numpy()
    exact_p = problem.exact_pressure(tpts).detach().cpu().numpy().reshape(-1)
    num_u, num_p = evaluate_fields(problem, cfg, state['method'], state['bank'], state['r'], state['c'], state['p'], state['pbank'], state['pmean'], state['r_p'], tpts)
    num_u = num_u.detach().cpu().numpy()
    num_p = num_p.detach().cpu().numpy().reshape(-1)

    exact = {
        'u1': exact_u[:, 0].reshape(n, n),
        'u2': exact_u[:, 1].reshape(n, n),
        'p': exact_p.reshape(n, n),
    }
    numerical = {
        'u1': num_u[:, 0].reshape(n, n),
        'u2': num_u[:, 1].reshape(n, n),
        'p': num_p.reshape(n, n),
    }
    path = Path(path)
    velocity_path = path.with_name(f'u_{path.stem}.png')
    pressure_path = path.with_name(f'p_{path.stem}.png')
    paths = save_component_triptych(
        exact,
        numerical,
        component_names=['u1', 'u2'],
        x_grid=xx,
        y_grid=yy,
        mask=mask,
        path=velocity_path,
        cmap=vis.get('cmap', 'coolwarm'),
    )
    paths += save_component_triptych(
        exact, numerical, ['p'], xx, yy, mask, pressure_path,
        cmap=vis.get('cmap', 'coolwarm'),
    )
    # Remove only the previous layout's files for this exact run tag.
    for obsolete in (path, path.with_name(f'u1_{path.stem}.png'),
                     path.with_name(f'u2_{path.stem}.png')):
        obsolete.unlink(missing_ok=True)
    return paths





# --- solver.py ---
import math, time
import torch
from collocation import synchronize
from methods.ad.ad_tanh import sample_centered_tanh_bank, centered_tanh_jet
from collocation import disk_polar_gauss, unit_circle_gauss
from linear_solver import solve_symmetric, least_squares
from linear_solver import optimize_log_scale, AdaptResult


METHODS = ('AD-RaNN', 'AD3O-RaNN')


def pressure_bank(width, seed, center_sampler, device=None):
    return sample_centered_tanh_bank(width, seed + 104729, device=device,
                                     center_sampler=center_sampler)


def pressure_values(x, pbank, rp, order=0):
    rp = torch.as_tensor(rp, dtype=x.dtype, device=x.device)
    return centered_tanh_jet(x, pbank, rp, order)


def _weighted_grad_design(G, w, nu):
    return (G * torch.sqrt(nu * w)[:, None, None, None]).permute(0, 2, 3, 1).reshape(-1, G.shape[1])


def _pressure_space(x, w, pbank, rp):
    pj = pressure_values(x, pbank, rp, 0)
    area = float(w.sum())
    mean = (w[:, None] * pj[0, 0]).sum(0) / area
    q = pj[0, 0] - mean[None, :]
    return q, mean


def _assemble_ad(problem, x, w, f, bank, r, q, ridge):
    V = ad_velocity_basis(problem, x, bank, r, 1)
    D = _weighted_grad_design(V['Grad'], w, problem.nu)
    K = D.T @ D
    F = torch.einsum('n,nki,ni->k', w, V['U'], f)
    B = q.T @ (w[:, None] * V['div'])
    nv, mp = K.shape[0], B.shape[0]
    Kr = K + ridge * torch.eye(nv, dtype=K.dtype, device=K.device)
    S = torch.cat((torch.cat((Kr, -B.T), 1), torch.cat((-B, torch.zeros(mp, mp, dtype=K.dtype, device=K.device)), 1)), 0)
    rhs = torch.cat((F, torch.zeros(mp, dtype=K.dtype, device=K.device)))
    return V, K, F, B, S, rhs


def _assemble_ad3o(problem, x, w, f, bank, r, ridge):
    V = ad3o_velocity_basis(problem, x, bank, r, 1)
    D = _weighted_grad_design(V['Grad'], w, problem.nu)
    K = D.T @ D
    F = torch.einsum('n,nki,ni->k', w, V['U'], f)
    Kr = K + ridge * torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
    return V, D, K, F, Kr


def _matrix_diagnostics(A: torch.Tensor, rcond: float):
    if A.numel() == 0:
        return {'rank': 0, 'sigma_min': 0.0, 'condition': float('inf')}
    s = torch.linalg.svdvals(A.detach())
    smax = float(s.max()) if len(s) else 0.0
    cutoff = float(rcond) * smax
    kept = s[s > cutoff] if smax > 0 else s[:0]
    rank = int(len(kept))
    smin = float(kept.min()) if len(kept) else 0.0
    cond = float('inf') if smin <= 0 else smax / smin
    return {'rank': rank, 'sigma_min': smin, 'condition': cond}


def _weak_pressure_system(problem, x, w, f, bank, r_u, c, pbank, r_p):
    """Weak pressure reconstruction using W_N = X_N e1 + X_N e2.

    (p_h, div w_i) = nu (grad u_h, grad w_i) - (f, w_i).
    The test functions reuse the velocity predecessor phi_j, but are NOT perp-grad.
    """
    U = ad3o_velocity_basis(problem, x, bank, r_u, 1)
    grad_u = torch.einsum('nkij,k->nij', U['Grad'], c)
    W = ad_velocity_basis(problem, x, bank, r_u, 1)  # phi_j e1, phi_j e2
    q, pmean = _pressure_space(x, w, pbank, r_p)
    G = W['div'].T @ (w[:, None] * q)  # (2N, m_p)
    visc = problem.nu * torch.einsum('n,nij,nkij->k', w, grad_u, W['Grad'])
    load = torch.einsum('n,nki,ni->k', w, W['U'], f)
    b = visc - load
    return G, b, pmean


def _adapt_and_recover_pressure(problem, cfg, x, w, f, bank, r_u, c, pbank, r_p_init,
                                adapt_backend, final_backend):
    pcfg = cfg['pressure']
    ridge = float(pcfg['ridge'])
    rcond = float(cfg['linear']['rcond'])

    def objective(rp):
        G, b, _ = _weak_pressure_system(problem, x, w, f, bank, r_u, c, pbank, rp)
        if ridge > 0:
            eye = torch.eye(G.shape[1], dtype=G.dtype, device=G.device)
            A = torch.cat((G.detach(), math.sqrt(ridge) * eye), dim=0)
            y = torch.cat((b.detach(), torch.zeros(G.shape[1], dtype=G.dtype, device=G.device)))
            d = least_squares(A, y, rcond, adapt_backend)
        else:
            d = least_squares(G.detach(), b.detach(), rcond, adapt_backend)
        res = G @ d - b
        return 0.5 * (res @ res) + 0.5 * ridge * (d @ d)

    adp = optimize_log_scale(
        objective, r_p_init, pcfg['r_min'], pcfg['r_max'], int(pcfg['steps']), float(pcfg['lr'])
    )
    r_p = adp.r
    G, b, pmean = _weak_pressure_system(problem, x, w, f, bank, r_u, c, pbank, r_p)
    p = least_squares(G, b, rcond, final_backend)
    synchronize(p.device); diagnostic_started = time.perf_counter()
    diag = _matrix_diagnostics(G, rcond)
    diag['residual_l2'] = float(torch.linalg.norm(G @ p - b))
    synchronize(p.device); diag['diagnostic_time'] = time.perf_counter() - diagnostic_started
    return p, pmean, r_p, adp, diag


def evaluate_fields(problem, cfg, method, bank, r, c, p, pbank, pmean, r_p, x):
    V = ad_velocity_basis(problem, x, bank, r, 1) if method == 'AD-RaNN' else ad3o_velocity_basis(problem, x, bank, r, 1)
    u = torch.einsum('nki,k->ni', V['U'], c)
    pj = pressure_values(x, pbank, r_p, 0)
    ph = (pj[0, 0] - pmean[None, :]) @ p
    return u, ph


def _adapt_mixed_scales(objective, r_init, r_p_init, cfg):
    """Adapt both banks against the same weak mixed functional and select one state."""
    velocity_cfg, pressure_cfg = cfg['adapt'], cfg['pressure']
    theta_u = r_init.log().detach().clone().requires_grad_(True)
    theta_p = r_p_init.log().detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([
        {'params': [theta_u], 'lr': float(velocity_cfg['lr'])},
        {'params': [theta_p], 'lr': float(pressure_cfg['lr'])},
    ])
    lo_u, hi_u = (r_init.new_tensor(velocity_cfg[key]) for key in ('r_min', 'r_max'))
    lo_p, hi_p = (r_p_init.new_tensor(pressure_cfg[key]) for key in ('r_min', 'r_max'))
    best = None
    velocity_history, pressure_history = [], []
    steps = int(velocity_cfg['steps'])
    for step in range(steps + 1):
        r_u = torch.clamp(theta_u.exp(), lo_u, hi_u)
        r_p = torch.clamp(theta_p.exp(), lo_p, hi_p)
        loss = objective(r_u, r_p)
        value = float(loss.detach())
        if best is None or value < best[0]:
            best = (value, r_u.detach().clone(), r_p.detach().clone())
        rows = [
            {'step': step, 'objective': value,
             'r_x': float(r[0].detach()), 'r_y': float(r[1].detach())}
            for r in (r_u, r_p)
        ]
        if step < steps:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for row, theta in zip(rows, (theta_u, theta_p)):
                row.update(grad_log_r_x=float(theta.grad[0]),
                           grad_log_r_y=float(theta.grad[1]))
            optimizer.step()
        velocity_history.append(rows[0])
        pressure_history.append(rows[1])
    return (AdaptResult(r=best[1], history=velocity_history),
            AdaptResult(r=best[2], history=pressure_history))


def run_case(problem, cfg, method, m_u, m_p, seed, r_init, r_p_init, r_init_info=None, r_p_init_info=None, return_state=False):
    if method not in METHODS:
        raise ValueError(method)
    device = torch.device(cfg['performance']['resolved_device'])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    synchronize(device); started = time.perf_counter()
    x, w = disk_polar_gauss(cfg['quadrature']['train_radial'], cfg['quadrature']['train_angular'], device=device)
    f = problem.forcing(x)
    bank = sample_centered_tanh_bank(m_u, seed, device=device,
                                     center_sampler=problem.sample_feature_centers)
    pbank = pressure_bank(m_p, seed, problem.sample_feature_centers, device=device)
    ridge = float(cfg['adapt']['ridge'])
    rcond = float(cfg['linear']['rcond'])
    adapt_backend = cfg['linear']['adapt_backend']; final_backend = cfg['linear']['final_backend']
    r_init = torch.as_tensor(r_init, dtype=torch.get_default_dtype(), device=device).detach().clone()
    r_p_init = torch.as_tensor(r_p_init, dtype=torch.get_default_dtype(), device=device).detach().clone()
    init_info = {} if r_init_info is None else r_init_info
    pinit_info = {} if r_p_init_info is None else r_p_init_info

    if method == 'AD-RaNN':
        def objective(r, rp):
            q, _ = _pressure_space(x, w, pbank, rp)
            _, K, F, B, S, rhs = _assemble_ad(problem, x, w, f, bank, r, q, ridge)
            sol = solve_symmetric(S.detach(), rhs.detach(), rcond, adapt_backend)
            c0 = sol[:K.shape[0]]
            p0 = sol[K.shape[0]:]
            return 0.5 * c0 @ K @ c0 - c0 @ F - p0 @ B @ c0 + 0.5 * ridge * (c0 @ c0)
        ad, pad = _adapt_mixed_scales(objective, r_init, r_p_init, cfg)
        r_p = pad.r
    else:
        def objective(r):
            _, _, K, F, Kr = _assemble_ad3o(problem, x, w, f, bank, r, ridge)
            c0 = solve_symmetric(Kr.detach(), F.detach(), rcond, adapt_backend)
            return 0.5 * c0 @ K @ c0 - c0 @ F + 0.5 * ridge * (c0 @ c0)
        ad = optimize_log_scale(objective, r_init, cfg['adapt']['r_min'], cfg['adapt']['r_max'], cfg['adapt']['steps'], cfg['adapt']['lr'])

    r = ad.r

    pressure_recovery_time = 0.0
    if method == 'AD-RaNN':
        q, pmean = _pressure_space(x, w, pbank, r_p)
        V, K, F, B, S, rhs = _assemble_ad(problem, x, w, f, bank, r, q, 0.0)
        sol = solve_symmetric(S, rhs, rcond, final_backend)
        c = sol[:K.shape[0]]
        p = sol[K.shape[0]:]
        psi_coeff = None
        synchronize(device); diagnostic_started = time.perf_counter()
        pdiag = _matrix_diagnostics(B.T, rcond)
        pdiag['residual_l2'] = float(torch.linalg.norm(S @ sol - rhs))
        synchronize(device); pdiag['diagnostic_time'] = time.perf_counter() - diagnostic_started
        dof = int(len(c) + len(p))
    else:
        V, D, K, F, _ = _assemble_ad3o(problem, x, w, f, bank, r, 0.0)
        Q, R = torch.linalg.qr(D, mode='reduced')
        z = least_squares(R.T, F, rcond, final_backend)
        c = least_squares(R, z, rcond, final_backend)
        psi_coeff = c
        synchronize(device); pressure_started = time.perf_counter()
        p, pmean, r_p, pad, pdiag = _adapt_and_recover_pressure(
            problem, cfg, x, w, f, bank, r, c, pbank, r_p_init, adapt_backend, final_backend
        )
        synchronize(device); pressure_recovery_time = time.perf_counter() - pressure_started - pdiag['diagnostic_time']
        dof = int(len(c) + len(p))

    if device.type == 'cuda': torch.cuda.synchronize(device)
    synchronize(device); train_solve_time=time.perf_counter()-started-pdiag['diagnostic_time']
    synchronize(device); error_started=time.perf_counter()
    metrics = evaluate(problem, cfg, method, bank, r, c, p, pbank, pmean, r_p, psi_coeff)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    synchronize(device); error_time=time.perf_counter()-error_started
    metrics.update({
        'Method': method, 'm_u': int(m_u), 'm_p': int(m_p), 'seed': int(seed), 'Reported count': dof, 'TotalCoefficientCount': dof,
        'r_u_init_x': float(r_init[0]), 'r_u_init_y': float(r_init[1]),
        'r_u_x': float(r[0]), 'r_u_y': float(r[1]),
        'r_p_init_x': float(r_p_init[0]), 'r_p_init_y': float(r_p_init[1]),
        'r_p_x': float(r_p[0]), 'r_p_y': float(r_p[1]),
        'p_recovery_residual': float(pdiag['residual_l2']),
        'TrainSolveTime': train_solve_time, 'ErrorEvalTime': error_time,
        'adapt_history': ad.history, 'pressure_adapt_history': pad.history,
        'r_init_info': init_info, 'r_p_init_info': pinit_info,
    })
    metrics['Tp'] = pressure_recovery_time
    record(metrics, main=int(S.shape[1]) if method == 'AD-RaNN' else c.numel(),
           pressure=p.numel(), pressure_mode='joint' if method == 'AD-RaNN' else 'separate_recovery',
           ts=train_solve_time)
    if return_state:
        metrics['_state'] = {
            'bank': bank, 'pbank': pbank, 'r': r.detach().clone(), 'r_p': r_p.detach().clone(),
            'c': c.detach().clone(), 'p': p.detach().clone(), 'pmean': pmean.detach().clone(),
            'psi_coeff': None if psi_coeff is None else psi_coeff.detach().clone(), 'method': method,
        }
    return metrics


def evaluate(problem, cfg, method, bank, r, c, p, pbank, pmean, r_p, psi_coeff):
    device = c.device
    xe, we = disk_polar_gauss(cfg['quadrature']['error_radial'], cfg['quadrature']['error_angular'], device=device)
    chunk = int(cfg['chunking']['eval_chunk_size'])
    sums = {'uerr': 0.0, 'unorm': 0.0, 'perr': 0.0, 'div': 0.0, 'pmean': 0.0, 'h2': 0.0}
    area = 0.0
    for lo in range(0, len(xe), chunk):
        z, ww = xe[lo:lo + chunk], we[lo:lo + chunk]
        area += float(ww.sum())
        ue = problem.exact_velocity(z)
        if method == 'AD-RaNN':
            V = ad_velocity_basis(problem, z, bank, r, 1)
            un = torch.einsum('nki,k->ni', V['U'], c)
            div = torch.einsum('nk,k->n', V['div'], c)
        else:
            # AD3O returns velocity and divergence from its explicit jet.
            V = ad3o_velocity_basis(problem, z, bank, r, 1)
            un = torch.einsum('nki,k->ni', V['U'], c)
            div = torch.einsum('nk,k->n', V['div'], c)
        pj = pressure_values(z, pbank, r_p, 0)
        ph = (pj[0, 0] - pmean[None, :]) @ p
        pe = problem.exact_pressure(z)
        sums['uerr'] += float((ww * ((un - ue) ** 2).sum(1)).sum())
        sums['unorm'] += float((ww * (ue ** 2).sum(1)).sum())
        sums['perr'] += float((ww * (ph - pe) ** 2).sum())
        sums['div'] += float((ww * div ** 2).sum())
        sums['pmean'] += float((ww * ph).sum())
        if method == 'AD3O-RaNN':
            exact = problem.exact_stream_jet(z, 2)
            approx = ad3o_stream_basis(problem, z, bank, r, 2)
            keys = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
            numerical_jet = {key: approx[key] @ psi_coeff for key in keys}
            exact_jet = {key: exact[key][:, 0] for key in keys}
            sums['h2'] += float(stokes_h2_error(numerical_jet, exact_jet, ww).square())

    xb, wb = unit_circle_gauss(cfg['quadrature']['boundary_angular'], device=device)
    Vb = ad_velocity_basis(problem, xb, bank, r, 0) if method == 'AD-RaNN' else ad3o_velocity_basis(problem, xb, bank, r, 0)
    ub = torch.einsum('nki,k->ni', Vb['U'], c)
    boundary = float(boundary_error(ub, torch.zeros_like(ub), wb))
    pressure_error = float(absolute_l2_error(torch.tensor([sums['perr']**.5],device=device), torch.zeros(1,device=device), torch.ones(1,device=device)))
    div_error_value = float(div_error(torch.tensor([sums['div']**.5],device=device), torch.zeros(1,device=device), torch.ones(1,device=device)))
    out = {
        'Relative L2 Error u': math.sqrt(sums['uerr'] / sums['unorm']),
        'L2 Error p': pressure_error,
        'Structure Error': div_error_value,
        'Boundary Error': boundary,
        'p Constraint Error': abs(sums['pmean'] / area),
    }
    if method == 'AD3O-RaNN':
        out['H2 Error psi'] = math.sqrt(sums['h2'])
        out['H2 norm convention'] = 'L2 + gradient L2 + Hessian Frobenius L2 (mixed derivative counted twice)'
    return out
















