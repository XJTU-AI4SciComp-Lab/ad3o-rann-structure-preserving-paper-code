"""Case-specific method assembly and evaluation adapter."""
from __future__ import annotations
from reporting import record, coefficient_count, VERSION
from model_io import save_payload, load_payload
from .problem import *
from evaluation import absolute_l2_error, relative_l2_error, component_errors, div_error, curl_error, h1_error, h2_error, boundary_error, flux_error, circulation_error
import methods.ad.ad_tanh as AD_TANH_METHOD
import methods.adsp.adsp_tanh_div as ADSP_DIV_METHOD
import methods.ad3o.lifting.lifting_tanh_grad as AD3O_LIFT_METHOD
import methods.ad3o.processor.pro_tanh_div as AD3O_PROC_METHOD


# --- visualize.py ---
"""Gauss--Legendre error evaluation and publication-style plots."""
from pathlib import Path
import math
import numpy as np
import torch
from plot import save_component_triptych


def _angular(n,device,dtype):
    x,w=np.polynomial.legendre.leggauss(n)
    return torch.as_tensor(math.pi*(x+1),device=device,dtype=dtype),torch.as_tensor(math.pi*w,device=device,dtype=dtype)

def annulus_gauss_points(nr,nt,g,device,dtype):
    x,w=np.polynomial.legendre.leggauss(nr);half=.5*(g.r_outer-g.r_inner);mid=.5*(g.r_outer+g.r_inner)
    r=torch.as_tensor(mid+half*x,device=device,dtype=dtype);wr=torch.as_tensor(half*w,device=device,dtype=dtype);t,wt=_angular(nt,device,dtype)
    R,T=torch.meshgrid(r,t,indexing='ij');WR,WT=torch.meshgrid(wr,wt,indexing='ij')
    return torch.stack((R.flatten()*torch.cos(T.flatten()),R.flatten()*torch.sin(T.flatten())),1),(WR*WT*R).flatten()
def boundary_gauss_points(n,g,device,dtype):
    t,w=_angular(n,device,dtype);rad=torch.stack((torch.cos(t),torch.sin(t)),1);tau=torch.stack((-torch.sin(t),torch.cos(t)),1)
    p=torch.cat((g.r_outer*rad,g.r_inner*rad));tt=torch.cat((tau,tau));ww=torch.cat((g.r_outer*w,g.r_inner*w));return p,tt,ww

@torch.no_grad()
def compute_errors(sol,n_radial=80,n_angular=160,n_boundary=200,batch_size=1024):
    g=sol.case.geometry;p,w=annulus_gauss_points(n_radial,n_angular,g,sol.device,sol.dtype)
    tot={k:0. for k in ('eu','du','curl','pde')}
    for lo in range(0,len(p),batch_size):
        x=p[lo:lo+batch_size];ww=w[lo:lo+batch_size]
        with torch.no_grad():
            pred=sol.u(x);exact=sol.case.exact_u(x);curl=sol.curl(x);rr=sol.operator(x)-sol.case.forcing(x)
            tot['eu']+=float(torch.sum(ww[:,None]*(pred-exact)**2));tot['du']+=float(torch.sum(ww[:,None]*exact**2));tot['curl']+=float(torch.sum(ww*curl**2));tot['pde']+=float(torch.sum(ww[:,None]*rr**2))
    bp,bt,bw=boundary_gauss_points(n_boundary,g,sol.device,sol.dtype);tau=0.;div=0.
    for lo in range(0,len(bp),batch_size):
        x=bp[lo:lo+batch_size];tt=bt[lo:lo+batch_size];ww=bw[lo:lo+batch_size]
        with torch.no_grad():
            u=sol.u(x);dv=sol.divergence(x)
            tau+=float(torch.sum(ww*(torch.sum(u*tt,1)**2)));div+=float(torch.sum(ww*dv**2))
    one=torch.ones(1,device=sol.device,dtype=sol.dtype)
    eu=absolute_l2_error(torch.tensor([tot['eu']**.5],device=sol.device,dtype=sol.dtype),torch.zeros(1,device=sol.device,dtype=sol.dtype),one)
    nu=absolute_l2_error(torch.tensor([tot['du']**.5],device=sol.device,dtype=sol.dtype),torch.zeros(1,device=sol.device,dtype=sol.dtype),one)
    boundary_tau=boundary_error(torch.tensor([tau**.5],device=sol.device,dtype=sol.dtype),torch.zeros(1,device=sol.device,dtype=sol.dtype),one)
    boundary_div=div_error(torch.tensor([div**.5],device=sol.device,dtype=sol.dtype),torch.zeros(1,device=sol.device,dtype=sol.dtype),one)
    return {'Relative L2 Error u':float(eu/nu.clamp_min(1e-30)),'L2(curl u)':float(absolute_l2_error(torch.tensor([tot['curl']**.5],device=sol.device,dtype=sol.dtype),torch.zeros(1,device=sol.device,dtype=sol.dtype),one)),'PDE Residual':math.sqrt(tot['pde']),'Boundary Tangential Error':float(boundary_tau),'Boundary Div Error':float(boundary_div),'gauss_n_radial':n_radial,'gauss_n_angular':n_angular,'gauss_n_boundary':n_boundary}

def _outline(ax,g):
    t=np.linspace(0,2*np.pi,500);ax.plot(g.r_outer*np.cos(t),g.r_outer*np.sin(t),'k-',lw=.6);ax.plot(g.r_inner*np.cos(t),g.r_inner*np.sin(t),'k-',lw=.6);ax.set_aspect('equal')
def plot_solution(sol,name,out,n=181):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);g=sol.case.geometry;xs,ys,p,m=plot_grid(n,g,sol.device,sol.dtype);mk=m.cpu().numpy()
    with torch.no_grad():ue=sol.case.exact_u(p[m]).cpu().numpy();un=sol.u(p[m]).cpu().numpy()
    exact={}; numerical={}
    for c in range(2):
        a=np.full(n*n,np.nan);b=np.full(n*n,np.nan)
        a[mk]=ue[:,c];b[mk]=un[:,c]
        exact[f'u{c+1}']=a.reshape(n,n);numerical[f'u{c+1}']=b.reshape(n,n)
    path=out/f'{name}_field.png'
    return save_component_triptych(exact,numerical,['u1','u2'],xs.cpu().numpy(),ys.cpu().numpy(),
                            mk.reshape(n,n),path,outline=lambda ax:_outline(ax,g))





# --- solver.py ---
"""Memory-conscious AD-RaNN and structure-preserving solvers for the annulus."""
from dataclasses import dataclass
from pathlib import Path
import math
import time, json, hashlib
import torch
from collocation import synchronize
from linear_solver import ridge_least_squares, ridge_objective
from qjet import log_jet

METHODS=('AD-RaNN','ADSP-RaNN','ADSP-RaNN-H','AD3O-RaNN','AD3O-RaNN-Q3')

Q3_METHODS=('AD3O-RaNN-Q3',)
EXPLICIT_HARMONIC_METHODS=('ADSP-RaNN-H',)
NUMERICAL_HARMONIC_METHODS=('AD3O-RaNN','AD3O-RaNN-Q3')
HARMONIC_METHODS=EXPLICIT_HARMONIC_METHODS+NUMERICAL_HARMONIC_METHODS
_REPORTED_HARMONIC=set()

def _report_harmonic(signature, source, info):
    """Print the reusable harmonic block diagnostics once per cache signature."""
    if signature in _REPORTED_HARMONIC:
        return
    _REPORTED_HARMONIC.add(signature)
    exact = info.get('h_exact_rel_l2')
    exact_text = '' if exact is None else f' exactRelL2={exact:.3e}'
    print('[auxiliary] annulus harmonic ({}) div={:.3e} curl={:.3e} '
          'tangentialBC={:.3e} boundaryPotential={:.3e}{}'.format(
              source, float(info.get('h_div', float('nan'))),
              float(info.get('h_curl', float('nan'))),
              float(info.get('h_tangential', float('nan'))),
              float(info.get('omega_boundary', float('nan'))), exact_text),
          flush=True)

@dataclass
class Config:
    method:str='AD-RaNN';m:int=3000;seed:int=2026;p0_x:float=6.;p0_y:float=6.;ad_steps:int=3;ad_lr:float=.05;ridge_lambda:float=1e-7
    p_min:float=.1;p_max:float=50.;w_pde:float=1.;w_curl:float=10.;w_tangential:float=10.;w_boundary_div:float=10.
    p0_groups:tuple|None=None
    ad_backend:str='torch';final_backend:str='torch'


def _qjet(g,x,m,power):
    q=annulus_q_power_jet(x,g,power)
    return {k:q[k][:,None].expand(-1,m) for k in q}


def _product_upto(a,b,order):
    """Product jet only through the requested order; avoids unused N x m tensors."""
    o={'v':a['v']*b['v']}
    if order<1:return o
    o['x']=a['x']*b['v']+a['v']*b['x'];o['y']=a['y']*b['v']+a['v']*b['y']
    if order<2:return o
    o['xx']=a['xx']*b['v']+2*a['x']*b['x']+a['v']*b['xx']
    o['xy']=a['xy']*b['v']+a['x']*b['y']+a['y']*b['x']+a['v']*b['xy']
    o['yx']=a['yx']*b['v']+a['y']*b['x']+a['x']*b['y']+a['v']*b['yx']
    o['yy']=a['yy']*b['v']+2*a['y']*b['y']+a['v']*b['yy']
    if order<3:return o
    o['xxx']=a['xxx']*b['v']+3*a['xx']*b['x']+3*a['x']*b['xx']+a['v']*b['xxx']
    o['xxy']=a['xxy']*b['v']+a['xx']*b['y']+2*a['xy']*b['x']+2*a['x']*b['xy']+a['y']*b['xx']+a['v']*b['xxy']
    o['xyy']=a['xyy']*b['v']+a['yy']*b['x']+2*a['xy']*b['y']+2*a['y']*b['xy']+a['x']*b['yy']+a['v']*b['xyy']
    o['yyy']=a['yyy']*b['v']+3*a['yy']*b['y']+3*a['y']*b['yy']+a['v']*b['yyy']
    return o


def _explicit_harmonic_jet(g,x,order):
    den=math.log(g.r_inner/g.r_outer);zero=torch.zeros((1,2),device=x.device,dtype=x.dtype);raw=log_jet(x,zero,order)
    return {k:v[:,0]/den for k,v in raw.items()}


def _harmonic_jet(method,g,x,harm,order):
    if method in EXPLICIT_HARMONIC_METHODS:return _explicit_harmonic_jet(g,x,order)
    if method in NUMERICAL_HARMONIC_METHODS:
        if harm is None:raise ValueError('numerical harmonic basis required')
        return harm.jet(x,order)
    return None


def _structured_jet(x,tanh,g,power,order):
    return _product_upto(_qjet(g,x,tanh.m,power),tanh.jet(x,order),order)


def _u_basis(method,x,tanh,g,harm=None):
    if method=='AD-RaNN':
        v=tanh.jet(x,0)['v'];z=torch.zeros_like(v)
        return torch.cat((torch.stack((v,z),2),torch.stack((z,v),2)),1)
    power=3 if method in Q3_METHODS else 1
    d=_structured_jet(x,tanh,g,power,1);U=torch.stack((d['x'],d['y']),2)
    hj=_harmonic_jet(method,g,x,harm,1)
    if hj is not None:U=torch.cat((U,torch.stack((hj['x'],hj['y']),1)[:,None,:]),1)
    return U


def local_operator_basis(x,tanh,g,power):
    """PDE images of the local gradient features, without harmonic columns."""
    d=_structured_jet(x,tanh,g,power,3)
    return torch.stack((d['x']-d['xxx']-d['xyy'],d['y']-d['xxy']-d['yyy']),2)


def _operator_basis(method,x,tanh,g,harm=None):
    if method=='AD-RaNN':
        d=tanh.jet(x,2);z=torch.zeros_like(d['v'])
        return torch.cat((torch.stack((d['v']-d['xx'],-d['xy']),2),torch.stack((-d['xy'],d['v']-d['yy']),2)),1)
    power=3 if method in Q3_METHODS else 1
    Op=local_operator_basis(x,tanh,g,power)
    hj=_harmonic_jet(method,g,x,harm,3)
    if hj is not None:
        hop=torch.stack((hj['x']-hj['xxx']-hj['xyy'],hj['y']-hj['xxy']-hj['yyy']),1)
        Op=torch.cat((Op,hop[:,None,:]),1)
    return Op


def _div_basis(method,x,tanh,g,harm=None):
    if method=='AD-RaNN':
        d=tanh.jet(x,1);return torch.cat((d['x'],d['y']),1)
    power=3 if method in Q3_METHODS else 1
    d=_structured_jet(x,tanh,g,power,2);div=d['xx']+d['yy']
    hj=_harmonic_jet(method,g,x,harm,2)
    if hj is not None:div=torch.cat((div,(hj['xx']+hj['yy'])[:,None]),1)
    return div


def _curl_basis(method,x,tanh,g,harm=None):
    if method=='AD-RaNN':
        d=tanh.jet(x,1);return torch.cat((-d['y'],d['x']),1)
    power=3 if method in Q3_METHODS else 1
    d=_structured_jet(x,tanh,g,power,2);curl=d['yx']-d['xy']
    hj=_harmonic_jet(method,g,x,harm,2)
    if hj is not None:curl=torch.cat((curl,(hj['yx']-hj['xy'])[:,None]),1)
    return curl


class Solution:
    def __init__(self,case,cfg,c,tanh,harm):self.case=case;self.cfg=cfg;self.c=c.detach();self.tanh=tanh;self.harm=harm
    @property
    def device(self):return self.c.device
    @property
    def dtype(self):return self.c.dtype
    def u(self,x):return torch.einsum('nkd,k->nd',_u_basis(self.cfg.method,x,self.tanh,self.case.geometry,self.harm),self.c)
    def operator(self,x):return torch.einsum('nkd,k->nd',_operator_basis(self.cfg.method,x,self.tanh,self.case.geometry,self.harm),self.c)
    def divergence(self,x):return _div_basis(self.cfg.method,x,self.tanh,self.case.geometry,self.harm)@self.c
    def curl(self,x):return _curl_basis(self.cfg.method,x,self.tanh,self.case.geometry,self.harm)@self.c


def solve(case,interior,boundary,cfg,harm=None):
    if cfg.method not in METHODS:raise ValueError(cfg.method)
    synchronize(interior.device); t0=time.perf_counter()
    initial=cfg.p0_groups if cfg.p0_groups is not None else (cfg.p0_x,cfg.p0_y)
    tanh=TanhFeatures(cfg.m,case.geometry,cfg.seed,initial,interior.device,interior.dtype)
    p0=torch.as_tensor(initial,device=interior.device,dtype=interior.dtype)
    raw=torch.log(p0).detach().requires_grad_(True)
    p_min=torch.as_tensor(cfg.p_min,device=interior.device,dtype=interior.dtype)
    p_max=torch.as_tensor(cfg.p_max,device=interior.device,dtype=interior.dtype)
    opt=torch.optim.Adam([raw],lr=cfg.ad_lr);hist=[];best=None;q3=cfg.method in Q3_METHODS
    # Exact forcing and all zero right-hand sides are constants: never keep graphs for them.
    with torch.no_grad():
        forcing_rhs=(cfg.w_pde*case.forcing(interior).reshape(-1)).detach()
        zero_i=torch.zeros(len(interior),device=interior.device,dtype=interior.dtype)
        zero_b=torch.zeros(len(boundary.points),device=interior.device,dtype=interior.dtype)
    def assemble():
        Op=_operator_basis(cfg.method,interior,tanh,case.geometry,harm);nv=Op.shape[1]
        rows=[cfg.w_pde*Op.permute(0,2,1).reshape(-1,nv)];rhs=[forcing_rhs];blocks={'pde':(0,2*len(interior),cfg.w_pde)};cur=2*len(interior)
        if cfg.method=='AD-RaNN':
            curl=_curl_basis(cfg.method,interior,tanh,case.geometry,harm)
            rows.append(cfg.w_curl*curl);rhs.append(zero_i);blocks['curl']=(cur,cur+len(interior),cfg.w_curl);cur+=len(interior)
            Ub=_u_basis(cfg.method,boundary.points,tanh,case.geometry,harm)
            tau=torch.einsum('nkd,nd->nk',Ub,boundary.tangents_ccw)
            rows.append(cfg.w_tangential*tau);rhs.append(zero_b);blocks['tangential']=(cur,cur+len(boundary.points),cfg.w_tangential);cur+=len(boundary.points)
        # Q1 leaves div boundary soft; Q3 enforces it exactly and does not assemble these rows.
        if not q3:
            divb=_div_basis(cfg.method,boundary.points,tanh,case.geometry,harm)
            rows.append(cfg.w_boundary_div*divb);rhs.append(zero_b);blocks['boundary_div']=(cur,cur+len(boundary.points),cfg.w_boundary_div);cur+=len(boundary.points)
        return torch.cat(rows),torch.cat(rhs),blocks
    # step 0 is the untouched initial state; step k follows k Adam updates.
    for k in range(max(0,cfg.ad_steps)+1):
        p=torch.minimum(torch.maximum(torch.exp(raw),p_min),p_max);tanh.set_p(p);A,b,blocks=assemble()
        c=ridge_least_squares(A.detach(),b.detach(),cfg.ridge_lambda,backend=cfg.ad_backend)
        res=A@c-b;loss=ridge_objective(res,c,cfg.ridge_lambda)
        row={'step':k,'objective':float(loss.detach()),'r':p.detach().cpu().tolist()}
        for name,(i,j,w) in blocks.items():row[f'{name}_rms']=float((torch.sqrt(torch.mean(res[i:j]**2))/w).detach())
        hist.append(row)
        if best is None or row['objective']<best[0]:best=(row['objective'],raw.detach().clone(),k,row)
        if k == max(0,cfg.ad_steps):
            del A,b,c,res,loss
            break
        opt.zero_grad(set_to_none=True);loss.backward()
        row['grad_log_r']=raw.grad.detach().cpu().tolist()
        opt.step()
        with torch.no_grad():raw.copy_(torch.minimum(torch.maximum(raw,torch.log(p_min)),torch.log(p_max)))
        del A,b,c,res,loss
    # Best AD parameters are detached; final assembly and LS need no graph at all.
    with torch.no_grad():
        p=torch.minimum(torch.maximum(torch.exp(best[1]),p_min),p_max);tanh.set_p(p);A,b,blocks=assemble();c=ridge_least_squares(A,b,backend=cfg.final_backend);res=A@c-b
        synchronize(interior.device); info={'Reported count':len(c),'matrix':list(A.shape),'assembled_blocks':list(blocks),'best_ad_iteration':best[2],'adaptive_r_u':p.cpu().tolist(),'adapt_history':hist,'boundary_factor':'Q3' if q3 else ('none' if cfg.method=='AD-RaNN' else 'Q1'),'harmonic_type':'explicit' if cfg.method in EXPLICIT_HARMONIC_METHODS else ('numerical' if cfg.method in NUMERICAL_HARMONIC_METHODS else 'none'),'ad_ridge_lambda':cfg.ridge_lambda,'final_ridge_lambda':0.,'train_or_solve_time':time.perf_counter()-t0}
        for name,(i,j,w) in blocks.items():info[f'final_{name}_rms']=float(torch.sqrt(torch.mean(res[i:j]**2))/w)
        if cfg.method in HARMONIC_METHODS:info['harmonic_coefficient']=float(c[-1])
    return Solution(case,cfg,c,tanh,harm),hist,info

# Case execution workflow used by run.py and parameter sweeps.
import time
import torch
from collocation import resolve_device
from methods.ad3o.harmonic.harmonic_log import HarmonicPotential


def prepare(cfg, device=None):
    torch.set_default_dtype(torch.float64)
    device = resolve_device(device or cfg['performance']['device'])
    if device.type == 'cpu':
        torch.set_num_threads(int(cfg['performance'].get('torch_threads', 1)))
    params = cfg['problem']
    geometry = AnnulusGeometry(params['r_inner'], params['r_outer'])
    case = IrrotationalAnnulusCase(geometry, params['harmonic_coeff'])
    return case, device


def prepare_harmonic(case, cfg, device, results_dir=None):
    hcfg = cfg['harmonic']
    from methods.ad3o.harmonic.harmonic_log import ALGORITHM_VERSION
    signature_data = {'problem': cfg['problem'], 'harmonic': hcfg, 'sampling': {k: v for k, v in cfg['sampling'].items() if k.startswith('harmonic_')}}
    signature_data['algorithm_version']=ALGORITHM_VERSION
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()[:16]
    checkpoint = Path(results_dir or Path(__file__).resolve().parents[2] / 'results' / 'annulus_hodge') / 'harmonic' / 'harmonic.pt'
    if checkpoint.exists():
        with checkpoint.open('rb') as stream:payload = load_payload(stream, map_location='cpu')
        metadata = dict(payload['metadata'])
        # A legacy checkpoint without timing cannot support full-cost reporting;
        # rebuild it rather than silently reporting zero or the loading latency.
        if 'harmonic_time' in metadata and metadata.get('TimingScopeVersion') == VERSION and metadata.get('cache_signature') == signature:
            source = AnnulusLogSources(hcfg['m'], case.geometry, hcfg['seed'], p=payload['p'], device=device, dtype=torch.get_default_dtype())
            model = HarmonicPotential(source, payload['coefficients'].to(device=device, dtype=torch.get_default_dtype()), metadata)
            if 'h_exact_rel_l2' not in metadata:
                metadata.update(_harmonic_exact_error(case, model, hcfg['seed'] + 60031))
            _report_harmonic(signature, 'loaded', metadata)
            return model, metadata
    if device.type == 'cuda': torch.cuda.synchronize(device)
    started = time.perf_counter()
    r_init, r_info = hcfg['initial_r'], {'mode': 'manual'}
    interior, boundary = make_cloud(cfg['sampling']['harmonic_interior'], cfg['sampling']['harmonic_boundary_outer'], cfg['sampling']['harmonic_boundary_inner'], case.geometry, hcfg['seed'] + 101, device)
    model, history, info = solve_harmonic(
        case.geometry, interior, boundary, m=hcfg['m'], seed=hcfg['seed'],
        ad_steps=hcfg['steps'], ad_lr=hcfg['lr'], ridge=hcfg['ridge'],
        initial_r=r_init, w_boundary=hcfg['boundary_weight'],
    )
    info['initial_r'] = r_init
    info['initial_r_info'] = r_info
    if device.type == 'cuda': torch.cuda.synchronize(device)
    info['harmonic_time'] = time.perf_counter() - started - info['harmonic_verification_time']
    info['cache_signature'] = signature
    info['adapt_history'] = history
    info['construction_settings'] = signature_data
    info.update(_harmonic_exact_error(case, model, hcfg['seed'] + 60031))
    model.metadata = info
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open('wb') as stream:save_payload({'p': model.source.p.detach().cpu(), 'coefficients': model.coefficients.detach().cpu(), 'metadata': info}, stream)
    _report_harmonic(signature, 'computed', info)
    return model, info


@torch.no_grad()
def _harmonic_exact_error(case, model, seed):
    """Compare a numerical annulus harmonic field with the analytic field."""
    points, weights = sample_mc(4000, case.geometry, seed, model.device, model.dtype)
    j = model.jet(points, 1)
    pred = torch.stack((j['x'], j['y']), dim=1)
    exact = case.harmonic(points)
    err = torch.sqrt((weights[:, None] * (pred - exact).square()).sum())
    norm = torch.sqrt((weights[:, None] * exact.square()).sum()).clamp_min(1e-30)
    return {'h_exact_rel_l2': float(err / norm), 'h_exact_l2': float(err)}


def run_case(case, cfg, device, method, m, seed, harmonic=None, return_solution=False,
             r_init=None, harmonic_time=None):
    if method in NUMERICAL_HARMONIC_METHODS and harmonic is not None and 'harmonic_time' in harmonic.metadata:
        harmonic_time=harmonic.metadata['harmonic_time']
    elif harmonic_time is None:
        harmonic_time=(harmonic.metadata['harmonic_time']
                       if method in NUMERICAL_HARMONIC_METHODS and harmonic is not None else 0.0)
    started = time.perf_counter()
    scfg, acfg, weights = cfg['sampling'], cfg['adapt'], cfg['weights']
    if r_init is None:
        raise ValueError('r_init must be supplied from configuration')
    r_init = torch.as_tensor(r_init, dtype=torch.get_default_dtype()).tolist()
    split = len(r_init) == 2 and isinstance(r_init[0], list)
    interior, boundary = make_cloud(scfg['interior'], scfg['boundary_outer'], scfg['boundary_inner'], case.geometry, seed + 101, device)
    if scfg.get('mode', 'random') == 'polar_grid':
        interior = sample_polar_grid(scfg['radial'], scfg['angular'], case.geometry,
                                     device, torch.get_default_dtype())
    fit = Config(
        method=method, m=m, seed=seed + 100,
        p0_x=r_init[0][0] if split else r_init[0],
        p0_y=r_init[0][1] if split else r_init[1],
        ad_steps=acfg['steps'], ad_lr=acfg['lr'], ridge_lambda=acfg['ridge'],
        p_min=acfg['r_min'], p_max=acfg['r_max'],
        w_pde=weights['pde'], w_curl=weights['curl'],
        w_tangential=weights['tangential'], w_boundary_div=weights['boundary_div'],
        ad_backend=cfg['linear']['adapt_backend'], final_backend=cfg['linear']['final_backend'],
        p0_groups=tuple(tuple(v) for v in r_init) if split else None,
    )
    solution, _, info = solve(case, interior, boundary, fit, harmonic)
    q = cfg['quadrature']
    synchronize(device); error_started=time.perf_counter()
    errors = compute_errors(solution, q['error_radial'], q['error_angular'], q['boundary_angular'], cfg['chunking']['eval_chunk_size'])
    synchronize(device); error_time=time.perf_counter()-error_started
    row = {
        'Method': method, 'm': int(m), 'seed': int(seed), 'Reported count': info['Reported count'],
        'Relative L2 Error u': errors['Relative L2 Error u'],
        'Structure Error': errors['L2(curl u)'],
        'Boundary Tangential Error': errors['Boundary Tangential Error'],
        'Boundary Div Error': errors['Boundary Div Error'],
        'r_init_x': r_init[0][0] if split else r_init[0],
        'r_init_y': r_init[0][1] if split else r_init[1],
        'r_final_x': info['adaptive_r_u'][0][0] if split else info['adaptive_r_u'][0],
        'r_final_y': info['adaptive_r_u'][0][1] if split else info['adaptive_r_u'][1],
        'HarmonicTime': float(harmonic_time),
        'TrainSolveTime': info['train_or_solve_time'], 'ErrorEvalTime': error_time,
        'adapt_history': info['adapt_history'],
        'best_ad_iteration': info['best_ad_iteration'],
    }
    # Analytic/no-harmonic methods never inherit a caller's auxiliary cost.
    numerical_harmonic = method in NUMERICAL_HARMONIC_METHODS
    row['HarmonicTime'] = float(harmonic_time) if numerical_harmonic else 0.0
    record(row, main=solution.c.numel(), ts=row['TrainSolveTime'],
           harmonic=coefficient_count(harmonic.coefficients) if numerical_harmonic else 0,
           th=row['HarmonicTime'])
    row['TotalSolveTime'] = row['TSum']
    if split:
        row.update(r2_init_x=r_init[1][0], r2_init_y=r_init[1][1],
                   r2_final_x=info['adaptive_r_u'][1][0], r2_final_y=info['adaptive_r_u'][1][1])
    return (row, solution) if return_solution else row













