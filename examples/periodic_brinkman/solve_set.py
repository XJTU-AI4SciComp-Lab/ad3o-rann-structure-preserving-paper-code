"""Case-specific method assembly and evaluation adapter."""
from __future__ import annotations
from plot import retain_component_grid
from reporting import record, format_run
from .problem import *
from evaluation import absolute_l2_error, relative_l2_error, component_errors, div_error, curl_error, h1_error, h2_error, boundary_error, flux_error, circulation_error
import methods.ad.ad_tanh as AD_TANH_METHOD
import methods.adsp.adsp_tanh_div as ADSP_DIV_METHOD
import methods.ad3o.lifting.lifting_tanh_grad as AD3O_LIFT_METHOD
import methods.ad3o.processor.pro_tanh_div as AD3O_PROC_METHOD


# --- visualize.py ---
"""Independent quadrature metrics and coolwarm solution figures."""
from pathlib import Path
import math
import numpy as np
import torch

@torch.no_grad()
def velocity_and_divergence(x, pairs, r, name, delta, coefficients):
    """Evaluate velocity and the explicit divergence matrix."""
    values = blocks(x, pairs, r.detach(), name, delta, 1)
    velocity = torch.einsum('nki,k->ni', values['U'], coefficients.detach())
    div = torch.einsum('nk,k->n', values['div'], coefficients.detach())
    return velocity, div

@torch.no_grad()
def evaluate(a, pairs, pp, r, name, cu, cp):
    xq,wq=gauss(a.pressure_gauss_order,device=cu.device,dtype=cu.dtype)
    pm=(wq[:,None]*feature(xq,pp,r[-1],0)[0,0]).sum(0)
    del xq,wq
    xe,we=gauss(a.error_gauss_order,device=cu.device,dtype=cu.dtype)
    un,div_u=velocity_and_divergence(xe,pairs,r,name,a.delta,cu)
    pn=(feature(xe,pp,r[-1],0)[0,0]-pm)@cp
    ue,pe,_=exact(xe,a.alpha,a.nu)
    acc={k:float((we*val).sum()) for k,val in [
        ('u',((un-ue)**2).sum(1)),('ue',(ue**2).sum(1)),
        ('p',(pn-pe)**2),('pe',pe**2),('div',div_u**2),
        ('pm',pn),('u1',un[:,0]),('u2',un[:,1])]}
    acc['u'] = float(absolute_l2_error(un, ue, we).square())
    acc['ue'] = float(absolute_l2_error(ue, torch.zeros_like(ue), we).square())
    acc['p'] = float(absolute_l2_error(pn, pe, we).square())
    acc['pe'] = float(absolute_l2_error(pe, torch.zeros_like(pe), we).square())
    acc['div'] = float(div_error(div_u, torch.zeros_like(div_u), we).square())
    del xe,we,un,div_u,pn,ue,pe
    t,wt=gauss_1d(a.boundary_gauss_order,device=cu.device,dtype=cu.dtype)
    z=torch.zeros_like(t);o=torch.ones_like(t)
    left=torch.cat((torch.stack((z,t),1),torch.stack((t,z),1)))
    right=torch.cat((torch.stack((o,t),1),torch.stack((t,o),1)))
    ul=torch.einsum('nki,k->ni',blocks(left,pairs,r,name,a.delta,0)['U'],cu)
    ur=torch.einsum('nki,k->ni',blocks(right,pairs,r,name,a.delta,0)['U'],cu)
    pl=(feature(left,pp,r[-1],0)[0,0]-pm)@cp
    pr=(feature(right,pp,r[-1],0)[0,0]-pm)@cp
    pu=float((wt.repeat(2)*((ul-ur)**2).sum(1)).sum().sqrt())
    pper=float((wt.repeat(2)*(pl-pr)**2).sum().sqrt())
    return acc,pu,pper,pm

@torch.no_grad()
def plot_solution(a, pairs, pp, r, name, cu, cp, pm, path):
    from plot import save_component_triptych
    t = torch.linspace(0, 1, a.n_grid, device=cu.device, dtype=cu.dtype)
    X, Y = torch.meshgrid(t, t, indexing='xy')
    pts = torch.stack((X.flatten(), Y.flatten()), 1)
    ue, pe, _ = exact(pts, a.alpha, a.nu)
    un = torch.einsum('nki,k->ni', blocks(pts,pairs,r,name,a.delta,0)['U'],cu)
    pn = (feature(pts,pp,r[-1],0)[0,0]-pm)@cp
    def grid(tensor):
        return tensor.detach().cpu().numpy().reshape(a.n_grid,a.n_grid)
    truth = {'u1':grid(ue[:,0]), 'u2':grid(ue[:,1]), 'p':grid(pe)}
    numerical = {'u1':grid(un[:,0]), 'u2':grid(un[:,1]), 'p':grid(pn)}
    path = Path(path)
    paths = []
    for variable, components in (('u', ['u1','u2']), ('p', ['p'])):
        paths += save_component_triptych(truth, numerical, components,
                    grid(X), grid(Y), np.ones((a.n_grid,a.n_grid),dtype=bool),
                    path.with_name(variable+'_'+path.name))
    return paths


def plot_history(history, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps=[row['step'] for row in history]
    fig, axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    axes[0].semilogy(steps,[max(row['objective'],1e-300) for row in history],marker='o')
    None;axes[0].set_xlabel('Iteration')
    radii=np.asarray([row['r'] for row in history])
    for k in range(radii.shape[1]):
        label='p' if k==radii.shape[1]-1 else f'u{k+1}'
        for j,axis in enumerate(('x','y')):
            axes[1].plot(steps,radii[:,k,j],label=f'{label}: r_{axis}')
    None;axes[1].set_xlabel('Iteration');axes[1].legend(fontsize=7)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160);plt.close(fig)




# --- solver.py ---
"""AD radius training, final least squares, and per-method experiment workflow."""
import math
import time
from pathlib import Path
from types import SimpleNamespace
import torch
from collocation import synchronize
from collocation import resolve_device


def image_paths(a, method):
    suffix = f'{method}_m{a.m_u}_mp{a.m_p}_seed{a.seed}.png'
    return Path(a.figures_dir) / suffix, Path(a.results_dir) / 'ad_history' / suffix


def least_squares_description(device, backend):
    """Return the actual library, driver, and execution device used by least squares."""
    device = torch.device(device)
    if backend == 'scipy':
        return 'scipy.linalg.lstsq', 'gelsd', 'cpu'
    if backend == 'torch':
        return ('torch.linalg.svd', 'svd', str(device)) if device.type == 'cuda' else (
            'torch.linalg.lstsq', 'gelsd', str(device))
    raise ValueError('linear.backend must be torch or scipy')


def lstsq(A, b, ridge, rcond, diagnostics=True, **settings):
    """Fit the original coefficients, without column normalization."""
    backend=settings.get('backend','torch')
    if backend not in ('torch','scipy'):
        raise ValueError('linear.backend must be torch or scipy')
    if backend=='scipy':
        import numpy as np
        from scipy.linalg import lstsq as scipy_lstsq
        with torch.no_grad():
            n,m=A.shape;extra=m if ridge else 0
            matrix=np.zeros((n+extra,m),dtype=np.float64,order='F')
            matrix[:n]=A.detach().cpu().numpy()
            rhs=np.zeros(n+extra,dtype=np.float64);rhs[:n]=b.detach().cpu().numpy()
            if ridge:np.fill_diagonal(matrix[n:],math.sqrt(ridge))
            solution,_,rank,singular=scipy_lstsq(matrix,rhs,cond=rcond,lapack_driver='gelsd',
                                                  overwrite_a=True,overwrite_b=True,check_finite=False)
            c=torch.as_tensor(solution.copy(),device=A.device,dtype=A.dtype)
            values=torch.as_tensor([] if singular is None else singular.copy(),dtype=A.dtype)
        info={'rank':int(rank),'singular_values':values if diagnostics else torch.empty(0)}
        return c,SimpleNamespace(rank=info['rank'],singular_values=info['singular_values'],
                backend='scipy',device='cpu',driver='gelsd',matrix_shape=[n+extra,m])
    with torch.no_grad():
        n,m=A.shape;extra=m if ridge else 0
        matrix=torch.zeros((n+extra,m),device=A.device,dtype=A.dtype)
        matrix[:n].copy_(A.detach())
        rhs=torch.zeros(n+extra,device=b.device,dtype=b.dtype);rhs[:n].copy_(b.detach())
        if ridge:matrix[n:].diagonal().fill_(math.sqrt(ridge))
        if A.is_cuda:
            U,singular,Vh=torch.linalg.svd(matrix,full_matrices=False)
            keep=singular>rcond*singular[0];inverse=torch.zeros_like(singular);inverse[keep]=singular[keep].reciprocal()
            c=Vh.mT@(inverse*(U.mT@rhs));rank=int(keep.sum());driver='svd'
        else:
            answer=torch.linalg.lstsq(matrix,rhs,driver='gelsd',rcond=rcond)
            c=answer.solution;rank=int(answer.rank);singular=answer.singular_values;driver='gelsd'
    values=singular.detach().cpu() if diagnostics else torch.empty(0)
    return c,SimpleNamespace(rank=rank,singular_values=values,backend='torch',device=str(A.device),
                             driver=driver,matrix_shape=[n+extra,m])


def solve_final(A, b, rcond, **settings):
    return lstsq(A, b, 0.0, rcond, **settings)


def assemble_system(a, x, f, pairs, pp, r, name, cache=None):
    """Full-domain assembly; track only the radius graph during AD training."""
    penalized = name in ('AD-RaNN', 'AD3O-RaNN-u')
    v = blocks(x, pairs, r, name, a.delta, 2,
               need_grad=False, need_div=penalized, cache=cache)
    q = feature(x, pp, r[-1], 1, None if cache is None else cache['embedding'])
    A = torch.cat((a.alpha*v['U']-a.nu*v['Lap'],
                   torch.stack((q[1,0],q[0,1]),2)),1)
    A = A.permute(0,2,1).reshape(2*len(x),-1)
    b = f.flatten()
    if penalized:
        D = torch.cat((v['div'],x.new_zeros((len(x),a.m_p))),1)
        A = torch.cat((A,D*(a.w_div)))
        b = torch.cat((b,x.new_zeros(len(x))))
    return A,b


def radius_objective(A, b, coefficients, ridge):
    """Envelope objective for the original, unnormalized output coefficients."""
    coefficients = coefficients.detach()
    residual = A@coefficients-b
    return residual.square().sum()+ridge*coefficients.square().sum(), residual


def run(a):
    if a.m_u<1 or a.m_p<1 or a.ad_steps<1:raise ValueError('m and ad_steps must be positive')
    if any(s.endswith(('-phi','-u')) for s in a.methods) and a.m_u%4:raise ValueError('local methods require total m_u divisible by four')
    device=resolve_device(a.device)
    adapt_settings=dict(backend=a.ad_lstsq_backend)
    final_settings=dict(backend=a.final_lstsq_backend)
    if a.show_iterations: print(f'Case: {CASE_NAME}; storage/AD: {device}; AD least squares: {a.ad_lstsq_backend} with ridge; final least squares: {a.final_lstsq_backend} without ridge',flush=True)
    root=Path(a.results_dir);rows=[]
    for name in a.methods:
        local=name.endswith(('-phi','-u'));nf=4 if local else 1
        if device.type=='cuda':torch.cuda.synchronize(device)
        synchronize(a.device); started=time.perf_counter()
        n_interior=a.n_interior
        if n_interior % 4:
            raise ValueError('periodic sampling.interior must be divisible by four')
        n_per_region=n_interior//4
        g=torch.Generator().manual_seed(a.seed+101)
        pieces=[]
        for iy in range(2):
            for ix in range(2):
                q=torch.rand(n_per_region,2,generator=g)
                pieces.append((q+torch.tensor([ix,iy],dtype=q.dtype))/2)
        x=torch.cat(pieces).to(device)
        f=exact(x,a.alpha,a.nu)[2]
        pp=tuple(t.to(device) for t in mother(a.m_p,a.seed+10003))
        pairs=[tuple(t.to(device) for t in mother(a.m_u//nf,a.seed+103+104729*k))
               for k in range(nf)]
        cache=training_cache(x,name,a.delta)
        initial_r=torch.as_tensor(a.r,device=device,dtype=x.dtype).reshape(1,2)
        theta=initial_r.expand(nf+1,-1).clone().log().requires_grad_();opt=torch.optim.Adam([theta],lr=a.ad_lr)
        history=[];best=None
        # step 0 is the untouched initial radius; step k follows k updates.
        for step in range(a.ad_steps+1):
            r=theta.exp();A,b=assemble_system(a,x,f,pairs,pp,r,name,cache);c,ans=lstsq(A,b,a.ad_ridge,a.rcond,diagnostics=False,**adapt_settings)
            loss,residual=radius_objective(A,b,c,a.ad_ridge)
            value=float(loss.detach())
            if not math.isfinite(value):raise FloatingPointError(f'{name}: nonfinite AD objective at step {step+1}')
            entry={'step':step,'objective':value,'residual_norm':float(torch.linalg.vector_norm(residual.detach())), 'r':r.detach().tolist()}
            for k,rr in enumerate(entry['r']):
                label='p' if k==nf else f'u{k+1}'
                entry[f'r_{label}_x'],entry[f'r_{label}_y']=rr
            history.append(entry)
            if a.show_iterations:
                print(f'  [{name}] AD state {step}/{a.ad_steps}: objective={value:.8e}, residual={entry["residual_norm"]:.8e}, r={entry["r"]}',flush=True)
            if best is None or float(loss.detach())<best[0]:best=(float(loss.detach()),r.detach().clone(),step)
            if step == a.ad_steps:
                del A,b,c,ans,loss,residual,r
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            entry['grad_log_r']=theta.grad.detach().tolist()
            opt.step()
            del A,b,c,ans,loss,residual,r
        opt.zero_grad(set_to_none=True)
        del opt,theta
        if device.type=='cuda':torch.cuda.synchronize(device)
        r=best[1]
        with torch.no_grad():
            A,b=assemble_system(a,x,f,pairs,pp,r,name,cache)
            c,ans=solve_final(A,b,a.rcond,**final_settings)
        if device.type=='cuda':torch.cuda.synchronize(device)
        synchronize(a.device); solve_time=time.perf_counter()-started
        nv=len(c)-a.m_p;cu=c[:nv];cp=c[nv:]
        matrix_shape=list(A.shape)
        del A,b
        synchronize(a.device); error_started=time.perf_counter();acc,pu,pper,pm=evaluate(a,pairs,pp,r,name,cu,cp); synchronize(a.device); error_time=time.perf_counter()-error_started
        vals=ans.singular_values
        row={'case_name':CASE_NAME,'Method':name,'m_u':a.m_u,'m_p':a.m_p,'seed':a.seed,'Reported count':len(c),'velocity_DOF':nv,'pressure_DOF':a.m_p,'matrix':matrix_shape,
             'solve_matrix':ans.matrix_shape,
             'storage_device':str(device),'lstsq_backend':ans.backend,
             'lstsq_device':ans.device,'lstsq_driver':ans.driver,
             'best_ad_iteration':best[2],'best_ad_objective':best[0],
             'Relative L2 Error u':math.sqrt(acc['u']/acc['ue']),'L2 Error u':math.sqrt(acc['u']),
             'Relative L2 Error p':math.sqrt(acc['p']/acc['pe']),'L2 Error p':math.sqrt(acc['p']),
             'L2(div u)':math.sqrt(acc['div']),'divergence_evaluation':'explicit_basis_jet','Periodic Velocity Error':pu,'Periodic Pressure Error':pper,
             '|mean(p)|':abs(acc['pm']),'mean_u':[acc['u1'],acc['u2']],
             'harmonic_coefficients':cu[-2:].tolist() if name.startswith('AD3O') else None,
             'harmonic_dimension':2 if name.startswith('AD3O') else 0,'harmonic_localized':False,
             'final_r':r.tolist(),'features_per_patch':a.m_u//nf,'patch_count':nf,
             'delta':a.delta if local else None,'rank':int(ans.rank),
             'condition':float(vals[0]/vals[-1]) if len(vals) and vals[-1]>0 else None,
             'ad_ridge':a.ad_ridge,'final_ridge':0.0,'column_normalized':False,
             'initial_r':[list(map(float,a.r)) for _ in range(nf+1)],
             'n_interior':n_interior,
             'TrainSolveTime':solve_time,
             'ErrorEvalTime':error_time,
             'error_quadrature':'tensor_Gauss_Legendre',
             'boundary_quadrature':'Gauss_Legendre','boundary_gauss_order':a.boundary_gauss_order,
             'error_gauss_order':a.error_gauss_order,'pressure_gauss_order':a.pressure_gauss_order}
        record(row, main=len(c), ts=solve_time, pressure=len(cp), pressure_mode='joint')
        row['HarmonicTime']=0.0; row['TotalSolveTime']=row['TSum']
        tag=f'{CASE_NAME}_{name}_mu{a.m_u}_mp{a.m_p}_seed{a.seed}'
        if not a.no_plot:
            solution_path,history_path=image_paths(a,name)
            row['Figure']=plot_solution(a,pairs,pp,r,name,cu,cp,pm,solution_path)
        rows.append(row)
        if a.show_iterations: print(format_run(row), flush=True)
    return rows
from types import SimpleNamespace
from collocation import resolve_device
_CASE_ROOT = Path(__file__).resolve().parents[2]

def build_args(cfg, method=None, m_u=None, m_p=None, seed=None, device=None,
               show_iterations=True, plot=None):
    single = cfg['example']; perf = cfg['performance']; vis = cfg['visualization']
    selected = ([method] if method is not None else list(single.get('methods',cfg['methods'])) if show_iterations else list(cfg['methods']))
    resolved = resolve_device(device or perf['device'])
    return SimpleNamespace(
        methods=selected, m_u=int(m_u if m_u is not None else single.get('m_u', single.get('m_L'))), m_p=int(m_p or single['m_p']),
        r=tuple(cfg['adapt']['r_init']), seed=int(single['seed'] if seed is None else seed),
        alpha=float(cfg['problem']['alpha']), nu=float(cfg['problem']['nu']),
        delta=float(cfg['features']['overlap']), ad_steps=int(cfg['adapt']['steps']),
        ad_lr=float(cfg['adapt']['lr']), ad_ridge=float(cfg['adapt']['ridge']),
        device=str(resolved), ad_lstsq_backend=str(cfg['linear']['adapt_backend']),
        final_lstsq_backend=str(cfg['linear']['final_backend']), rcond=float(cfg['linear']['rcond']),
        w_div=float(cfg['weights']['divergence']), n_interior=int(cfg['sampling']['interior']),
        error_gauss_order=int(cfg['quadrature']['error_order']),
        pressure_gauss_order=int(cfg['quadrature']['pressure_order']),
        boundary_gauss_order=int(cfg['quadrature']['boundary_order']),
        n_grid=int(vis['grid_size']), num_threads=int(perf.get('torch_threads', 1)),
        no_plot=not (vis.get('enabled', True) if plot is None else plot),
        show_iterations=bool(show_iterations),
        results_dir=str(_CASE_ROOT / 'results' / 'periodic_brinkman'),
        figures_dir=str(_CASE_ROOT / 'figures' / 'periodic_brinkman'))

















