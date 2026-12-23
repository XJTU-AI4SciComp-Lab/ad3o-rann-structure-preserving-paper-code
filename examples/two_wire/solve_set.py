"""Case-specific method assembly and evaluation adapter."""
from __future__ import annotations
from plot import retain_component_grid
from reporting import record, coefficient_count, VERSION
from linear_solver import ridge_objective
from .problem import *
from evaluation import absolute_l2_error, relative_l2_error, component_errors, div_error, curl_error, h1_error, h2_error, boundary_error, flux_error, circulation_error
import methods.ad.ad_tanh as AD_TANH_METHOD
import methods.adsp.adsp_tanh_div as ADSP_DIV_METHOD
import methods.ad3o.lifting.lifting_tanh_grad as AD3O_LIFT_METHOD
import methods.ad3o.processor.pro_tanh_div as AD3O_PROC_METHOD


# --- visualize.py ---
"""Chunked numerical metrics and unified two-wire figures."""
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt


def compute_errors(solution,boundary,n_mc=50000,seed=7011,chunk=1024):
    pts,w=sample_two_hole_monte_carlo(n_mc,solution.case.geometry,seed=seed,device=solution.device,dtype=solution.dtype)
    se,sx,sy,den,denx,deny,sd,sc=[torch.zeros((),device=solution.device,dtype=solution.dtype) for _ in range(8)]
    for lo in range(0,n_mc,chunk):
            x=pts[lo:lo+chunk]; ww=w[lo:lo+chunk]
            pred=solution.H(x); exact=solution.case.exact_H(x); e=pred-exact
            se+=torch.sum(ww*torch.sum(e*e,1)); sx+=torch.sum(ww*e[:,0]**2); sy+=torch.sum(ww*e[:,1]**2)
            den+=torch.sum(ww*torch.sum(exact*exact,1)); denx+=torch.sum(ww*exact[:,0]**2); deny+=torch.sum(ww*exact[:,1]**2)
            # Use the explicit basis jets used by the solver.
            div = solution.divergence(x)
            curl = solution.curl(x)
            sd+=torch.sum(ww*div*div); sc+=torch.sum(ww*curl*curl)
    with torch.no_grad():
        bn=torch.sum((solution.H(boundary.points)-solution.case.exact_H(boundary.points))*boundary.normals,1)
        be=boundary_error(bn, torch.zeros_like(bn), boundary.weights)
        cir=[]
        for cid,target in zip((1,2),solution.case.currents):
            q=boundary.component_ids==cid
            val=torch.sum(torch.sum(solution.H(boundary.points[q])*boundary.tangents_ccw[q],1)*boundary.weights[q])
            cir.append(float(circulation_error(val,target).cpu()))
    return {"Relative L2 Error":float(torch.sqrt(se/den).cpu()),"relL2_Hx":float(torch.sqrt(sx/denx).cpu()),
            "relL2_Hy":float(torch.sqrt(sy/deny).cpu()),"L2(div H)":float(torch.sqrt(sd).cpu()),
            "L2(curl H)":float(torch.sqrt(sc).cpu()),"Boundary Error":float(be.cpu()),
            "circulation_error":cir}


def _boundaries(ax,g):
    for center,r in [(g.outer_center,g.outer_radius),*zip(g.hole_centers,g.hole_radii)]: ax.add_patch(plt.Circle(center,r,fill=False,color="k",lw=.6))


def plot_solution(solution,name,save_dir,*,m_lift=None,m_exact=None,seed=None,n_grid=181,show=False):
    save_dir=Path(save_dir); save_dir.mkdir(parents=True,exist_ok=True); g=solution.case.geometry
    xs,ys,xx,yy,allpts,mask=make_plot_grid(n_grid,g,device=solution.device,dtype=solution.dtype)
    with torch.no_grad(): exact=solution.case.exact_H(allpts[mask]).cpu().numpy(); pred=solution.H(allpts[mask]).cpu().numpy()
    arrays=[]
    for comp in range(2):
        for val in (exact[:,comp],pred[:,comp],np.abs(pred[:,comp]-exact[:,comp])):
            z=np.full(n_grid*n_grid,np.nan); z[mask.cpu().numpy()]=val; arrays.append(z.reshape(n_grid,n_grid))
    fig,axes=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    titles=("Exact Hx","Numerical Hx","Absolute Error","Exact Hy","Numerical Hy","Absolute Error")
    for row in range(2):
        vmax=max(np.nanmax(np.abs(arrays[3*row])),np.nanmax(np.abs(arrays[3*row+1])))
        for col in range(3):
            k=3*row+col
            if col<2: im=axes[row,col].imshow(arrays[k],origin="lower",extent=(-1,1,-1,1),cmap="coolwarm",vmin=-vmax,vmax=vmax)
            else: im=axes[row,col].imshow(arrays[k],origin="lower",extent=(-1,1,-1,1),cmap="coolwarm",vmin=0)
            _boundaries(axes[row,col],g); axes[row,col].set_aspect("equal")
            axes[row,col].set_xlabel('x'); axes[row,col].set_ylabel('y')
            fig.colorbar(im,ax=axes[row,col],shrink=.78)
    suffix=""
    if m_lift is not None: suffix+=f"_mL{int(m_lift)}"
    if m_exact is not None: suffix+=f"_mExact{int(m_exact)}"
    if seed is not None: suffix+=f"_seed{int(seed)}"
    path=save_dir/f"{name}{suffix}_field.png"; fig.savefig(path,dpi=240); plt.close(fig)
    if show: plt.show()
    return retain_component_grid(path, ('Hx','Hy'))


def plot_harmonic_basis(model,geometry,save_dir,*,m=None,seed=None,n_grid=181,show=False):
    save_dir=Path(save_dir); save_dir.mkdir(parents=True,exist_ok=True)
    _,_,_,_,allpts,mask=make_plot_grid(n_grid,geometry,device=model.device,dtype=model.dtype); mk=mask.cpu().numpy(); paths=[]
    with torch.no_grad(): omega=model.raw_potentials(allpts[mask]).cpu().numpy(); h=model.fields(allpts[mask]).cpu().numpy()
    suffix=""
    if m is not None: suffix+=f"_m{int(m)}"
    if seed is not None: suffix+=f"_seed{int(seed)}"
    for i in range(2):
        z=np.full(n_grid*n_grid,np.nan); z[mk]=omega[:,i]; fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(z.reshape(n_grid,n_grid),origin="lower",extent=(-1,1,-1,1),cmap="coolwarm"); _boundaries(ax,geometry); ax.set_aspect("equal"); fig.colorbar(im,ax=ax); p=save_dir/f"harmonic_omega{i+1}{suffix}.png"; fig.savefig(p,dpi=220,bbox_inches="tight"); plt.close(fig); paths.append(str(p.resolve()))
        fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
        for c,title in enumerate((f"h{i+1},x",f"h{i+1},y")):
            z=np.full(n_grid*n_grid,np.nan); z[mk]=h[:,i,c]; im=axes[c].imshow(z.reshape(n_grid,n_grid),origin="lower",extent=(-1,1,-1,1),cmap="coolwarm"); _boundaries(axes[c],geometry); axes[c].set_aspect("equal"); fig.colorbar(im,ax=axes[c])
        p=save_dir/f"harmonic_h{i+1}{suffix}.png"; fig.savefig(p,dpi=220); plt.close(fig); paths.append(str(p.resolve()))
    if show: plt.show()
    return paths





# --- solver.py ---
"""AD-RaNN, divergence-free ADSP-RaNN, and canonical AD3O-RaNN."""
from dataclasses import dataclass
import time, json, hashlib
import numpy as np
import torch
from scipy.linalg import lstsq as scipy_lstsq
from collocation import synchronize

METHODS=("AD-RaNN","ADSP-RaNN","AD3O-RaNN-tanh","AD3O-RaNN-log","AD3O-combine")
LOG_METHODS=("AD3O-RaNN-log","AD3O-combine")
_REPORTED_AUXILIARY=set()
def _report_auxiliary(kind,signature,source,metrics):
    key=(kind,signature)
    if key in _REPORTED_AUXILIARY:return
    _REPORTED_AUXILIARY.add(key)
    if kind=='lifting':
        print(f"[auxiliary] lifting ({source}) normal={metrics.get('train_rms',float('nan')):.3e} div={metrics.get('div_error',0.):.3e} curl={metrics.get('curl_error',0.):.3e}",flush=True)
    else:
        print(f"[auxiliary] harmonic ({source}) div={metrics.get('h_div',0.):.3e} curl={metrics.get('h_curl',0.):.3e} trace={metrics.get('h_normal',0.):.3e}",flush=True)

@dataclass
class WireConfig:
    method:str="ADSP-RaNN"; m_lift:int=100; m_exact:int=0; seed:int=1; p0_x:float=5.; p0_y:float=5.
    ad_steps:int=10; ad_lr:float=.03; ridge_lambda:float=1e-12
    w_div:float=1.; w_curl:float=1.; w_normal:float=10.; w_circulation:float=10.; assembly_chunk:int=2048
    ad_lstsq_backend:str="torch"; final_lstsq_backend:str="scipy"
    show_iterations:bool=True
    log_initial_r:tuple=((1.,1.),(1.,1.),(1.,1.))
    lifting_steps:int=4; lifting_lr:float=.03; lifting_ridge:float=1e-12
    lifting_w_div:float=1.; lifting_w_normal:float=10.
    lifting_ad_backend:str="torch"; lifting_final_backend:str="torch"


def _solve(A,b,ridge=0.,backend="torch",rcond=1e-12):
    from methods.ad3o.harmonic.harmonic_log import harmonic_least_squares
    if backend not in ('torch','scipy'):
        raise ValueError('two_wire least squares requires torch or scipy')
    name='scipy-gelsd' if backend=='scipy' else 'torch'
    sol,rank,cond=harmonic_least_squares(A,b,ridge,name,rcond)
    driver='svd' if backend=='torch' and A.is_cuda else 'gelsd'
    device='cpu' if backend=='scipy' else A.device.type
    return sol,f'{backend}_{device}_{driver}',rank,cond


def _tanh_blocks(method,net,pts,harmonic=None):
    d=net.feature_derivatives(pts,2); m=net.m
    if method=="AD-RaNN":
        H=torch.cat((torch.stack((d["v"],torch.zeros_like(d["v"])),2),torch.stack((torch.zeros_like(d["v"]),d["v"]),2)),1)
        div=torch.cat((d["x"],d["y"]),1); curl=torch.cat((-d["y"],d["x"]),1)
    elif method=="ADSP-RaNN":
        H=torch.stack((d["y"],-d["x"]),2)
        # Evaluate the two mixed-derivative paths independently; do not assign
        # the structural zero used by the mathematical identity.
        W,z=net._affine_coordinates(pts); v=torch.tanh(z); d2=-2*v*(1-v*v)
        xy=d2*W[None,:,0]*W[None,:,1]
        yx=d2*W[None,:,1]*W[None,:,0]
        div=yx-xy; curl=-(d["xx"]+d["yy"])
    else:
        H=torch.stack((d["x"],d["y"]),2)
        W,z=net._affine_coordinates(pts); v=torch.tanh(z); d2=-2*v*(1-v*v)
        xy=d2*W[None,:,0]*W[None,:,1]; yx=d2*W[None,:,1]*W[None,:,0]
        div=d["xx"]+d["yy"]; curl=yx-xy
        if harmonic is not None:
            H=torch.cat((H,harmonic.fields(pts)),1); div=torch.cat((div,harmonic.divergence(pts)),1); curl=torch.cat((curl,harmonic.curl(pts)),1)
    return H,div,curl


def _log_blocks(source_model,pts,harmonic=None):
    d=log_derivatives(pts,source_model.sources(),2)
    H=torch.stack((d["x"],d["y"]),2)
    # Use independently assembled mixed/Laplacian paths for diagnostics.
    div=d.get("lap_path_xx",d["xx"])+d.get("lap_path_yy",d["yy"])
    curl=d.get("yx_path",d["yx"])-d.get("xy_path",d["xy"])
    if harmonic is not None:
        H=torch.cat((H,harmonic.fields(pts)),1); div=torch.cat((div,harmonic.divergence(pts)),1); curl=torch.cat((curl,harmonic.curl(pts)),1)
    return H,div,curl


def _exact_blocks(net, pts, geometry):
    """Homogeneous relative-exact fields from perp-grad(Q^2 tanh)."""
    d=net.feature_derivatives(pts,2)
    factors=geometry.level_factors(pts)
    _,grad_q=geometry.envelope_value_gradient(pts)
    q=factors[0]*factors[1]*factors[2]
    x,y=pts[:,0:1],pts[:,1:2]
    grads=(torch.cat((-2*x,-2*y),1),
           torch.cat((2*(x-geometry.hole_centers[0][0]),2*(y-geometry.hole_centers[0][1])),1),
           torch.cat((2*(x-geometry.hole_centers[1][0]),2*(y-geometry.hole_centers[1][1])),1))
    laps=(-4.,4.,4.)
    lap_q=sum(laps[i]*factors[(i+1)%3]*factors[(i+2)%3] for i in range(3))
    lap_q+=2*sum((grads[i]*grads[j]).sum(1,keepdim=True)*factors[3-i-j]
                 for i,j in ((0,1),(0,2),(1,2)))
    env=q.square();env_grad=2*q*grad_q
    env_lap=2*grad_q.square().sum(1,keepdim=True)+2*q*lap_q
    px=env_grad[:,0:1]*d['v']+env*d['x']
    py=env_grad[:,1:2]*d['v']+env*d['y']
    field=torch.stack((py,-px),2)
    lap=env_lap*d['v']+2*(env_grad[:,0:1]*d['x']+env_grad[:,1:2]*d['y'])+env*(d['xx']+d['yy'])
    return field,torch.zeros_like(lap),-lap


def _field_blocks(cfg,pts,net,sources,harmonic,exact_net,geometry):
    base=(_log_blocks(sources,pts) if sources is not None else _tanh_blocks(cfg.method,net,pts))
    if exact_net is None:
        return base if harmonic is None else tuple(torch.cat((a,b),1) for a,b in zip(base,(harmonic.fields(pts),harmonic.divergence(pts),harmonic.curl(pts))))
    exact=_exact_blocks(exact_net,pts,geometry)
    blocks=tuple(torch.cat((a,b),1) for a,b in zip(base,exact))
    if harmonic is not None:
        blocks=tuple(torch.cat((a,b),1) for a,b in zip(blocks,(harmonic.fields(pts),harmonic.divergence(pts),harmonic.curl(pts))))
    return blocks


def _assemble(case,interior,boundary,cfg,net=None,sources=None,harmonic=None,exact_net=None):
    Hs=[]; ds=[]; cs=[]
    for lo in range(0,len(interior),cfg.assembly_chunk):
        x=interior[lo:lo+cfg.assembly_chunk]; H,d,c=_field_blocks(cfg,x,net,sources,harmonic,exact_net,case.geometry)
        ds.append(cfg.w_div*d); cs.append(cfg.w_curl*c)
    H_b=[]
    for lo in range(0,len(boundary.points),cfg.assembly_chunk):
        x=boundary.points[lo:lo+cfg.assembly_chunk]; H=_field_blocks(cfg,x,net,sources,harmonic,exact_net,case.geometry)[0]
        H_b.append(H)
    Hb=torch.cat(H_b); normal=torch.einsum("nkd,nd->nk",Hb,boundary.normals)
    rows=[]; rhs=[]
    if cfg.method in ("AD-RaNN","AD3O-RaNN-tanh"):
        rows.append(torch.cat(ds)); rhs.append(torch.zeros(len(interior),device=interior.device,dtype=interior.dtype))
    if cfg.method in ("AD-RaNN","ADSP-RaNN") or (cfg.method.startswith("AD3O") and cfg.m_exact):
        rows.append(torch.cat(cs)); rhs.append(torch.zeros(len(interior),device=interior.device,dtype=interior.dtype))
    rows.append(cfg.w_normal*normal); rhs.append(cfg.w_normal*case.normal_data(boundary.points,boundary.normals))
    periods=[]
    for cid,target in zip((1,2),case.currents):
        q=boundary.component_ids==cid
        periods.append(torch.sum(torch.einsum("nkd,nd->nk",Hb[q],boundary.tangents_ccw[q])*boundary.weights[q,None],0))
        rhs.append(torch.as_tensor([cfg.w_circulation*target],device=interior.device,dtype=interior.dtype))
    rows.append(cfg.w_circulation*torch.stack(periods)); return torch.cat(rows),torch.cat(rhs)


class WireSolution:
    def __init__(self,case,method,coeff,net=None,sources=None,harmonic=None,exact_net=None): self.case=case; self.method=method; self.coeff=coeff; self.net=net; self.sources=sources; self.harmonic=harmonic; self.exact_net=exact_net
    @property
    def device(self): return self.coeff.device
    @property
    def dtype(self): return self.coeff.dtype
    def _blocks(self,pts): return _field_blocks(self,pts,self.net,self.sources,self.harmonic,self.exact_net,self.case.geometry)
    def H(self,pts): return torch.einsum("nkd,k->nd",self._blocks(pts)[0],self.coeff)
    def divergence(self,pts): return self._blocks(pts)[1]@self.coeff
    def curl(self,pts): return self._blocks(pts)[2]@self.coeff
    def dof(self):
        # The stored vector includes frozen auxiliary coefficients for evaluation.
        return int(self.coeff.numel())


def solve_wire(case,interior,boundary,cfg,harmonic=None,lifting_cloud=None):
    if cfg.method not in METHODS: raise ValueError(f"method must be one of {METHODS}")
    if cfg.method.startswith("AD3O") and harmonic is None: raise ValueError(f"{cfg.method} requires the precomputed harmonic basis")
    synchronize(interior.device); start=time.perf_counter(); net=None; sources=None
    if cfg.method in LOG_METHODS:
        sources=AdaptiveLogSources(cfg.m_lift,case.geometry,seed=cfg.seed,device=interior.device,dtype=interior.dtype)
        p0=torch.as_tensor(cfg.log_initial_r,device=interior.device,dtype=interior.dtype)
        raw=torch.logit(((p0-.9)/.2).clamp(1e-6,1-1e-6)).requires_grad_()
    else:
        net=PDADTanhFeatureNet2D(cfg.m_lift,1,case.geometry,p=(cfg.p0_x,cfg.p0_y),seed=cfg.seed,device=interior.device,dtype=interior.dtype)
        raw=torch.log(torch.as_tensor([cfg.p0_x,cfg.p0_y],device=interior.device,dtype=interior.dtype)).requires_grad_()
    fixed_lift=cfg.method.startswith('AD3O-RaNN')
    exact_net=PDADTanhFeatureNet2D(cfg.m_exact,1,case.geometry,p=(cfg.p0_x,cfg.p0_y),seed=cfg.seed+300003,device=interior.device,dtype=interior.dtype) if cfg.method.startswith('AD3O') and cfg.m_exact else None
    lift_interior,lift_boundary=(interior,boundary) if lifting_cloud is None else lifting_cloud
    def auxiliary_system():
        # Neumann potential solve. Global circulation belongs to the main block.
        block=lambda x: (_log_blocks(sources,x) if sources is not None else _tanh_blocks(cfg.method,net,x))
        H,_,_=block(lift_boundary.points)
        normal=torch.einsum('nkd,nd->nk',H,lift_boundary.normals)
        rows=[cfg.lifting_w_normal*normal]; rhs=[cfg.lifting_w_normal*case.normal_data(lift_boundary.points,lift_boundary.normals)]
        if sources is None:
            rows.insert(0,cfg.lifting_w_div*block(lift_interior)[1])
            rhs.insert(0,torch.zeros(len(lift_interior),device=interior.device,dtype=interior.dtype))
        return torch.cat(rows),torch.cat(rhs)
    def training_system():
        return auxiliary_system() if fixed_lift else _assemble(case,interior,boundary,cfg,net,sources,harmonic,exact_net)
    opt=torch.optim.Adam([raw],lr=cfg.lifting_lr if fixed_lift else cfg.ad_lr); history=[]; best=None
    feature_setup_time=time.perf_counter()-start;assembly_time=ad_solve_time=backward_time=0.
    # State 0 is the untouched initial scale; state k follows k Adam updates.
    for step in range((cfg.lifting_steps if fixed_lift else cfg.ad_steps)+1):
        if sources is not None:
            p=.9+.2*torch.sigmoid(raw); sources.set_p(p); sources.validate()
        else: p=torch.exp(raw); net.set_distribution(p)
        phase=time.perf_counter();A,b=training_system();assembly_time+=time.perf_counter()-phase
        phase=time.perf_counter();coeff,_,_,_=_solve(A.detach(),b.detach(),cfg.lifting_ridge if fixed_lift else cfg.ridge_lambda,cfg.lifting_ad_backend if fixed_lift else cfg.ad_lstsq_backend);ad_solve_time+=time.perf_counter()-phase
        loss=ridge_objective(A@coeff-b,coeff,cfg.lifting_ridge if fixed_lift else cfg.ridge_lambda); row={"step":step,"stage":"lifting" if fixed_lift else "main","objective":float(loss.detach()),"r":p.detach().cpu().tolist()}; history.append(row)
        if cfg.show_iterations:
            print(f"  step={step} objective={row['objective']:.6e} r={row['r']}")
        if best is None or row["objective"]<best[0]: best=(row["objective"],raw.detach().clone(),step)
        if step == (cfg.lifting_steps if fixed_lift else cfg.ad_steps): break
        phase=time.perf_counter();opt.zero_grad(); loss.backward(); opt.step();backward_time+=time.perf_counter()-phase
    with torch.no_grad():
        raw.copy_(best[1])
        if sources is not None: p=.9+.2*torch.sigmoid(raw); sources.set_p(p.detach()); sources.validate()
        else: p=torch.exp(raw); net.freeze_distribution(p)
        phase=time.perf_counter();A,b=training_system();final_assembly_time=time.perf_counter()-phase
        phase=time.perf_counter();coeff,solver,rank,cond=_solve(A,b,0.,cfg.lifting_final_backend if fixed_lift else cfg.final_lstsq_backend);final_solve_time=time.perf_counter()-phase
        auxiliary_info={};lift_time=0.
        if fixed_lift:
            lift_coeff=coeff.detach().clone()
            auxiliary_info={'matrix_shape':list(A.shape),'rank':rank,'condition_estimate':cond,
                            'train_rms':float(torch.mean((A@lift_coeff-b)**2).sqrt()),'normal_weight':cfg.lifting_w_normal}
            synchronize(interior.device);lift_time=time.perf_counter()-start
            phase=time.perf_counter();full_A,b=_assemble(case,interior,boundary,cfg,net,sources,harmonic,exact_net)
            A=full_A[:,cfg.m_lift:]; b=b-full_A[:,:cfg.m_lift]@lift_coeff
            final_assembly_time+=time.perf_counter()-phase
            phase=time.perf_counter();main_coeff,solver,rank,cond=_solve(A,b,0.,cfg.final_lstsq_backend)
            final_solve_time+=time.perf_counter()-phase
            coeff=torch.cat((lift_coeff,main_coeff))
            history.append({'stage':'main','step':0,'objective':float((A@main_coeff-b).square().sum()),
                            'r':p.detach().cpu().tolist()})
    synchronize(interior.device); elapsed=time.perf_counter()-start; solution=WireSolution(case,cfg.method,coeff,net,sources,harmonic,exact_net)
    info={"matrix":f"{A.shape[0]}x{A.shape[1]}","matrix_shape":list(A.shape),"solver":solver,"rank":rank,"condition_estimate":cond,
          "m_lift":cfg.m_lift,"Reported count":solution.dof(),"best_ad_iteration":best[2],"train_or_solve_time":elapsed,
          "feature_setup_time":feature_setup_time,"assembly_time":assembly_time,"ad_solve_time":ad_solve_time,"ad_backward_time":backward_time,"final_assembly_time":final_assembly_time,"final_solve_time":final_solve_time,
          "initial_r":history[0]["r"],"final_r":p.detach().cpu().tolist(),"source_parameters":p.detach().cpu().tolist()}
    info.update(primary_feature_count=cfg.m_lift, swapped_feature_count=0,
                swapped_half_distribution=False)
    info.update(lifting_mode='fixed_auxiliary' if fixed_lift else ('joint' if cfg.method=='AD3O-combine' else 'none'),
                MainDOF=int(A.shape[1]),LiftingDOF=lift_coeff.numel() if fixed_lift else 0,
                LiftTime=lift_time,MainTime=elapsed-lift_time,lifting=auxiliary_info)
    info.update(HarmonicDimension=2 if cfg.method.startswith('AD3O') else 0,
                TotalCoefficientCount=solution.dof())
    if cfg.method.startswith('AD3O'):
        assert info['Reported count']==cfg.m_lift+cfg.m_exact+info['HarmonicDimension']
    if fixed_lift:
        _report_auxiliary('lifting',f"{cfg.method}:{cfg.m_lift}:{cfg.seed}:{cfg.lifting_w_normal}",'computed',{'train_rms':auxiliary_info.get('train_rms',float('nan')),'div_error':0.,'curl_error':0.})
    if fixed_lift:
        solution.lift_coeff=lift_coeff
        solution.main_coeff=main_coeff
    info['assembled_equations']=(["div"] if cfg.method in ("AD-RaNN","AD3O-RaNN-tanh") else [])+(["curl"] if cfg.method in ("AD-RaNN","ADSP-RaNN") or (cfg.method.startswith('AD3O') and cfg.m_exact) else [])+["normal","circulation"]
    if cfg.method.startswith("AD3O"): info.update(gamma1=float(coeff[-2]),gamma2=float(coeff[-1]))
    if cfg.method in LOG_METHODS: info.update(sources_outside=True)
    return solution,history,info

# Case execution workflow used by run.py and parameter sweeps.
import gc,time
from pathlib import Path
from types import SimpleNamespace
import torch
from model_io import harmonic_cache_matches


def _harmonic(args, case, cloud):
    root=Path(args.results_dir)
    from methods.ad3o.harmonic.harmonic_log import ALGORITHM_VERSION
    signature_data={'geometry':{'outer_radius':case.geometry.outer_radius,'hole_radius':case.geometry.hole_radii[0],'hole_centers':case.geometry.hole_centers},
      'm':args.h_m,'seed':args.h_seed,'steps':args.h_steps,'lr':args.h_lr,'ridge':args.h_ridge,
      'harmonic_fit':'boundary_only_v1','diagnostic_interior':args.h_n_interior,'boundary_outer':args.h_n_boundary_outer,'boundary_hole':args.h_n_boundary_hole,
      'verify_mc':args.h_verify_mc,'assembly_chunk':args.assembly_chunk,'eval_chunk':args.eval_chunk}
    signature_data['algorithm_version']=ALGORITHM_VERSION
    signature=hashlib.sha256(json.dumps(signature_data,sort_keys=True).encode()).hexdigest()[:16]
    ck=root/'harmonic'/'harmonic.pt'
    if harmonic_cache_matches(ck, signature, VERSION):
        cached=HarmonicFieldModel.load(ck,device=args.device)
        metrics=cached.metadata.get('harmonic_metrics',cached.metadata)
        if 'harmonic_time' in metrics and metrics.get('TimingScopeVersion') == VERSION and metrics.get('cache_signature') == signature:
            _report_auxiliary('harmonic',signature,'loaded',{'h_div':max(metrics.get('h_div',[0.])), 'h_curl':max(metrics.get('h_curl',[0.])), 'h_normal':max(metrics.get('h_normal',[0.]))})
            # Report the full construction cost for each case, even when its
            # harmonic basis is reused rather than rebuilt in this invocation.
            return cached,float(metrics['harmonic_time'])
    ck.parent.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.synchronize(device)
    synchronize(device); started=time.perf_counter()
    hcloud=make_shared_point_cloud(args.h_n_interior,args.h_n_boundary_outer,args.h_n_boundary_hole,
        case.geometry,interior_seed=args.h_seed+11,boundary_seed=args.h_seed+17,device=args.device,dtype=torch.float64)
    cfg=HarmonicADRANNConfig(m=args.h_m,seed=args.h_seed,ad_steps=args.h_steps,ad_lr=args.h_lr,
        ridge_lambda=args.h_ridge,verify_mc=args.h_verify_mc,assembly_chunk=args.assembly_chunk,eval_chunk=args.eval_chunk,show_iterations=False)
    model,history,metrics=build_and_solve_harmonic_model(case.geometry,hcloud.interior,hcloud.boundary,cfg,device=args.device)
    if device.type=='cuda':torch.cuda.synchronize(device)
    synchronize(device); harmonic_time=time.perf_counter()-started-metrics['harmonic_verification_time'];metrics['harmonic_time']=harmonic_time;metrics['cache_signature']=signature
    _report_auxiliary('harmonic',signature,'computed',{'h_div':max(metrics.get('h_div',[0.])), 'h_curl':max(metrics.get('h_curl',[0.])), 'h_normal':max(metrics.get('h_normal',[0.]))})
    metrics.update(adapt_history=history, construction_settings=signature_data)
    model.save(ck,{'harmonic_metrics':metrics})
    return model,harmonic_time


def run(args):
    case=load_case(); root=Path(args.results_dir)
    harmonic,harmonic_time=(_harmonic(args,case,None) if any(x.startswith('AD3O') for x in args.methods) else (None,0.))
    rows=[]
    for method in args.methods:
        n_interior=args.n_interior;n_outer=args.n_boundary_outer;n_hole=args.n_boundary_hole
        cloud=make_shared_point_cloud(n_interior,n_outer,n_hole,case.geometry,
            interior_seed=args.seed+101,boundary_seed=args.seed+103,device=args.device,dtype=torch.float64)
        if args.show_iterations: print(f'\n{method}:')
        selected=args.lifting_r_init if method.startswith("AD3O") else args.r_init;log_selected=tuple(map(tuple,args.lifting_log_r_init));init_time=0.
        if args.show_iterations:print(f'  initial r={log_selected if method in LOG_METHODS else selected}')
        cfg=WireConfig(method=method,m_lift=args.m_lift,m_exact=args.m_exact if method.startswith("AD3O") else 0,seed=args.seed,p0_x=args.r_init[0],p0_y=args.r_init[1],
            ad_steps=args.steps,ad_lr=args.lr,ridge_lambda=args.ridge,w_div=args.w_div,w_curl=args.w_curl,
            w_normal=args.w_normal,w_circulation=args.w_circulation,assembly_chunk=args.assembly_chunk,
            ad_lstsq_backend=args.ad_lstsq_backend,final_lstsq_backend=args.final_lstsq_backend,show_iterations=False,
            log_initial_r=log_selected,lifting_steps=args.lifting_steps,lifting_lr=args.lifting_lr,
            lifting_ridge=args.lifting_ridge,lifting_w_div=args.lifting_w_div,
            lifting_w_normal=args.lifting_w_normal,lifting_ad_backend=args.lifting_ad_backend,
            lifting_final_backend=args.lifting_final_backend)
        if method not in LOG_METHODS:cfg.p0_x,cfg.p0_y=selected
        lifting_cloud=None
        if method.startswith('AD3O-RaNN'):
            lift_cloud=make_shared_point_cloud(args.lifting_n_interior,args.lifting_n_boundary_outer,args.lifting_n_boundary_hole,case.geometry,
                interior_seed=args.seed+101,boundary_seed=args.seed+103,device=args.device,dtype=torch.float64)
            lifting_cloud=(lift_cloud.interior,lift_cloud.boundary)
        sol,hist,info=solve_wire(case,cloud.interior,cloud.boundary,cfg,harmonic if method.startswith('AD3O') else None,lifting_cloud)
        synchronize(sol.device); error_started=time.perf_counter();met=compute_errors(sol,cloud.boundary,n_mc=args.n_mc,seed=args.seed+9001,chunk=args.eval_chunk);synchronize(sol.device); error_time=time.perf_counter()-error_started
        fig=None if not args.plot else plot_solution(sol,method,args.figures_dir,m_lift=args.m_lift,m_exact=args.m_exact,seed=args.seed,n_grid=args.grid_size)
        row={'Method':method,'m_u':list(args.m_u),'m_lift':args.m_lift if method.startswith('AD3O') else 0,'m_exact':args.m_exact if method.startswith('AD3O') else args.m_lift,'seed':args.seed,'Reported count':info['Reported count'],
             'HRelL2':met['Relative L2 Error'],'DivL2':met['L2(div H)'],'CurlL2':met['L2(curl H)'],
             'BoundaryL2':met['Boundary Error'],'CirculationError':max(abs(x) for x in met['circulation_error']),
             'r_init':info['initial_r'],'r_final':info['final_r'],'BestStep':info['best_ad_iteration'],
             'HarmonicTime':harmonic_time if method.startswith('AD3O') else 0.,
             'FeatureSetupTime':info['feature_setup_time'],'AssemblyTime':info['assembly_time'],'ADSolveTime':info['ad_solve_time'],'ADBackwardTime':info['ad_backward_time'],'FinalAssemblyTime':info['final_assembly_time'],'FinalSolveTime':info['final_solve_time'],'TrainSolveTime':info['train_or_solve_time'],'ErrorEvalTime':error_time,
             'n_interior':n_interior,'n_boundary':len(cloud.boundary.points),'Figure':fig}
        row.update({k:info[k] for k in ('MainDOF','LiftingDOF','LiftTime','MainTime','lifting_mode','HarmonicDimension','TotalCoefficientCount')})
        row['LiftingParameters']={'steps':args.lifting_steps,'lr':args.lifting_lr,'ridge':args.lifting_ridge,'divergence_weight':args.lifting_w_div,'normal_weight':args.lifting_w_normal,'tanh_r_init':args.lifting_r_init,'log_r_init':args.lifting_log_r_init,'interior':args.lifting_n_interior,'boundary_outer':args.lifting_n_boundary_outer,'boundary_hole':args.lifting_n_boundary_hole,'adapt_backend':args.lifting_ad_backend,'final_backend':args.lifting_final_backend} if method.startswith('AD3O-RaNN') else None
        row['LiftTrainRMS']=info['lifting'].get('train_rms') if info['LiftingDOF'] else None
        row['HarmonicDOF']=coefficient_count(harmonic.coefficients) if method.startswith('AD3O') else 0
        row['m_harm']=args.h_m if method.startswith('AD3O') else 0
        row['AuxiliaryDOF']=row['LiftingDOF']+row['HarmonicDOF']
        row['AuxiliaryTime']=row['HarmonicTime']+row['LiftTime']
        row['LiftingSolveTime']=row['LiftTime'];row['HarmonicSolveTime']=row['HarmonicTime'];row['MainSolveTime']=row['MainTime']
        row['TotalSolveTime']=row['HarmonicTime']+row['TrainSolveTime']
        record(row, main=row['MainDOF'], lift=row['LiftingDOF'], harmonic=row['HarmonicDOF'],
               tl=row['LiftTime'], th=row['HarmonicTime'], ts=row['MainTime'])
        row['TotalSolveTime']=row['TSum']
        rows.append(row)
        del sol; gc.collect()
    return rows
from types import SimpleNamespace
from collocation import resolve_device
_CASE_ROOT = Path(__file__).resolve().parents[2]

def validate_m_u(value):
    if (not isinstance(value,(list,tuple)) or len(value)!=2 or
        any(isinstance(v,bool) or not isinstance(v,int) for v in value) or
        value[0] <= 0 or value[1] < 0):
        raise ValueError('m_u must be [positive lifting width, nonnegative exact width]')
    return list(value)


def build_args(cfg,method=None,m_u=None,seed=None,device=None,show_iterations=True,plot=None):
    s=cfg['example']; p=cfg['performance']; h=cfg['harmonic']; w=cfg['weights']; sm=cfg['sampling']; linear=cfg['linear']; lift=cfg['lifting']; widths=validate_m_u(s['m_u'] if m_u is None else m_u)
    if linear['adapt_backend'] not in ('scipy','torch') or linear['final_backend'] not in ('scipy','torch'):
      raise ValueError('two_wire linear backends must be scipy or torch')
    return SimpleNamespace(methods=([method] if method is not None else list(s.get('methods',cfg['methods'])) if show_iterations else list(cfg['methods'])),m_u=widths,m_lift=widths[0],m_exact=widths[1],
      seed=int(s['seed'] if seed is None else seed),device=str(resolve_device(device or p['device'])),
      config=cfg,r_init=tuple(cfg['features']['r_init']),lifting_r_init=tuple(lift['tanh_r_init']),lifting_log_r_init=lift['log_r_init'],lifting_steps=int(lift['steps']),lifting_lr=float(lift['lr']),lifting_ridge=float(lift['ridge']),lifting_w_div=float(w['lifting_divergence']),lifting_w_normal=float(w['lifting_normal']),lifting_n_interior=int(sm['lifting_interior']),lifting_n_boundary_outer=int(sm['lifting_boundary_outer']),lifting_n_boundary_hole=int(sm['lifting_boundary_hole']),lifting_ad_backend=linear['lifting_adapt_backend'],lifting_final_backend=linear['lifting_final_backend'],steps=int(cfg['adapt']['steps']),lr=float(cfg['adapt']['lr']),ridge=float(cfg['adapt']['ridge']),
      w_div=float(w['divergence']),w_curl=float(w['curl']),w_normal=float(w['normal']),w_circulation=float(w['circulation']),
      n_interior=int(sm['interior']),n_boundary_outer=int(sm['boundary_outer']),n_boundary_hole=int(sm['boundary_hole']),n_mc=int(sm['error_mc']),
      h_ridge=float(h['ridge']),h_m=int(h['m']),h_seed=int(h['seed']),h_steps=int(h['steps']),h_lr=float(h['lr']),h_n_interior=int(sm['harmonic_interior']),
      h_n_boundary_outer=int(sm['harmonic_boundary_outer']),h_n_boundary_hole=int(sm['harmonic_boundary_hole']),h_verify_mc=int(sm['harmonic_verify_mc']),
      assembly_chunk=int(cfg['chunking']['assembly_chunk_size']),eval_chunk=int(cfg['chunking']['eval_chunk_size']),ad_lstsq_backend=linear['adapt_backend'],final_lstsq_backend=linear['final_backend'],show_iterations=show_iterations,
      plot=cfg['visualization']['enabled'] if plot is None else plot,grid_size=int(cfg['visualization']['grid_size']),
      results_dir=str(_CASE_ROOT/'results'/'two_wire'),figures_dir=str(_CASE_ROOT/'figures'/'two_wire'))
















