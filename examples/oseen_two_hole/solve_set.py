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

_REPORTED_AUXILIARY=set()
_LIFTING_CACHE={}
def _report_auxiliary(kind, signature, source, metrics):
    key=(kind,signature)
    if key in _REPORTED_AUXILIARY:return
    _REPORTED_AUXILIARY.add(key)
    if kind=='lifting':
        print(f"[auxiliary] lifting ({source}) normal={metrics.get('train_rms',float('nan')):.3e} div={metrics.get('div_error',0.):.3e} curl={metrics.get('curl_error',0.):.3e}",flush=True)
    else:
        print(f"[auxiliary] harmonic ({source}) div={metrics.get('h_div',0.):.3e} curl={metrics.get('h_curl',0.):.3e} trace={metrics.get('h_normal',0.):.3e}",flush=True)


# --- visualize.py ---
from pathlib import Path
import numpy as np,torch
import matplotlib.pyplot as plt
@torch.no_grad()
def compute_errors(sol,boundary,n_mc=20000,seed=9001,chunk=512):
    x,w=sample_mc(n_mc,sol.case.geometry,seed,sol.device,sol.dtype);vals={k:torch.zeros((),device=sol.device,dtype=sol.dtype) for k in ('eu','du','ep','dp','div','mom','pm')}
    for lo in range(0,n_mc,chunk):
        z=x[lo:lo+chunk];ww=w[lo:lo+chunk];u=sol.u(z);ue=sol.case.exact_u(z);vals['eu']+=torch.sum(ww*torch.sum((u-ue)**2,1));vals['du']+=torch.sum(ww*torch.sum(ue**2,1));vals['div']+=torch.sum(ww*sol.divergence(z)**2)
        U,Ux,Uy,Lap,_,_=sol.blocks(z);c=sol.c[:sol.nv];beta=torch.stack((1+z[:,1],-z[:,0]),1);mom=sol.case.alpha*torch.einsum('nkd,k->nd',U,c)-sol.case.nu*torch.einsum('nkd,k->nd',Lap,c)+beta[:,0,None]*torch.einsum('nkd,k->nd',Ux,c)+beta[:,1,None]*torch.einsum('nkd,k->nd',Uy,c);pd=sol.ptanh.jet(z,1);mom+=torch.stack((pd['x']@sol.c[sol.nv:],pd['y']@sol.c[sol.nv:]),1)-sol.case.forcing(z);vals['mom']+=torch.sum(ww*torch.sum(mom*mom,1))
    # Pressure is globally smooth, so ellipse subtraction is safe here even
    # though the velocity's logarithmic sources lie inside the excluded holes.
    px,pw=volume_gauss(sol.case.geometry,32,128,device=sol.device,dtype=sol.dtype)
    for lo in range(0,len(px),chunk):
        z=px[lo:lo+chunk];ww=pw[lo:lo+chunk];p=sol.p(z);pe=sol.case.p(z)
        vals['ep']+=torch.sum(ww*(p-pe)**2)
        vals['dp']+=torch.sum(ww*pe**2)
        vals['pm']+=torch.sum(ww*p)
    ub=sol.u(boundary.points);bn=torch.sum((ub-sol.case.exact_u(boundary.points))*boundary.normals,1);bc=sol.curl(boundary.points)-sol.case.exact_curl(boundary.points);pm=abs(float(vals['pm']/sol.case.geometry.area))
    return {'Relative L2 Error u':float(torch.sqrt(vals['eu']/vals['du'])),'Relative L2 Error p':float(torch.sqrt(vals['ep']/vals['dp'])),'L2(div u)':float(div_error(torch.tensor([float(vals['div'].sqrt())],device=sol.device),torch.zeros(1,device=sol.device),torch.ones(1))),'Momentum Residual':float(torch.sqrt(vals['mom'])),'Boundary Normal Error':float(boundary_error(bn,torch.zeros_like(bn),boundary.weights)),'Boundary Curl Error':float(curl_error(bc,torch.zeros_like(bc),boundary.weights)),'|mean(p)|':pm}
def _outline(ax,g):
    for c,ab in [((0,0),g.outer_axes),*zip(g.hole_centers,g.hole_axes)]:
        from matplotlib.patches import Ellipse
        ax.add_patch(Ellipse(c,2*ab[0],2*ab[1],fill=False,color='k',lw=.6))
def plot_solution(sol,name,out,m_exact,seed,n=181):
    from plot import save_component_triptych
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    g=sol.case.geometry
    xs,ys,points,mask=plot_grid(n,g,sol.device,sol.dtype)
    mk=mask.cpu().numpy()
    with torch.no_grad():
        ue=sol.case.exact_u(points[mask]).cpu().numpy()
        un=sol.u(points[mask]).cpu().numpy()
        pe=sol.case.p(points[mask]).cpu().numpy()
        pn=sol.p(points[mask]).cpu().numpy()
    truth={}; numerical={}
    for key,ex,num in (('u1',ue[:,0],un[:,0]),('u2',ue[:,1],un[:,1]),('p',pe,pn)):
        a=np.full(n*n,np.nan); b=np.full(n*n,np.nan)
        a[mk]=ex; b[mk]=num
        truth[key]=a.reshape(n,n); numerical[key]=b.reshape(n,n)
    paths=[]
    for variable,components in (('u',['u1','u2']),('p',['p'])):
        paths += save_component_triptych(truth,numerical,components,
                    xs.cpu().numpy(),ys.cpu().numpy(),mk.reshape(n,n),
                    out/f'{variable}_{name}_render.png',outline=lambda ax:_outline(ax,g))
    return paths

def plot_harmonic(model,g,out,m,seed,n=181):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);_,_,p,mask=plot_grid(n,g,model.device,model.dtype);mk=mask.cpu().numpy();om=model.jet(p[mask])['v'].detach().cpu().numpy();h=model.fields(p[mask]).detach().cpu().numpy();paths=[]
    for j in range(2):
        fig,ax=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
        for k,v in enumerate((om[:,j],h[:,j,0],h[:,j,1])):
            z=np.full(n*n,np.nan);z[mk]=v;im=ax[k].imshow(z.reshape(n,n),origin='lower',extent=(-1.2,1.2,-.9,.9),cmap='coolwarm');_outline(ax[k],g);ax[k].set_aspect('equal');None;fig.colorbar(im,ax=ax[k])
        path=out/f'harmonic_h{j+1}_m{m}_seed{seed}.png';fig.savefig(path,dpi=220);plt.close(fig);paths.append(str(path.resolve()))
    return paths





# --- solver.py ---
"""Least-squares AD-RaNN, ADSP-RaNN and three-orthogonal AD3O-RaNN."""
from dataclasses import dataclass
import time,torch,numpy as np
from scipy.linalg import lstsq
from qjet import product_jet, coordinate_jet, constant_jet, add_jet, scale_jet, power_jet
METHODS=('AD-RaNN','ADSP-RaNN','AD3O-RaNN','AD3O-combine')
AD3O_METHODS=('AD3O-RaNN','AD3O-combine')
@dataclass
class Config:
    method:str='AD-RaNN';m_exact:int=100;m_p:int=100;seed:int=1;p0_x:float=1.;p0_y:float=1.;p_r0_x:float=1.;p_r0_y:float=1.;ad_steps:int=10;ad_lr:float=.03;ridge_lambda:float=1e-12;w_pde:float=1.;w_div:float=1.;w_normal:float=10.;w_curl_boundary:float=10.;chunk:int=512;ad_lstsq_solver:str='scipy-gelsd';final_lstsq_solver:str='scipy-gelsd';ad_optimizer:str='adam';log_initial_r:tuple=((.7,.7),(.7,.7),(1.3,1.3));show_iterations:bool=True
    lifting_m:int=500
    lifting_w_normal:float=1.
    lifting_ad_solver:str="scipy-gelsd"
    lifting_final_solver:str="scipy-gelsd"
    lifting_steps:int|None=None
    lifting_lr:float|None=None
    lifting_ridge:float|None=None

def _qjet(g,x,m):
    X=coordinate_jet(x,0); Y=coordinate_jet(x,1); ox,oy=g.outer_axes
    q0=add_jet(constant_jet(1.,X['v']),scale_jet(power_jet(X,2),-1/ox**2),scale_jet(power_jet(Y,2),-1/oy**2))
    q1=add_jet(power_jet(add_jet(X,constant_jet(.5,X['v'])),2),scale_jet(power_jet(add_jet(Y,constant_jet(-.2,X['v'])),2),4),constant_jet(-.04,X['v']))
    q2=add_jet(scale_jet(power_jet(add_jet(X,constant_jet(-.4,X['v'])),2),4),power_jet(add_jet(Y,constant_jet(.2,X['v'])),2),constant_jet(-.04,X['v']))
    q=product_jet(product_jet(q0,q1),q2)
    return {k:q[k][:,None].expand(-1,m) for k in q}
def _vel(method,x,tanh,logs,harm,g):
    if method=='AD-RaNN':
        d=tanh.jet(x,2); z=torch.zeros_like(d['v']);U=torch.cat((torch.stack((d['v'],z),2),torch.stack((z,d['v']),2)),1);Ux=torch.cat((torch.stack((d['x'],z),2),torch.stack((z,d['x']),2)),1);Uy=torch.cat((torch.stack((d['y'],z),2),torch.stack((z,d['y']),2)),1);Lap=torch.cat((torch.stack((d['xx']+d['yy'],z),2),torch.stack((z,d['xx']+d['yy']),2)),1);div=torch.cat((d['x'],d['y']),1);curl=torch.cat((-d['y'],d['x']),1)
    elif method=='ADSP-RaNN':
        d=tanh.jet(x,3);U=torch.stack((d['y'],-d['x']),2);Ux=torch.stack((d['yx'],-d['xx']),2);Uy=torch.stack((d['yy'],-d['xy']),2);Lap=torch.stack((d['xxy']+d['yyy'],-d['xxx']-d['xyy']),2);div=d['yx']-d['xy'];curl=-(d['xx']+d['yy'])
    else:
        dl=logs.jet(x,3);dt=product_jet(_qjet(g,x,tanh.m),tanh.jet(x,3));
        U1=torch.stack((dl['x'],dl['y']),2);Ux1=torch.stack((dl['xx'],dl['yx']),2);Uy1=torch.stack((dl['xy'],dl['yy']),2);Lap1=torch.stack((dl['xxx']+dl['xyy'],dl['xxy']+dl['yyy']),2);div1=dl['xx']+dl['yy'];curl1=dl['yx']-dl['xy']
        U2=torch.stack((dt['y'],-dt['x']),2);Ux2=torch.stack((dt['yx'],-dt['xx']),2);Uy2=torch.stack((dt['yy'],-dt['xy']),2);Lap2=torch.stack((dt['xxy']+dt['yyy'],-dt['xxx']-dt['xyy']),2);div2=dt['yx']-dt['xy'];curl2=-(dt['xx']+dt['yy'])
        h=harm.jet(x);Uh=torch.stack((h['y'],-h['x']),2);Uxh=torch.stack((h['yx'],-h['xx']),2);Uyh=torch.stack((h['yy'],-h['xy']),2);Lh=torch.stack((h['xxy']+h['yyy'],-h['xxx']-h['xyy']),2);dh=h['yx']-h['xy'];ch=-(h['xx']+h['yy'])
        U=torch.cat((U1,U2,Uh),1);Ux=torch.cat((Ux1,Ux2,Uxh),1);Uy=torch.cat((Uy1,Uy2,Uyh),1);Lap=torch.cat((Lap1,Lap2,Lh),1);div=torch.cat((div1,div2,dh),1);curl=torch.cat((curl1,curl2,ch),1)
    return U,Ux,Uy,Lap,div,curl

def _solve(A,b,ridge,solver):
    from methods.ad3o.harmonic.harmonic_log import harmonic_least_squares
    return harmonic_least_squares(A,b,ridge,solver)

class Solution:
    def __init__(self,case,cfg,c,tanh,ptanh,logs,harm,pressure_basis_mean):self.case=case;self.cfg=cfg;self.c=c;self.tanh=tanh;self.ptanh=ptanh;self.logs=logs;self.harm=harm;self.pressure_basis_mean=pressure_basis_mean
    @property
    def device(self):return self.c.device
    @property
    def dtype(self):return self.c.dtype
    @property
    def nv(self):return len(self.c)-self.cfg.m_p
    def blocks(self,x):return _vel(self.cfg.method,x,self.tanh,self.logs,self.harm,self.case.geometry)
    def u(self,x):return torch.einsum('nkd,k->nd',self.blocks(x)[0],self.c[:self.nv])
    def p_raw(self,x):return self.ptanh.jet(x,0)['v']@self.c[self.nv:]
    def p(self,x):return (self.ptanh.jet(x,0)['v']-self.pressure_basis_mean[None])@self.c[self.nv:]
    def divergence(self,x):return self.blocks(x)[4]@self.c[:self.nv]
    def curl(self,x):return self.blocks(x)[5]@self.c[:self.nv]

def prepare_lifting(case,boundary,logs,cfg):
    """Solve the harmonic Neumann lift using only prescribed normal data."""
    from model_io import cache_signature
    from methods.ad3o.harmonic.harmonic_log import ALGORITHM_VERSION
    signature=cache_signature({
        'algorithm_version':ALGORITHM_VERSION,'geometry':vars(case.geometry),
        'width':sum(logs.counts),'seed':cfg.seed,'normal_weight':cfg.lifting_w_normal,
        'steps':cfg.ad_steps if cfg.lifting_steps is None else cfg.lifting_steps,
        'lr':cfg.ad_lr if cfg.lifting_lr is None else cfg.lifting_lr,
        'ridge':cfg.ridge_lambda if cfg.lifting_ridge is None else cfg.lifting_ridge,
        'adapt_solver':cfg.lifting_ad_solver,'final_solver':cfg.lifting_final_solver,
        'device':str(boundary.points.device),'dtype':str(boundary.points.dtype),
    },boundary.points,boundary.normals,
      case.normal_data(boundary.points,boundary.normals),logs.theta,logs.groups,logs.p)
    cached=_LIFTING_CACHE.get(signature)
    if cached is not None:
        logs.set_p(cached['parameters'])
        # Reused lifts retain their original construction cost for each case.
        info=dict(cached['info']);info['cache_hit']=True
        _report_auxiliary('lifting',signature,'loaded',info)
        return cached['coeff'].to(boundary.points).clone(),info
    synchronize(boundary.points.device);started=time.perf_counter()
    raw=LogSources.raw_from_parameters(logs.p).detach().clone().requires_grad_(True)
    steps=cfg.ad_steps if cfg.lifting_steps is None else cfg.lifting_steps
    lr=cfg.ad_lr if cfg.lifting_lr is None else cfg.lifting_lr
    ridge=cfg.ridge_lambda if cfg.lifting_ridge is None else cfg.lifting_ridge
    opt=torch.optim.Adam([raw],lr=lr);history=[];best=None
    def system():
        if bool(torch.any(case.geometry.contains(logs.sources().detach(),False))):
            raise RuntimeError('lifting logarithmic sources entered the physical domain')
        d=logs.jet(boundary.points,1)
        A=d['x']*boundary.normals[:,0,None]+d['y']*boundary.normals[:,1,None]
        return cfg.lifting_w_normal*A,cfg.lifting_w_normal*case.normal_data(boundary.points,boundary.normals)
    for step in range(steps+1):
        logs.set_p(LogSources.parameters_from_raw(raw));A,b=system()
        c,_,_=_solve(A.detach(),b.detach(),ridge,cfg.lifting_ad_solver)
        loss=ridge_objective(A@c-b,c,ridge)
        row={'stage':'lifting','step':step,'objective':float(loss.detach()),'log_r':logs.p.detach().cpu().tolist()}
        history.append(row)
        if cfg.show_iterations:print(f"  lifting step={step} objective={row['objective']:.6e}")
        if best is None or row['objective']<best[0]:best=(row['objective'],raw.detach().clone(),step)
        if step==steps:break
        opt.zero_grad();loss.backward();opt.step()
    logs.set_p(LogSources.parameters_from_raw(best[1]).detach())
    with torch.no_grad():
        A,b=system();c,rank,cond=_solve(A,b,0.,cfg.lifting_final_solver)
    synchronize(boundary.points.device)
    info={'matrix_shape':list(A.shape),'rank':rank,'condition':cond,
        'train_rms':float(torch.mean(((A@c-b)/cfg.lifting_w_normal)**2).sqrt()),'normal_weight':cfg.lifting_w_normal,'best_ad_iteration':best[2],
        'history':history,'time':time.perf_counter()-started,'div_error':0.0,'curl_error':0.0}
    info['cache_hit']=False
    _LIFTING_CACHE[signature]={'coeff':c.detach().clone(),'parameters':logs.p.detach().clone(),'info':dict(info)}
    _report_auxiliary('lifting',signature,'computed',info)
    return c.detach(),info


def solve(case,interior,boundary,cfg,harm=None,pressure_mean_points=None,lifting_boundary=None):
    if cfg.method not in METHODS:raise ValueError(f'method must be one of {METHODS}')
    if pressure_mean_points is None:raise ValueError('pressure_mean_points must be constructed independently from the PDE/div interior points')
    synchronize(interior.device);t0=time.perf_counter();tanh=TanhFeatures(cfg.m_exact,case.geometry,cfg.seed,(cfg.p0_x,cfg.p0_y),interior.device,interior.dtype);pt=TanhFeatures(cfg.m_p,case.geometry,cfg.seed+100003,(cfg.p_r0_x,cfg.p_r0_y),interior.device,interior.dtype);logs=LogSources(cfg.lifting_m,case.geometry,cfg.seed+200003,p=cfg.log_initial_r,device=interior.device,dtype=interior.dtype) if cfg.method in AD3O_METHODS else None
    p0=torch.tensor([cfg.p0_x,cfg.p0_y],device=interior.device,dtype=interior.dtype);pp0=torch.tensor([cfg.p_r0_x,cfg.p_r0_y],device=interior.device,dtype=interior.dtype)
    params=torch.log(torch.expm1(p0)).detach().requires_grad_(True);pressure_params=torch.log(torch.expm1(pp0)).detach().requires_grad_(True)
    if logs is not None and harm is None:raise ValueError('AD3O-RaNN requires a precomputed harmonic basis')
    lift_elapsed=0.
    if cfg.method=='AD3O-RaNN':
        synchronize(interior.device);lift_started=time.perf_counter()
        lift_coeff,lift_info=prepare_lifting(case,boundary if lifting_boundary is None else lifting_boundary,logs,cfg)
        synchronize(interior.device);lift_elapsed=time.perf_counter()-lift_started
    else:
        lift_coeff,lift_info=None,{'time':0.,'history':[]}
    n_lift=0 if lift_coeff is None else len(lift_coeff)
    log_params=LogSources.raw_from_parameters(logs.p).detach().clone().requires_grad_(True) if cfg.method=='AD3O-combine' else None
    if cfg.ad_optimizer!='adam':raise ValueError('currently supported AD optimizer: adam')
    opt=torch.optim.Adam([params,pressure_params]+([log_params] if log_params is not None else []),lr=cfg.ad_lr);hist=[];best=None
    feature_setup_time=time.perf_counter()-t0-lift_elapsed;assembly_time=ad_solve_time=backward_time=0.
    if logs is not None and bool(torch.any(case.geometry.contains(logs.sources().detach(),False))):raise RuntimeError('AD3O logarithmic sources must remain outside the physical domain')
    def assemble():
        U,Ux,Uy,Lap,div,_=_vel(cfg.method,interior,tanh,logs,harm,case.geometry);beta=torch.stack((1+interior[:,1],-interior[:,0]),1);Mom=case.alpha*U-case.nu*Lap+beta[:,0,None,None]*Ux+beta[:,1,None,None]*Uy;pd=pt.jet(interior,1);P=torch.stack((pd['x'],pd['y']),2);nv=U.shape[1];Z=torch.zeros(len(interior),cfg.m_p,device=interior.device,dtype=interior.dtype)
        momentum_matrix=torch.cat((Mom,P),1).permute(0,2,1).reshape(-1,nv+cfg.m_p)
        rows=[cfg.w_pde*momentum_matrix];rhs=[cfg.w_pde*case.forcing(interior).reshape(-1)]
        if cfg.method=='AD-RaNN':rows.append(cfg.w_div*torch.cat((div,Z),1));rhs.append(torch.zeros(len(interior),device=interior.device,dtype=interior.dtype))
        Ub=_vel(cfg.method,boundary.points,tanh,logs,harm,case.geometry);normal=torch.einsum('nkd,nd->nk',Ub[0],boundary.normals);Zb=torch.zeros(len(boundary.points),cfg.m_p,device=interior.device,dtype=interior.dtype);rows.append(cfg.w_normal*torch.cat((normal,Zb),1));rhs.append(cfg.w_normal*case.normal_data(boundary.points,boundary.normals));rows.append(cfg.w_curl_boundary*torch.cat((Ub[5],Zb),1));rhs.append(cfg.w_curl_boundary*case.exact_curl(boundary.points));A=torch.cat(rows);b=torch.cat(rhs)
        if lift_coeff is not None:
            b=b-A[:,:n_lift]@lift_coeff
            A=A[:,n_lift:]
        return A,b,div
    # State 0 is the initial distribution; state k follows k Adam updates.
    for k in range(cfg.ad_steps+1):
        p=torch.nn.functional.softplus(params);p_pressure=torch.nn.functional.softplus(pressure_params);tanh.set_p(p);pt.set_p(p_pressure)
        log_r=None
        if logs is not None:
            if log_params is not None:logs.set_p(LogSources.parameters_from_raw(log_params))
            log_r=logs.p
            if bool(torch.any(case.geometry.contains(logs.sources().detach(),False))):raise RuntimeError('adaptive AD3O logarithmic sources entered the physical domain')
        phase=time.perf_counter();A,b,div_matrix=assemble();assembly_time+=time.perf_counter()-phase
        phase=time.perf_counter();c,_,_= _solve(A.detach(),b.detach(),cfg.ridge_lambda,cfg.ad_lstsq_solver);ad_solve_time+=time.perf_counter()-phase;res=A@c-b;loss=ridge_objective(res,c,cfg.ridge_lambda)
        ni=len(interior);nb=len(boundary.points);i0=2*ni;i1=i0+(ni if cfg.method=='AD-RaNN' else 0);i2=i1+nb;i3=i2+nb;nv=div_matrix.shape[1];full_c=c if lift_coeff is None else torch.cat((lift_coeff,c));div_value=div_matrix@full_c[:nv]
        radii=torch.cat((p.detach(),p_pressure.detach())).cpu().tolist()
        diagnostics=torch.stack((torch.sqrt(torch.mean((res[:i0]/cfg.w_pde)**2)),torch.sqrt(torch.mean(div_value**2)),torch.sqrt(torch.mean((res[i1:i2]/cfg.w_normal)**2)),torch.sqrt(torch.mean((res[i2:i3]/cfg.w_curl_boundary)**2)))).detach().cpu().tolist()
        row={'stage':'main','step':k,'objective':float(loss.detach()),'r_x':radii[0],'r_y':radii[1],'p_r_x':radii[2],'p_r_y':radii[3],'log_r':None if log_r is None else log_r.detach().cpu().tolist(),'pde_rms':diagnostics[0],'div_rms':diagnostics[1],'normal_boundary_rms':diagnostics[2],'curl_boundary_rms':diagnostics[3]};hist.append(row)
        log_text='' if log_r is None else f"  log-r={row['log_r']}"
        if cfg.show_iterations: print(f"  step={k} objective={row['objective']:.6e} u_r=({row['r_x']:.6g},{row['r_y']:.6g}) p_r=({row['p_r_x']:.6g},{row['p_r_y']:.6g}){log_text}")
        if best is None or row['objective']<best[0]:best=(row['objective'],params.detach().clone(),pressure_params.detach().clone(),None if log_params is None else log_params.detach().clone(),k)
        if k == cfg.ad_steps: break
        phase=time.perf_counter();opt.zero_grad();loss.backward();opt.step();backward_time+=time.perf_counter()-phase
    p=torch.nn.functional.softplus(best[1]);p_pressure=torch.nn.functional.softplus(best[2]);tanh.set_p(p);pt.set_p(p_pressure)
    final_log_r=None
    if logs is not None:
        if log_params is not None:logs.set_p(LogSources.parameters_from_raw(best[3]).detach())
        final_log_r=logs.p
    log_values=None if final_log_r is None else final_log_r.cpu().tolist();flat_log={f'final_log_r{i+1}_{axis}':None if log_values is None else log_values[i][j] for i in range(3) for j,axis in enumerate(('x','y'))}
    phase=time.perf_counter();A,b,_=assemble();final_assembly_time=time.perf_counter()-phase
    phase=time.perf_counter();c,rank,cond=_solve(A,b,0.,cfg.final_lstsq_solver);final_solve_time=time.perf_counter()-phase
    synchronize(interior.device);solve_elapsed=time.perf_counter()-t0
    main_coeff=c.detach().clone()
    if lift_coeff is not None:c=torch.cat((lift_coeff,c))
    mean_points,mean_weights=pressure_mean_points
    pressure_basis_mean=(mean_weights[:,None]*pt.jet(mean_points,0)['v']).sum(0)/case.geometry.area
    pressure_raw_mean=float(pressure_basis_mean@c[-cfg.m_p:])
    coarse_x,coarse_w=volume_gauss(case.geometry,24,96,device=interior.device,dtype=interior.dtype)
    coarse_mean=float((coarse_w*(pt.jet(coarse_x,0)['v']@c[-cfg.m_p:])).sum()/case.geometry.area)
    info={'Reported count':len(c)-cfg.m_p,'matrix':list(A.shape),'assembled_blocks':['momentum']+(['div'] if cfg.method=='AD-RaNN' else [])+['normal_boundary','curl_boundary'],'div_rows_assembled':cfg.method=='AD-RaNN','rank':rank,'condition':cond,'best_ad_iteration':best[4],'initial_r_u':[cfg.p0_x,cfg.p0_y],'initial_r_p':[cfg.p_r0_x,cfg.p_r0_y],'adaptive_r_u':p.cpu().tolist(),'adaptive_r_p':p_pressure.cpu().tolist(),'adaptive_p':p.cpu().tolist(),'m_mean':len(mean_points),'pressure_mean_sampling':'ellipse-difference Gauss-Legendre quadrature','pressure_raw_gauss_mean':pressure_raw_mean,'pressure_gauss_refinement_delta':pressure_raw_mean-coarse_mean,'pressure_mean_constraint_row':False,'log_source_group_order':['hole1','hole2','outer'],'initial_log_r':[list(v) for v in cfg.log_initial_r],'adaptive_log_r':log_values,'ad_optimizer':cfg.ad_optimizer,'ad_lstsq_solver':cfg.ad_lstsq_solver,'ad_ridge_lambda':cfg.ridge_lambda,'final_lstsq_solver':cfg.final_lstsq_solver,'final_ridge_lambda':0.,'feature_setup_time':feature_setup_time,'assembly_time':assembly_time,'ad_solve_time':ad_solve_time,'ad_backward_time':backward_time,'final_assembly_time':final_assembly_time,'final_solve_time':final_solve_time,'train_or_solve_time':solve_elapsed}
    # Exclude construction/cache retrieval from the main-stage wall clock,
    # then charge the lift's original solve time even on a cache hit.
    info['train_or_solve_time']+=lift_info['time']-lift_elapsed
    info.update(flat_log)
    info['TotalCoefficientCount']=len(c)
    info['PressureDOF']=cfg.m_p
    info['HarmonicDimension']=2 if logs is not None else 0
    if logs is not None:assert info['Reported count']==cfg.lifting_m+cfg.m_exact+info['HarmonicDimension']
    info.update(lifting_mode='fixed_auxiliary' if lift_coeff is not None else ('joint' if logs is not None else 'none'),MainDOF=int(A.shape[1]),LiftingDOF=n_lift,
        LiftTime=lift_info['time'],MainTime=info['train_or_solve_time']-lift_info['time'],lifting=lift_info)
    solution=Solution(case,cfg,c,tanh,pt,logs,harm,pressure_basis_mean)
    solution.lift_coeff=lift_coeff;solution.main_coeff=main_coeff
    return solution,lift_info['history']+hist,info

# Case execution workflow used by run.py and parameter sweeps.
import gc,time,contextlib,io,json,hashlib
from pathlib import Path
import torch
from collocation import synchronize
from model_io import harmonic_cache_matches

def _harmonic(args,case):
    root=Path(args.results_dir)
    from methods.ad3o.harmonic.harmonic_log import ALGORITHM_VERSION
    signature_data={
      'geometry':vars(case.geometry),'m':args.h_m,'seed':args.h_seed,
      'steps':args.h_steps,'lr':args.h_lr,'ridge':args.h_ridge,
      'initial_r':args.log_r_init,'interior':args.h_n_interior,
      'boundary_outer':args.h_n_boundary_outer,'boundary_hole':args.h_n_boundary_hole,
      'adapt_solver':args.ad_solver,'final_solver':args.final_solver,
    }
    signature_data['algorithm_version']=ALGORITHM_VERSION
    signature=hashlib.sha256(json.dumps(signature_data,sort_keys=True,default=str).encode()).hexdigest()[:16]
    ck=root/'harmonic'/'harmonic.pt'
    if harmonic_cache_matches(ck, signature, VERSION):
      cached=HarmonicBasis.load(ck,case.geometry,args.device)
      if 'harmonic_time' in cached.metadata and cached.metadata.get('TimingScopeVersion') == VERSION and cached.metadata.get('cache_signature') == signature:
          mm=cached.metadata;_report_auxiliary('harmonic',signature,'loaded',{'h_div':max(mm.get('h_div',[0.])), 'h_curl':max(mm.get('h_curl',[0.])), 'h_normal':max(mm.get('h_normal',[0.]))})
          return cached,float(mm['harmonic_time'])
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.synchronize(device)
    started=time.perf_counter()
    x,b=make_cloud(args.h_n_interior,args.h_n_boundary_outer,args.h_n_boundary_hole,case.geometry,args.h_seed+11,args.device)
    with contextlib.redirect_stdout(io.StringIO()):
      model,hist,metrics=solve_harmonic(case.geometry,x,b,m=args.h_m,seed=args.h_seed,ad_steps=args.h_steps,
        ad_lr=args.h_lr,ridge=args.h_ridge,initial_r=args.log_r_init,w_boundary=1.,
        ad_lstsq_solver=args.ad_solver,final_lstsq_solver=args.final_solver)
    if device.type=='cuda':torch.cuda.synchronize(device)
    harmonic_time=time.perf_counter()-started-metrics['harmonic_verification_time'];metrics['harmonic_time']=harmonic_time;metrics['cache_signature']=signature;model.metadata=metrics
    _report_auxiliary('harmonic',signature,'computed',{'h_div':max(metrics.get('h_div',[0.])), 'h_curl':max(metrics.get('h_curl',[0.])), 'h_normal':max(metrics.get('h_normal',[0.]))})
    metrics.update(adapt_history=hist, construction_settings=signature_data)
    model.save(ck);return model,harmonic_time

def run(args):
    case=load_case()
    mean_x=volume_gauss(case.geometry,32,128,device=args.device,dtype=torch.float64)
    harm,harmonic_time=_harmonic(args,case) if any(m in AD3O_METHODS for m in args.methods) else (None,0.);rows=[];root=Path(args.results_dir)
    for method in args.methods:
      n_interior=args.n_interior;n_outer=args.n_boundary_outer;n_hole=args.n_boundary_hole
      x,b=make_cloud(n_interior,n_outer,n_hole,case.geometry,args.seed+101,args.device)
      if args.show_iterations:print(f'\n{method}:')
      ru,rp,rl=tuple(args.r_u),tuple(args.r_p),tuple(map(tuple,args.lifting_log_r_init));synchronize(args.device);t0=time.perf_counter()
      init_time=0.
      if args.show_iterations:print(f'  manual initial r: u={ru}, p={rp}, log={rl if method=="AD3O-RaNN" else None}')
      cfg=Config(lifting_w_normal=args.lifting_w_normal,lifting_ad_solver=args.lifting_ad_solver,lifting_final_solver=args.lifting_final_solver,lifting_m=args.lifting_m,lifting_steps=args.lifting_steps,lifting_lr=args.lifting_lr,lifting_ridge=args.lifting_ridge,method=method,m_exact=args.m_exact,m_p=args.m_p,seed=args.seed,p0_x=ru[0],p0_y=ru[1],
        p_r0_x=rp[0],p_r0_y=rp[1],ad_steps=args.steps,ad_lr=args.lr,ridge_lambda=args.ridge,
        w_pde=args.w_pde,w_div=args.w_div,w_normal=args.w_normal,w_curl_boundary=args.w_curl,chunk=args.eval_chunk,
        ad_lstsq_solver=args.ad_solver,final_lstsq_solver=args.final_solver,log_initial_r=rl,show_iterations=False)
      lift_b=b
      if method=='AD3O-RaNN':
        _,lift_b=make_cloud(n_interior,args.lifting_boundary_outer,args.lifting_boundary_hole,case.geometry,args.seed+101,args.device)
      sol,hist,info=solve(case,x,b,cfg,harm if method in AD3O_METHODS else None,mean_x,lifting_boundary=lift_b)
      synchronize(args.device); error_started=time.perf_counter();met=compute_errors(sol,b,n_mc=args.n_mc,seed=args.seed+9001,chunk=args.eval_chunk); synchronize(args.device); error_time=time.perf_counter()-error_started
      fig=None if not args.plot else plot_solution(sol,method,args.figures_dir,f"{args.m_exact}_mLift{args.lifting_m}_mp{args.m_p}",args.seed,args.grid_size)
      row={'Method':method,'m_u':list(args.m_u),'m_lift':args.lifting_m if method in AD3O_METHODS else 0,'m_exact':args.m_exact,'m_p':args.m_p,'seed':args.seed,'Reported count':info['Reported count'],
        'uRelL2':met['Relative L2 Error u'],'pRelL2':met['Relative L2 Error p'],'pGaussRefinementDelta':info['pressure_gauss_refinement_delta'],'DivL2':met['L2(div u)'],
        'NormalBCL2':met['Boundary Normal Error'],'CurlBCL2':met['Boundary Curl Error'],'MomentumL2':met['Momentum Residual'],'pMean':met['|mean(p)|'],
        'r_u_init':info['initial_r_u'],'r_u_final':info['adaptive_r_u'],'r_p_init':info['initial_r_p'],'r_p_final':info['adaptive_r_p'],
        'r_log_init':info['initial_log_r'] if method in AD3O_METHODS else None,'r_log_final':info['adaptive_log_r'],
        'BestStep':info['best_ad_iteration'],
        'HarmonicTime':harmonic_time if method in AD3O_METHODS else 0.,
        'Figure':fig}
      row.update({k:info[k] for k in ('MainDOF','LiftingDOF','LiftTime','MainTime','lifting_mode','PressureDOF','TotalCoefficientCount','HarmonicDimension')})
      row['LiftingParameters']={'steps':args.lifting_steps,'lr':args.lifting_lr,'ridge':args.lifting_ridge,'normal_weight':args.lifting_w_normal,'log_r_init':args.lifting_log_r_init,'boundary_outer':args.lifting_boundary_outer,'boundary_hole':args.lifting_boundary_hole,'adapt_solver':args.lifting_ad_solver,'final_solver':args.lifting_final_solver} if method=='AD3O-RaNN' else None
      row['LiftNormalTrainRMS']=info['lifting'].get('train_rms') if info['LiftingDOF'] else None
      if harm is not None and method in AD3O_METHODS:
        hm=harm.metadata
        C=np.asarray(hm['verification_circulation_matrix'],dtype=float)
        row.update(HarmonicNormalMax=max(hm['h_normal']),HarmonicMomentRank=int(np.linalg.matrix_rank(C)),HarmonicMomentCond=float(np.linalg.cond(C)))
      row['HarmonicDOF']=coefficient_count(harm.coefficients) if method in AD3O_METHODS else 0
      row['m_harm']=args.h_m if method in AD3O_METHODS else 0
      row['AuxiliaryDOF']=row['LiftingDOF']+row['HarmonicDOF']
      row['SumTime']=row['HarmonicTime']+row['LiftTime']+row['MainTime']
      row['FieldCoefficientCount']=row['Reported count']
      record(row, main=row['MainDOF'], lift=row['LiftingDOF'], harmonic=row['HarmonicDOF'],
             pressure=sol.c[-cfg.m_p:].numel(), pressure_mode='joint',
             tl=row['LiftTime'], th=row['HarmonicTime'], ts=row['MainTime'])
      row['SumTime']=row['TSum']
      row['n_interior']=n_interior;row['n_boundary']=len(b.points)
      rows.append(row)
      del sol;gc.collect()
    return rows
from types import SimpleNamespace
from collocation import resolve_device
_CASE_ROOT = Path(__file__).resolve().parents[2]

def validate_m_u(value):
    if not isinstance(value,(list,tuple)) or len(value)!=2 or any(isinstance(v,bool) or not isinstance(v,int) or v<=0 for v in value):
        raise ValueError('m_u must be [positive lifting width, positive exact width]')
    return list(value)


def build_args(c,method=None,m_u=None,m_p=None,seed=None,device=None,show_iterations=True,plot=None):
 s=c['example'];sm=c['sampling'];a=c['adapt'];w=c['weights'];h=c['harmonic'];p=c['performance'];v=c['visualization'];f=c['features'];ln=c['linear']
 if ln['adapt_backend'] not in ('torch','scipy') or ln['final_backend'] not in ('torch','scipy'):raise ValueError('Oseen linear backends must be torch or scipy')
 lift=c['lifting'];widths=validate_m_u(s['m_u'] if m_u is None else m_u)
 lift_width,main_width=widths
 if float(w['lifting_normal'])<=0:raise ValueError('lifting.weights.normal must be positive')
 for backend in (ln['lifting_adapt_backend'], ln['lifting_final_backend']):
  if backend not in ('torch','scipy'):raise ValueError('lifting linear backends must be torch or scipy')
 resolved=str(resolve_device(device or p['device']))
 def solver_name(backend):return 'scipy-gelsd' if backend=='scipy' else ('torch-svd' if torch.device(resolved).type=='cuda' else 'torch-gelsd')
 return SimpleNamespace(m_u=widths,lifting_w_normal=float(w['lifting_normal']),lifting_log_r_init=lift["log_r_init"],lifting_boundary_outer=int(sm['lifting_boundary_outer']),lifting_boundary_hole=int(sm['lifting_boundary_hole']),lifting_ad_solver=solver_name(ln['lifting_adapt_backend']),lifting_final_solver=solver_name(ln['lifting_final_backend']),lifting_m=lift_width,lifting_steps=int(lift.get('steps',a['steps'])),lifting_lr=float(lift.get('lr',a['lr'])),lifting_ridge=float(lift.get('ridge',a['ridge'])),config=c,methods=([method] if method is not None else list(s.get('methods',c['methods'])) if show_iterations else list(c['methods'])),m_exact=main_width,m_p=int(m_p or s['m_p']),seed=int(s['seed'] if seed is None else seed),device=resolved,r_u=f['velocity_r_init'],r_p=f['pressure_r_init'],log_r_init=h['log_r_init'],steps=int(a['steps']),lr=float(a['lr']),ridge=float(a['ridge']),w_pde=float(w['pde']),w_div=float(w['divergence']),w_normal=float(w['normal']),w_curl=float(w['curl_boundary']),n_interior=int(sm['interior']),n_boundary_outer=int(sm['boundary_outer']),n_boundary_hole=int(sm['boundary_hole']),n_mc=int(sm['error_mc']),h_m=int(h['m']),h_seed=int(h['seed']),h_steps=int(h['steps']),h_lr=float(h['lr']),h_ridge=float(h['ridge']),h_n_interior=int(sm['harmonic_interior']),h_n_boundary_outer=int(sm['harmonic_boundary_outer']),h_n_boundary_hole=int(sm['harmonic_boundary_hole']),ad_backend=ln['adapt_backend'],final_backend=ln['final_backend'],ad_solver=solver_name(ln['adapt_backend']),final_solver=solver_name(ln['final_backend']),eval_chunk=int(c['chunking']['eval_chunk_size']),show_iterations=show_iterations,plot=v['enabled'] if plot is None else plot,grid_size=int(v['grid_size']),results_dir=str(_CASE_ROOT/'results'/'oseen_two_hole'),figures_dir=str(_CASE_ROOT/'figures'/'oseen_two_hole'))
















