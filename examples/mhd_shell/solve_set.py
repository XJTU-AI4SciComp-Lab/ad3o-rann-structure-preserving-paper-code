"""MHD shell comparison with direct, curl, and harmonic-completed trial spaces."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import numpy as np
import torch
from examples.mhd_shell.problem import *
from examples.mhd_shell.problem import _curl
from methods.ad3o.processor.mhd_features import (
    field_jet, harmonic_jet, mix, flatten_columns as flat, JET_KEYS,
)
from linear_solver import least_squares, ridge_least_squares
from reporting import record, fields, aggregate, format_fields, print_aggregate, format_run
from collocation import resolve_device, synchronize

METHODS=('AD-RaNN','ADSP-RaNN','AD3O-RaNN')
INTERNAL_METHODS=('AD_direct','ADSP_before','AD3O_otho')


class TanhDirect(RandomCore):
    """Unconstrained componentwise tanh features for AD-RaNN."""
    @property
    def n_u(self): return 3*self.m
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.eps=torch.zeros((3,3,3),device=self.W0.device,dtype=self.W0.dtype)
        self.eps[0,1,2]=self.eps[1,2,0]=self.eps[2,0,1]=1
        self.eps[0,2,1]=self.eps[2,1,0]=self.eps[1,0,2]=-1


def add(a,b,scale=1.):
    return {k:v+scale*b[k] for k,v in a.items()}


def cat(a,b):
    return {k:torch.cat((v,b[k]),dim=1) for k,v in a.items()}


def trace_rows(jet,normals):
    bn=torch.einsum('nmi,ni->nm',jet['v'],normals)
    ct=torch.linalg.cross(normals[:,None,:].expand_as(jet['curl']),jet['curl'])
    return bn,flat(ct)


class Model:
    def __init__(self,case,cfg,method,seed,device):
        self.case=case; self.cfg=cfg; self.method=method
        example=cfg.get('example',{}); feature_cfg=cfg.get('features',{}); base_scales=cfg.get('scales',{})
        scales={'u':feature_cfg.get('u_r_init',base_scales.get('u',[1,1,1])),
                'B':feature_cfg.get('B_r_init',base_scales.get('B',[1,1,1])),
                'p':feature_cfg.get('p_r_init',base_scales.get('p',[1,1,1]))}
        self.device=device; self.seed=seed; s={'u':int(cfg.get('m_u',example.get('m_u',96))),
            'B':int(cfg.get('m_B',example.get('m_B',96))),
            'p':int(cfg.get('m_p',example.get('m_p',96)))}
        def core(name,offset,order):
            return CurlBasis(s[name],case=case,seed=seed+offset,
                rx=scales[name][0],ry=scales[name][1],rz=scales[name][2],
                order=order,device=device,dtype=torch.float64)
        if method=='AD_direct':
            self.proc=TanhDirect(s['B'],case=case,seed=seed+2200,
                rx=scales['B'][0],ry=scales['B'][1],rz=scales['B'][2],device=device)
            self.u=TanhDirect(s['u'],case=case,seed=seed+3300,
                rx=scales['u'][0],ry=scales['u'][1],rz=scales['u'][2],device=device)
        else:
            self.proc=core('B',2200,3)
            self.u=core('u',3300,2)
        self.p=core('p',4400,0)
        self.fixed=FixedPointCache()
        self._quadrature={}
        self._boundary_curl_poly=_curl(case.Bc_poly)
        # Use the original magnetic bases. The prescribed total cut flux is
        # assembled for every method, including the curl bases.
        self.prescribed_flux=float(cfg.get('problem',{}).get('cut_flux',case.prescribed_cut_flux))

    def quadrature(self,kind,orders):
        key=(kind,tuple(orders))
        if key not in self._quadrature:
            build={'volume':volume_gauss,'boundary':boundary_gauss,'flux':cut_surface_gauss}[kind]
            self._quadrature[key]=build(self.case,*orders,device=self.device)
        return self._quadrature[key]

    def forcing(self,x):
        return self.fixed.get(x,'forcing',lambda:self.case.forcing(x))

    def boundary_trace(self,x,normals):
        # The curl itself is point-dependent; normals are contracted afterwards.
        curl=self.fixed.get(x,'boundary_curl',lambda:self.case._vector(self._boundary_curl_poly,x))
        return torch.linalg.cross(normals,curl)

    def blocks(self,x,mode='full'):
        """Original magnetic exact/direct columns and the explicit harmonic jet."""
        cached=self.fixed.get(x,'harmonic',lambda:harmonic_jet(self.case,x))
        h={key:cached[key] for key in JET_KEYS[mode]}
        if self.method=='AD_direct':
            return field_jet(self.proc,x,'direct',mode=mode),h
        return field_jet(self.proc,x,'curl',self.proc.order,mode=mode),h

    def magnetic(self,x,mode='full'):
        jp,h=self.blocks(x,mode)
        basis=cat(jp,h) if self.method=='AD3O_otho' else jp
        return basis,mix(h,h['v'].new_zeros((1,1)))

    def fields(self,x,mode='full',coefficients=None,pressure=True):
        ub=field_jet(self.u,x,'direct' if self.method=='AD_direct' else 'curl',0 if self.method=='AD_direct' else 2,mode=mode); bb,b0=self.magnetic(x,mode)
        coefficients=self.c if coefficients is None else coefficients
        nu=ub['v'].shape[1]
        cu=coefficients[:nu]; cb=coefficients[nu:-self.p.m]; cp=coefficients[-self.p.m:]
        uj=mix(ub,cu[:,None]); bj=add(mix(bb,cb[:,None]),b0)
        pp=self.p.centered_scalar(x)@cp if pressure is True else None
        gp=None
        if pressure and mode in ('full','pde'):
            pg=self.p.scalar_derivatives(x,1)[1]
            gp=torch.einsum('nmi,m->ni',pg,cp)
        return uj,bj,pp,gp


def column_counts(model):
    direct=model.method=='AD_direct'
    nu=3*model.u.m if direct else model.u.m
    nB=3*model.proc.m if direct else model.proc.m+int(model.method=='AD3O_otho')
    return nu,nB,model.p.m,nu+nB+model.p.m


def interior_rows(model,xi,n_interior):
    """PDE and divergence rows without any boundary feature evaluation."""
    case=model.case; cfg=model.cfg; weights=cfg['weights']
    direct=model.method=='AD_direct'
    u=field_jet(model.u,xi,'direct' if direct else 'curl',0 if direct else 2,mode='pde'); B,B0=model.magnetic(xi,'pde')
    nu,nB,np_,total=column_counts(model)
    n=len(xi); nz=lambda rows:torch.zeros((rows,total),device=xi.device,dtype=xi.dtype)
    fu,fB=model.forcing(xi); pg=model.p.scalar_derivatives(xi,1)[1]
    M1=nz(3*n); M2=nz(3*n)
    M1[:,:nu]=-case.nu*flat(u['lap']); M1[:,nu:nu+nB]=-case.beta*flat(B['da']); M1[:,-np_:]=flat(pg)
    M2[:,:nu]=-case.beta*flat(u['da']); M2[:,nu:nu+nB]=-case.eta*flat(B['lap'])
    pde_weight=float(weights.get('pde',1.))
    pde=torch.cat((pde_weight*M1,pde_weight*M2))
    pde_rhs=torch.cat((pde_weight*(fu+case.beta*B0['da'][:,0]).reshape(-1),
         pde_weight*(fB+case.eta*B0['lap'][:,0]).reshape(-1)))
    # Both curl bases are divergence-free by construction.
    if not direct:
        return pde,pde_rhs,xi.new_empty((0,total)),xi.new_empty(0)
    row=nz(n); row[:,nu:nu+nB]=weights['div']*B['div']
    div=[row]; div_rhs=[-weights['div']*B0['div'][:,0]]
    row=nz(n); row[:,:nu]=weights['divergence']*u['div']
    div.append(row); div_rhs.append(xi.new_zeros(n))
    return pde,pde_rhs,torch.cat(div),torch.cat(div_rhs)


def boundary_rows(model,xb,nb,n_boundary):
    """Boundary constraints need values and curl, not Laplacians."""
    weights=model.cfg['weights']
    nu,nB,np_,total=column_counts(model)
    # The Q^2 velocity and Q^3 magnetic potentials enforce the local traces.
    if model.method!='AD_direct':
        return xb.new_empty((0,total)),xb.new_empty(0)
    B,B0=model.magnetic(xb,'trace')
    bn,ct=trace_rows(B,nb); bn0,ct0=trace_rows(B0,nb)
    C=torch.cat((weights['normal']*bn,weights['curl_trace']*ct))
    C0=torch.cat((weights['normal']*bn0[:,0],weights['curl_trace']*ct0[:,0]))
    target=torch.cat((xb.new_zeros(len(xb)),weights['curl_trace']*model.boundary_trace(xb,nb).reshape(-1)))
    row=xb.new_zeros((len(C),total)); row[:,nu:nu+nB]=C
    rows=[row]; rhs=[target-C0]
    ub=field_jet(model.u,xb,'direct',mode='value')
    row=xb.new_zeros((3*len(xb),total)); row[:,:nu]=weights.get('velocity_boundary',weights['normal'])*flat(ub['v'])
    rows.append(row); rhs.append(xb.new_zeros(3*len(xb)))
    return torch.cat(rows),torch.cat(rhs)


def global_rows(model,xq,wq):
    """The same prescribed magnetic flux equation belongs to all three methods."""
    nu,nB,np_,total=column_counts(model)
    return magnetic_flux_constraint(model,total,nu,nB)


def _assemble_chunk(model,xi,xb,nb,xq,wq,n_interior,n_boundary):
    pde,bp,div,bd=interior_rows(model,xi,n_interior)
    bc,bb=boundary_rows(model,xb,nb,n_boundary)
    extra,be=global_rows(model,xq,wq)
    rows=[pde,div,bc,extra]; rhs=[bp,bd,bb,be]
    return torch.cat(rows),torch.cat(rhs)


def magnetic_flux_constraint(model,total,nu,nB):
    """Apply the prescribed flux to every column of the full magnetic field."""
    xf,nf,wf=model.quadrature('flux',model.cfg['quadrature']['flux'])
    basis,fixed=model.magnetic(xf,'value')
    values=torch.einsum('n,nmi,ni->m',wf,basis['v'],nf)
    fixed_flux=torch.einsum('n,ni,ni->',wf,fixed['v'][:,0],nf)
    row=values.new_zeros((1,total))
    weight=model.cfg['weights']['flux']
    row[0,nu:nu+nB]=weight*values
    return row,(weight*(values.new_tensor(model.prescribed_flux)-fixed_flux)).reshape(1)


def assemble(model,xi,xb,nb,xq,wq):
    """Assemble the MHD least-squares system in bounded-memory chunks."""
    chunk=int(model.cfg.get('chunking',{}).get('assembly_chunk_size',0) or 0)
    if chunk<=0:
        return _assemble_chunk(model,xi,xb,nb,xq,wq,len(xi),len(xb))
    n_interior=len(xi); n_boundary=len(xb); pde=[]; pde_rhs=[]; div=[]; div_rhs=[]; bc=[]; bc_rhs=[]
    for i in range(0,n_interior,chunk):
        Ap,bp,Ad,bd=interior_rows(model,xi[i:i+chunk],n_interior)
        pde.append(Ap); pde_rhs.append(bp); div.append(Ad); div_rhs.append(bd)
    if model.method=='AD_direct':
        for j in range(0,n_boundary,chunk):
            Ab,bb=boundary_rows(model,xb[j:j+chunk],nb[j:j+chunk],n_boundary)
            bc.append(Ab); bc_rhs.append(bb)
    extra,be=global_rows(model,xq,wq); bc.append(extra); bc_rhs.append(be)
    return torch.cat(pde+div+bc),torch.cat(pde_rhs+div_rhs+bc_rhs)


def adaptive_objective(model,xi,xb,nb,xq,wq,coefficients,ridge=0.,backward=False):
    """Full collocation objective, with one independent graph per assembly chunk.

    Coefficients have been refitted at the current scales. Holding them fixed
    during differentiation gives the envelope gradient of the ridge objective.
    """
    chunk=int(model.cfg.get('chunking',{}).get('assembly_chunk_size',128) or 128)
    n_interior,n_boundary=len(xi),len(xb)
    direct=model.method=='AD_direct'
    coefficients=coefficients.detach()
    total=float(ridge*coefficients.square().sum())
    def accumulate(A,b):
        loss=(A@coefficients-b).square().sum()
        value=float(loss.detach())
        if not np.isfinite(value):raise FloatingPointError('nonfinite MHD adaptive objective')
        if backward:loss.backward()
        return value
    # No feature graph or residual is retained across chunks.
    for start in range(0,n_interior,chunk):
        x=xi[start:start+chunk]
        uj,bj,_,gp=model.fields(x,'pde',coefficients,pressure='gradient')
        fu,fB=model.forcing(x)
        ru=-model.case.nu*uj['lap'][:,0]+gp-model.case.beta*bj['da'][:,0]-fu
        rb=-model.case.eta*bj['lap'][:,0]-model.case.beta*uj['da'][:,0]-fB
        residual=[model.cfg['weights'].get('pde',1.)*ru.reshape(-1),
                  model.cfg['weights'].get('pde',1.)*rb.reshape(-1)]
        if direct:
            residual.append(model.cfg['weights']['div']*bj['div'].reshape(-1))
            residual.append(model.cfg['weights']['divergence']*uj['div'].reshape(-1))
        loss=torch.cat(residual).square().sum()
        value=float(loss.detach())
        if not np.isfinite(value):raise FloatingPointError('nonfinite MHD adaptive objective')
        if backward:loss.backward()
        total+=value
    if direct:
        for start in range(0,n_boundary,chunk):
            x=xb[start:start+chunk]; normal=nb[start:start+chunk]
            uj,bj,_,_=model.fields(x,'trace',coefficients,pressure=False)
            weights=model.cfg['weights']
            bn=(bj['v'][:,0]*normal).sum(1)
            ct=torch.linalg.cross(normal,bj['curl'][:,0])-model.boundary_trace(x,normal)
            residual=[weights['normal']*bn,weights['curl_trace']*ct.reshape(-1)]
            residual.append(weights.get('velocity_boundary',weights['normal'])*uj['v'].reshape(-1))
            loss=torch.cat(residual).square().sum()
            value=float(loss.detach())
            if not np.isfinite(value):raise FloatingPointError('nonfinite MHD adaptive objective')
            if backward:loss.backward()
            total+=value
    row,rhs=global_rows(model,xq,wq)
    total+=accumulate(row,rhs)
    return total


def diagnostics(model,quad):
    case=model.case; dev=model.device
    x,w=model.quadrature('volume',quad['volume'])
    chunk=int(model.cfg.get('chunking',{}).get('eval_chunk_size',0) or 0) or len(x)
    def sqsum(v,weights):
        return torch.sum(weights*v.reshape(len(v),-1).square().sum(1))
    sums={k:torch.zeros((),device=dev,dtype=x.dtype) for k in ('eu','u','eB','B','ep','p','divu','divB','mom','ind')}
    pmean=torch.zeros((),device=dev,dtype=x.dtype)
    for start in range(0,len(x),chunk):
        xs=x[start:start+chunk]; ws=w[start:start+chunk]
        uj,bj,p,gp=model.fields(xs,'pde'); u=uj['v'][:,0]; B=bj['v'][:,0]
        fu,fB=model.forcing(xs)
        exact_u,exact_B,exact_p=model.fixed.get(xs,'truth',lambda:(case.exact_u(xs),case.exact_B(xs),case.exact_p(xs)))
        ru=-case.nu*uj['lap'][:,0]+gp-case.beta*bj['da'][:,0]-fu
        rb=-case.eta*bj['lap'][:,0]-case.beta*uj['da'][:,0]-fB
        sums['eu']+=sqsum(u-exact_u,ws); sums['u']+=sqsum(exact_u,ws)
        sums['eB']+=sqsum(B-exact_B,ws); sums['B']+=sqsum(exact_B,ws)
        sums['ep']+=sqsum(p-exact_p,ws); sums['p']+=sqsum(exact_p,ws)
        sums['divu']+=sqsum(uj['div'],ws); sums['divB']+=sqsum(bj['div'],ws)
        sums['mom']+=sqsum(ru,ws); sums['ind']+=sqsum(rb,ws); pmean+=(ws*p).sum()
    out=dict(uRelL2=float(torch.sqrt(sums['eu']/sums['u'])),
        BRelL2=float(torch.sqrt(sums['eB']/sums['B'])),
        pRelL2=float(torch.sqrt(sums['ep']/sums['p'])),
        DivUL2=float(torch.sqrt(sums['divu'])),DivBL2=float(torch.sqrt(sums['divB'])),
        MomentumL2=float(torch.sqrt(sums['mom'])),InductionL2=float(torch.sqrt(sums['ind'])),
        pMean=abs(float(pmean/case.volume)))
    xb,nb,wb=model.quadrature('boundary',quad['boundary'])
    bsum={'u':torch.zeros((),device=dev,dtype=x.dtype),'bn':torch.zeros((),device=dev,dtype=x.dtype),'curl':torch.zeros((),device=dev,dtype=x.dtype)}
    for start in range(0,len(xb),chunk):
        xbs=xb[start:start+chunk]; nbs=nb[start:start+chunk]; wbs=wb[start:start+chunk]
        ub,Bb,_,_=model.fields(xbs,'trace',pressure=False)
        bsum['u']+=sqsum(ub['v'][:,0],wbs)
        bsum['bn']+=sqsum((Bb['v'][:,0]*nbs).sum(1),wbs)
        bsum['curl']+=sqsum(torch.linalg.cross(nbs,Bb['curl'][:,0])-model.boundary_trace(xbs,nbs),wbs)
    out['BoundaryUL2']=float(torch.sqrt(bsum['u']))
    out['BoundaryBnL2']=float(torch.sqrt(bsum['bn']))
    out['BoundaryCurlL2']=float(torch.sqrt(bsum['curl']))
    xf,nf,wf=model.quadrature('flux',quad['flux'])
    _,bf,_,_=model.fields(xf,'value',pressure=False)
    out['FluxError']=abs(float(torch.einsum('n,ni,ni->',wf,bf['v'][:,0],nf))-model.prescribed_flux)
    return out


def parse_int_spec(spec):
    """Parse an integer/list specification, including inclusive ranges 1-20."""
    if isinstance(spec,(list,tuple)):
        return [int(v) for v in spec]
    values=[]
    for token in str(spec).split(','):
        token=token.strip()
        if not token: continue
        match=re.fullmatch(r'(-?\d+)\s*-\s*(-?\d+)',token)
        if match:
            start,stop=(int(match.group(1)),int(match.group(2)))
            step=1 if stop>=start else -1
            values.extend(range(start,stop+step,step))
        else:
            values.append(int(token))
    return values


def parse_pairs(spec):
    if isinstance(spec,(list,tuple)):
        return [tuple(int(v) for v in pair) for pair in spec]
    pairs=[]
    for token in str(spec).split(';'):
        values=[int(v.strip()) for v in token.split(',') if v.strip()]
        if len(values)!=3: raise ValueError(f'expected m_u,m_B,m_p triplets, got {token!r}')
        pairs.append(tuple(values))
    return pairs


@torch.no_grad()
def save_example_figures(model, method, seed, out_dir, grid_size=201, dpi=220,
                         z_slice=None):
    """Plot exact, numerical, and error components on a horizontal slice."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    case=model.case; n=int(grid_size)
    if n<21: raise ValueError('visualization.grid_size must be at least 21')
    z=case.L/2 if z_slice is None else float(z_slice)
    if not 0<=z<=case.L: raise ValueError(f'z_slice must be in [0, {case.L}]')
    q=np.linspace(-case.r_out,case.r_out,n); X,Y=np.meshgrid(q,q)
    mask=(X*X+Y*Y>case.r_in**2)&(X*X+Y*Y<case.r_out**2)
    points=torch.tensor(np.c_[X[mask],Y[mask],np.full(mask.sum(),z)],device=model.device,dtype=torch.float64)
    values={'u':[],'B':[],'p':[]}; exact={'u':[],'B':[],'p':[]}
    chunk=int(model.cfg.get('chunking',{}).get('eval_chunk_size',512))
    for block in points.split(chunk):
        uj,bj,p,_=model.fields(block,'value')
        for key,val in (('u',uj['v'][:,0]),('B',bj['v'][:,0]),('p',p)):
            values[key].append(val.detach().cpu())
        for key,fn in (('u',case.exact_u),('B',case.exact_B),('p',case.exact_p)):
            exact[key].append(fn(block).detach().cpu())
    paths=[]
    tag=f'{method}_mu{model.u.m}_mB{model.proc.m}_mp{model.p.m}_seed{seed}'
    for key in ('u','B','p'):
        numerical=torch.cat(values[key]).numpy(); truth=torch.cat(exact[key]).numpy()
        if key=='p': numerical=numerical.reshape(-1,1); truth=truth.reshape(-1,1)
        rows=truth.shape[1]
        fig,axes=plt.subplots(rows,3,figsize=(13.2,4.1*rows),squeeze=False,constrained_layout=True)
        for component in range(rows):
            ev=truth[:,component]; nv=numerical[:,component]; err=np.abs(nv-ev)
            lo=min(ev.min(),nv.min()); hi=max(ev.max(),nv.max())
            for col,(data,title) in enumerate(((ev,f'Exact {key}_{component+1}' if rows>1 else 'Exact p'),
                                                (nv,f'Numerical {key}_{component+1}' if rows>1 else 'Numerical p'),
                                                (err,f'Absolute error {key}_{component+1}' if rows>1 else 'Absolute error p'))):
                image=np.full(X.shape,np.nan); image[mask]=data
                ax=axes[component,col]
                im=ax.pcolormesh(X,Y,image,shading='auto',cmap='coolwarm',
                                 vmin=lo if col<2 else 0.,vmax=hi if col<2 else None)
                ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
                fig.colorbar(im,ax=ax,shrink=.86)
        path=out_dir/f'{key}_{tag}.png'
        fig.savefig(path,dpi=dpi,bbox_inches='tight'); plt.close(fig); paths.append(path)
    return paths


def run_one(cfg,method,seed,device=None):
    # Public manuscript names map to the three distinct trial spaces.
    requested_method=method
    method={'AD3O-RaNN':'AD3O_otho',
            'ADSP-RaNN':'ADSP_before','AD-RaNN':'AD_direct'}.get(method,method)
    if method not in INTERNAL_METHODS: raise ValueError(method)
    torch.set_default_dtype(torch.float64); torch.set_num_threads(int(cfg.get('performance',{}).get('torch_threads',cfg.get('threads',1))))
    dev=resolve_device(device or cfg.get('device') or cfg.get('performance',{}).get('device','cpu')); case=load_change_case(cfg['problem'])
    model=Model(case,cfg,method,seed,dev); g=torch.Generator(device=dev).manual_seed(seed+5500)
    xi=random_interior(case,cfg['sampling']['interior'],dev,generator=g)
    xb,nb=random_boundary(case,cfg['sampling']['boundary_per_piece'],dev,generator=g)
    xq,wq=model.quadrature('volume',cfg['quadrature']['volume'])
    model.p.set_mean_quadrature(xq,wq,case.volume)
    synchronize(dev);started=time.perf_counter()
    backend=cfg.get('linear',{}).get('final_backend','scipy')
    adapt_backend=cfg.get('linear',{}).get('adapt_backend',backend)
    adapt_cfg=cfg.get('adapt',{})
    adapt_steps=int(adapt_cfg.get('steps',0))
    adapt_ridge=float(adapt_cfg.get('ridge',1e-8))
    if adapt_steps<0 or adapt_ridge<0:raise ValueError('MHD steps and ridge must be nonnegative')
    adapt_history=[]
    best=None
    if adapt_steps>0:
        logs=torch.stack((model.u.rx.log(),model.u.ry.log(),model.u.rz.log(),
                          model.proc.rx.log(),model.proc.ry.log(),model.proc.rz.log(),
                          model.p.rx.log(),model.p.ry.log(),model.p.rz.log())).detach().clone().requires_grad_(True)
        optimizer=torch.optim.Adam([logs],lr=float(adapt_cfg.get('lr',0.05)))
        lower=torch.log(logs.new_tensor(adapt_cfg.get('r_min',[0.1]*9)))
        upper=torch.log(logs.new_tensor(adapt_cfg.get('r_max',[32.0]*9)))
        for step in range(adapt_steps+1):
            optimizer.zero_grad(set_to_none=True)
            model.u.set_log_scales(logs[0],logs[1],logs[2])
            model.proc.set_log_scales(logs[3],logs[4],logs[5])
            model.p.set_log_scales(logs[6],logs[7],logs[8])
            # Every state refits coefficients on all collocation points.
            with torch.no_grad():
                A,b=assemble(model,xi,xb,nb,xq,wq)
                model.c=ridge_least_squares(A,b,adapt_ridge,cfg['rcond'],adapt_backend)
                if step==adapt_steps:
                    value=float((A@model.c-b).square().sum()+adapt_ridge*model.c.square().sum())
                del A,b
            # The final candidate is evaluated, without an extra Adam update.
            if step<adapt_steps:
                value=adaptive_objective(model,xi,xb,nb,xq,wq,model.c,adapt_ridge,backward=True)
            adapt_history.append({'step':step,'objective':value,
                                  'r':logs.detach().exp().cpu().tolist()})
            if best is None or value<best[0]:best=(value,logs.detach().clone(),step)
            if step==adapt_steps:break
            optimizer.step()
            with torch.no_grad():logs.clamp_(min=lower,max=upper)
        with torch.no_grad():
            model.u.set_log_scales(best[1][0],best[1][1],best[1][2])
            model.proc.set_log_scales(best[1][3],best[1][4],best[1][5])
            model.p.set_log_scales(best[1][6],best[1][7],best[1][8])
    # Reassemble and solve once more using the selected adaptive scales.
    with torch.no_grad():
        A,b=assemble(model,xi,xb,nb,xq,wq)
        model.c=least_squares(A,b,rcond=cfg['rcond'],backend=backend)
    synchronize(dev);solve_time=time.perf_counter()-started
    row=dict(Method=requested_method,seed=seed,lift=0,u=model.u.m,B=model.proc.m,p=model.p.m,**{'Reported count':A.shape[1]},
                MainDOF=A.shape[1],LiftingDOF=0,HarmonicDOF=0,AuxiliaryDOF=0,
                lifting_mode='none',
        FitResidual=float(torch.linalg.vector_norm(A@model.c-b)),
        LiftTime=0.,MainTime=solve_time,AuxiliaryTime=0.,TrainSolveTime=solve_time,
        TotalSolveTime=solve_time,SolveTime=solve_time)
    assert int(A.shape[1]) == model.c.numel()
    record(row, main=model.c.numel(), ts=row['MainTime'],
           pressure=model.c[-model.p.m:].numel(), pressure_mode='joint')
    row['TotalSolveTime']=row['TSum']
    row['HarmonicAmplitude']=float(model.c[-model.p.m-1]) if method=='AD3O_otho' else 0.0
    row['HarmonicAmplitudeMode']='joint' if method=='AD3O_otho' else 'absent'
    row['HarmonicBasisType']='analytic' if method=='AD3O_otho' else 'none'
    row['PrescribedCutFlux']=model.prescribed_flux
    with torch.no_grad(): row.update(diagnostics(model,cfg['quadrature']))
    # Report the configured initial scales and the selected adaptive scales.
    for name,key in (('u','u_r_init'),('B','B_r_init'),('p','p_r_init')):
        value=tuple(float(v) for v in cfg['features'][key])
        row[f'r_{name}_init']=value
    row['r_u_final']=tuple(float(v.exp() if model.u.log_scales else v) for v in (model.u.rx,model.u.ry,model.u.rz))
    row['r_B_final']=tuple(float(v.exp() if model.proc.log_scales else v) for v in (model.proc.rx,model.proc.ry,model.proc.rz))
    row['r_p_final']=tuple(float(v.exp() if model.p.log_scales else v) for v in (model.p.rx,model.p.ry,model.p.rz))
    row.update(adapt_history=adapt_history,best_ad_iteration=best[2] if best else 0,
               ad_ridge_lambda=adapt_ridge,final_ridge_lambda=0.,
               adaptive_interior_count=len(xi),adaptive_boundary_count=len(xb),
               adaptive_coefficient_mode='refit_each_state',
               adaptive_objective='weighted full residual sum + ridge coefficient norm')
    return row,model


def main(force_example=False, force_table=False):
    from experiments.run_common import run_cli
    if force_example and force_table:
        raise ValueError('example and table modes are mutually exclusive')
    import sys
    argv = list(sys.argv[1:])
    table = force_table or ('--table' in argv and not force_example)
    if '--table' in argv:
        argv.remove('--table')
    run_cli('mhd_shell', 'table' if table else 'example', argv)


if __name__ == '__main__':
    main()
