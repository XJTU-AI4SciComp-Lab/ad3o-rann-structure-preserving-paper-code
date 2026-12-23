"""Three-dimensional tanh field jets, reused by direct/curl magnetic lifting.

Field index convention: field[n,m,i], jac[n,m,i,k]=d_k field_i.
No manufactured-solution information is used in the basis.
"""
import torch


JET_KEYS = {
    'full': ('v','jac','lap','curl','gcurl','div','da'),
    'pde': ('v','lap','div','da'),
    'trace': ('v','curl'),
    'value': ('v',),
}


def field_jet(core, x, form='curl', q_order=0, mode='full'):
    """Compute only the spatial derivatives needed by the requested operation."""
    if form not in ('curl','direct'):raise ValueError(form)
    keys=JET_KEYS[mode]
    if not core.m:
        shapes={'jac':(3,3),'gcurl':(3,3),'div':()}
        return {key:x.new_zeros((len(x),0)+shapes.get(key,(3,))) for key in keys}
    order={'full':3,'pde':3,'trace':2,'value':1}[mode] if form=='curl' else {'full':2,'pde':2,'trace':1,'value':0}[mode]
    derivatives=core.scalar_derivatives(x,order)
    f=derivatives[0]
    if order>=1:d=derivatives[1]
    if order>=2:dd=derivatives[2]
    if order>=3:ddd=derivatives[3]
    if q_order:
        envelope=core._q_derivatives(x,q_order,order)
        q=envelope[0]
        if order>=1:q1=envelope[1]
        if order>=2:q2=envelope[2]
        if order>=3:
            q3=envelope[3]
            ddd = (q[:,None,None,None,None]*ddd + q3[:,None]*f[:,:,None,None,None]
               + q2[:,None,:,:,None]*d[:,:,None,None,:]
               + q2[:,None,:,None,:]*d[:,:,None,:,None]
               + q2[:,None,None,:,:]*d[:,:,:,None,None]
               + q1[:,None,:,None,None]*dd[:,:,None,:,:]
               + q1[:,None,None,:,None]*dd[:,:,:,None,:]
               + q1[:,None,None,None,:]*dd[:,:,:,:,None])
        if order>=2:
            dd = (q[:,None,None,None]*dd + q2[:,None]*f[:,:,None,None]
              + q1[:,None,:,None]*d[:,:,None,:]
              + q1[:,None,None,:]*d[:,:,:,None])
        if order>=1:d = q[:,None,None]*d + q1[:,None,:]*f[:,:,None]
        f = q[:,None]*f
    eps = core.eps
    if form == 'curl':
        v = torch.einsum('ija,nmj,ma->nmi',eps,d,core.V0)
        if mode=='value':return dict(v=v)
        jac = torch.einsum('ija,nmjk,ma->nmik',eps,dd,core.V0)
        if mode=='trace':return dict(v=v,curl=torch.einsum('ijk,nmkj->nmi',eps,jac))
        # Contract the scalar third derivative before forming vector columns.
        # PDE assembly does not need a full vector Hessian or grad(curl).
        lap = torch.einsum('ija,nmj,ma->nmi',eps,ddd.diagonal(dim1=-2,dim2=-1).sum(-1),core.V0)
        if mode=='full':
            hess = torch.einsum('ija,nmjkl,ma->nmikl',eps,ddd,core.V0)
            gcurl = torch.einsum('ijk,nmkjl->nmil',eps,hess)
    elif form == 'direct':
        eye = torch.eye(3,device=x.device,dtype=x.dtype)
        v = torch.einsum('nm,ai->nami',f,eye).flatten(1,2)
        if mode=='value':return dict(v=v)
        jac = torch.einsum('nmk,ai->namik',d,eye).flatten(1,2)
        if mode=='trace':return dict(v=v,curl=torch.einsum('ijk,nmkj->nmi',eps,jac))
        lap = torch.einsum('nm,ai->nami',dd.diagonal(dim1=-2,dim2=-1).sum(-1),eye).flatten(1,2)
        if mode=='full':
            hess = torch.einsum('nmkl,ai->namikl',dd,eye).flatten(1,2)
            gcurl = torch.einsum('ijk,nmkjl->nmil',eps,hess)
    result=dict(v=v,lap=lap,div=jac.diagonal(dim1=-2,dim2=-1).sum(-1),
                da=jac@x.new_tensor(core.case.direction))
    if mode=='full':result.update(jac=jac,curl=torch.einsum('ijk,nmkj->nmi',eps,jac),gcurl=gcurl)
    return result


def harmonic_jet(case,x):
    """Exact h and its Cartesian derivatives, without spatial autodiff."""
    xx, yy = x[:, 0], x[:, 1]
    r2 = xx.square() + yy.square(); r4 = r2.square()
    z = torch.zeros_like(xx)
    v = torch.stack((-yy/r2, xx/r2, z), 1)[:, None, :]
    jac = torch.zeros((len(x), 1, 3, 3), device=x.device, dtype=x.dtype)
    jac[:, 0, 0, 0] = 2*xx*yy/r4
    jac[:, 0, 0, 1] = (-r2+2*yy.square())/r4
    jac[:, 0, 1, 0] = (r2-2*xx.square())/r4
    jac[:, 0, 1, 1] = -2*xx*yy/r4
    return dict(v=v,jac=jac,lap=torch.zeros_like(v),curl=torch.zeros_like(v),
                gcurl=torch.zeros_like(jac),div=torch.zeros_like(v[:,:,0]),
                da=case.harmonic_directional(x)[:,None,:])


def mix(jet,c):
    """Apply a coefficient matrix [input features, output features]."""
    return {k:torch.einsum('nm...,mo->no...',v,c) for k,v in jet.items()}


def flatten_columns(v):
    return v.movedim(1,-1).reshape(-1,v.shape[1])


def norm_rows(jet,weights):
    """Quadrature norm ||B||_H1^2 + ||curl B||_H1^2 (trace bounded)."""
    rows=[]
    for key in ('v','jac','curl','gcurl'):
        v=jet[key]
        weighted=v*weights.sqrt().reshape((-1,)+(1,)*(v.ndim-1))
        rows.append(flatten_columns(weighted))
    return torch.cat(rows)
