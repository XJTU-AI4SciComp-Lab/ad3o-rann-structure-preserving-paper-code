"""Three-dimensional tanh field jets, reused by direct/curl magnetic lifting.

Field index convention: field[n,m,i], jac[n,m,i,k]=d_k field_i.
No manufactured-solution information is used in the basis.
"""
import torch


def field_jet(core, x, form='curl', q_order=0):
    f, d, dd, ddd = core.scalar_derivatives(x, 3)
    if q_order:
        q, q1, q2, q3 = core._q_derivatives(x, q_order, 3)
        ddd = (q[:,None,None,None,None]*ddd + q3[:,None]*f[:,:,None,None,None]
               + q2[:,None,:,:,None]*d[:,:,None,None,:]
               + q2[:,None,:,None,:]*d[:,:,None,:,None]
               + q2[:,None,None,:,:]*d[:,:,:,None,None]
               + q1[:,None,:,None,None]*dd[:,:,None,:,:]
               + q1[:,None,None,:,None]*dd[:,:,:,None,:]
               + q1[:,None,None,None,:]*dd[:,:,:,:,None])
        dd = (q[:,None,None,None]*dd + q2[:,None]*f[:,:,None,None]
              + q1[:,None,:,None]*d[:,:,None,:]
              + q1[:,None,None,:]*d[:,:,:,None])
        d = q[:,None,None]*d + q1[:,None,:]*f[:,:,None]
        f = q[:,None]*f
    eps = core.eps
    if form == 'curl':
        v = torch.einsum('ija,nmj,ma->nmi',eps,d,core.V0)
        jac = torch.einsum('ija,nmjk,ma->nmik',eps,dd,core.V0)
        hess = torch.einsum('ija,nmjkl,ma->nmikl',eps,ddd,core.V0)
        lap = hess.diagonal(dim1=-2,dim2=-1).sum(-1)
        gcurl = torch.einsum('ijk,nmkjl->nmil',eps,hess)
    elif form == 'direct':
        eye = torch.eye(3,device=x.device,dtype=x.dtype)
        v = torch.einsum('nm,ai->nami',f,eye).flatten(1,2)
        jac = torch.einsum('nmk,ai->namik',d,eye).flatten(1,2)
        hess = torch.einsum('nmkl,ai->namikl',dd,eye).flatten(1,2)
        lap = hess.diagonal(dim1=-2,dim2=-1).sum(-1)
        gcurl = torch.einsum('ijk,nmkjl->nmil',eps,hess)
    else:
        raise ValueError(form)
    return dict(v=v, jac=jac, lap=lap,
                curl=torch.einsum('ijk,nmkj->nmi',eps,jac), gcurl=gcurl,
                div=jac.diagonal(dim1=-2,dim2=-1).sum(-1),
                da=jac@x.new_tensor(core.case.direction))


def harmonic_jet(case,x):
    """Exact h=(-y/r^2,x/r^2,0), including derivatives for norm and PDE."""
    from torch.func import jacrev, vmap
    def one(z):
        r2=z[0]**2+z[1]**2
        return torch.stack((-z[1]/r2,z[0]/r2,0*z[2]))
    v=case.harmonic(x)[:,None,:]
    jac=vmap(jacrev(one))(x)[:,None,:,:]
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
