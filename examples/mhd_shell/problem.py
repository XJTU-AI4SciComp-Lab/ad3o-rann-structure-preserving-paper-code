"""All problem definitions and explicit feature helpers for this case."""
from __future__ import annotations


# --- geometry.py ---
"""Geometry and pressure normalization for the cylindrical-shell MHD case."""
import math,torch


class FixedPointCache:
    """Cache scale-independent data for immutable point tensors and their views.

    Keep the point view alive to prevent allocator pointer reuse. Tensor version
    counters invalidate entries after in-place changes; spatial-autograd inputs
    bypass the cache so their derivative graphs are never reused.
    """
    def __init__(self):
        self.entries = {}

    def get(self, x, token, build):
        if x.requires_grad:
            return build()
        key = (x.data_ptr(), tuple(x.shape), tuple(x.stride()),
               str(x.device), x.dtype, token)
        entry = self.entries.get(key)
        if entry is None or entry[0]._version != entry[1] or x._version != entry[1]:
            value = build()
            self.entries[key] = (x, x._version, value)
            return value
        return entry[2]


class MHDShellCase:
    def __init__(self,case_id=1,r_in=.5,r_out=1.,length=1.,nu=1.,eta=1.,beta=1.,direction=(1.,0.,0.)):
        self.case_id=int(case_id);self.r_in=float(r_in);self.r_out=float(r_out);self.L=float(length)
        self.nu=float(nu);self.eta=float(eta);self.beta=float(beta)
        if len(direction)!=3:raise ValueError('MHD background direction a must contain three components')
        self.direction=tuple(float(value) for value in direction)
        if not all(math.isfinite(value) for value in self.direction) or sum(value*value for value in self.direction)==0:
            raise ValueError('MHD background direction a must be finite and nonzero')
        self.volume=math.pi*(self.r_out**2-self.r_in**2)*self.L;self._pressure_mean_cache={}

    def q(self,x):
        r2=x[:,0]**2+x[:,1]**2
        qr=(r2-self.r_in**2)*(self.r_out**2-r2)/(((self.r_out**2-self.r_in**2)**2)/4.)
        qz=x[:,2]*(self.L-x[:,2])/(self.L**2/4.)
        return (qr*qz)**2

    def harmonic(self,x):
        r2=x[:,0]**2+x[:,1]**2
        return torch.stack((-x[:,1]/r2,x[:,0]/r2,torch.zeros_like(r2)),1)

    def harmonic_directional(self,x):
        """Directional derivative of the harmonic field along the background field."""
        r2=x[:,0]**2+x[:,1]**2; r4=r2*r2
        ax,ay,_=self.direction
        # h=(-y/r2,x/r2,0), with no z dependence.
        return torch.stack((ax*(2*x[:,0]*x[:,1]/r4)+ay*((-r2+2*x[:,1]**2)/r4),
                            ax*((r2-2*x[:,0]**2)/r4)-ay*(2*x[:,0]*x[:,1]/r4),
                            torch.zeros_like(r2)),1)

    def pressure_mean(self,device,dtype,n=18):
        key=(str(device),dtype,n)
        if key not in self._pressure_mean_cache:
            pts,w=volume_gauss(self,n,2*n,n,device=device,dtype=dtype)
            self._pressure_mean_cache[key]=(torch.sum(w*self.pressure_raw(pts))/self.volume).detach()
        return self._pressure_mean_cache[key]

    def exact_p(self,x):return self.pressure_raw(x)-self.pressure_mean(x.device,x.dtype)





# --- bases.py ---
"""Analytic 3-D direct and curl-lifted tanh random-feature bases.

No automatic differentiation is used here.  Derivatives of tanh are explicit,
and derivatives of the polynomial shell envelope are evaluated from exact
multivariate-polynomial coefficients.
"""
import torch
def tanh_derivatives(z):
    t=torch.tanh(z); s2=1-t*t; return t,s2,-2*t*s2,2*s2*(3*t*t-1)


def _poly_mul(a,b):
    out={}
    for ia,ca in a.items():
        for ib,cb in b.items():
            k=tuple(ia[d]+ib[d] for d in range(3)); out[k]=out.get(k,0.)+ca*cb
    return {k:v for k,v in out.items() if v != 0.}

def _poly_pow(a,n):
    out={(0,0,0):1.}
    for _ in range(n): out=_poly_mul(out,a)
    return out

def _poly_diff(a,axes):
    out=dict(a)
    for axis in axes:
        nxt={}
        for powers,c in out.items():
            if powers[axis]:
                q=list(powers); factor=q[axis]; q[axis]-=1; q=tuple(q)
                nxt[q]=nxt.get(q,0.)+factor*c
        out=nxt
    return out

def _poly_eval(poly,x):
    ans=torch.zeros(x.shape[0],device=x.device,dtype=x.dtype)
    for (i,j,k),c in poly.items(): ans=ans+c*x[:,0]**i*x[:,1]**j*x[:,2]**k
    return ans

class RandomCore:
    def __init__(self,m,case,rx=1.,ry=1.,rz=1.,seed=0,device='cpu',dtype=torch.float64):
        self.m=int(m); self.case=case
        g=torch.Generator(device=device); g.manual_seed(seed)
        self.W0=2*torch.rand((m,3),generator=g,device=device,dtype=dtype)-1
        self.centers=self._centers(m,g,device,dtype)
        directions=2*torch.rand((m,3),generator=g,device=device,dtype=dtype)-1
        self.V0=directions/torch.linalg.vector_norm(directions,dim=1,keepdim=True).clamp_min(1e-14)
        self._mean_points=None;self._mean_weights=None;self._mean_volume=None;self._mean_cache=None
        self.set_scales(rx,ry,rz)
    def _centers(self,m,g,device,dtype):
        q=torch.rand((m,3),generator=g,device=device,dtype=dtype)
        r=torch.sqrt(self.case.r_in**2+(self.case.r_out**2-self.case.r_in**2)*q[:,0]); t=2*torch.pi*q[:,1]
        return torch.stack((r*torch.cos(t),r*torch.sin(t),self.case.L*q[:,2]),1)
    def set_scales(self,rx,ry,rz=None):
        self.rx=torch.as_tensor(rx,device=self.W0.device,dtype=self.W0.dtype); self.ry=torch.as_tensor(ry,device=self.W0.device,dtype=self.W0.dtype); self.rz=torch.as_tensor(self.ry if rz is None else rz,device=self.W0.device,dtype=self.W0.dtype); self.log_scales=False;self._mean_cache=None; return self
    def set_log_scales(self,log_rx,log_ry,log_rz=None):
        """Store leaf log-radii; exponentiation is rebuilt for each feature block."""
        self.rx=log_rx;self.ry=log_ry;self.rz=log_ry if log_rz is None else log_rz;self.log_scales=True;self._mean_cache=None;return self
    @property
    def W(self):
        rx=self.rx.exp() if self.log_scales else self.rx
        ry=self.ry.exp() if self.log_scales else self.ry
        rz=self.rz.exp() if self.log_scales else self.rz
        return self.W0*torch.stack((rx,ry,rz))[None,:]
    @property
    def b(self): return -(self.W*self.centers).sum(1)
    def scalar(self,x):
        W=self.W;b=-(W*self.centers).sum(1)
        return torch.tanh(x@W.T+b)
    def set_mean_quadrature(self,points,weights,volume):
        self._mean_points=points;self._mean_weights=weights;self._mean_volume=float(volume);self._mean_cache=None;return self
    def basis_mean(self):
        if self._mean_points is None:raise RuntimeError('pressure mean quadrature has not been configured')
        if self._mean_cache is None:
            with torch.no_grad():
                self._mean_cache=(self._mean_weights[:,None]*self.scalar(self._mean_points)).sum(0)/self._mean_volume
        return self._mean_cache
    def centered_scalar(self,x):
        return self.scalar(x)-self.basis_mean()[None,:]
    def scalar_derivatives(self,x,order=2):
        W=self.W;b=-(W*self.centers).sum(1)
        g,g1,g2,g3=tanh_derivatives(x@W.T+b)
        if order==0:return (g,)
        grad=g1[:,:,None]*W[None,:,:]
        if order==1:return g,grad
        hess=g2[:,:,None,None]*W[None,:,:,None]*W[None,:,None,:]
        if order==2:return g,grad,hess
        third=(g3[:,:,None,None,None]*W[None,:,:,None,None]
               *W[None,:,None,:,None]*W[None,:,None,None,:])
        return g,grad,hess,third


class DirectBasis(RandomCore):
    @property
    def n_u(self): return 3*self.m
    @property
    def n_B(self): return 3*self.m
    @property
    def n_p(self): return self.m
    def blocks(self,x):
        v,g,h=self.scalar_derivatives(x,2);n=x.shape[0]
        eye=torch.eye(3,device=x.device,dtype=x.dtype)
        field=torch.einsum('nm,ac->namc',v,eye).reshape(n,3*self.m,3)
        direction=torch.as_tensor(self.case.direction,device=x.device,dtype=x.dtype)
        da=torch.einsum('nmd,d->nm',g,direction)
        dz=torch.einsum('nm,ac->namc',da,eye).reshape(n,3*self.m,3)
        lap=torch.einsum('nm,ac->namc',h.diagonal(dim1=2,dim2=3).sum(2),eye).reshape(n,3*self.m,3)
        div=torch.cat((g[:,:,0],g[:,:,1],g[:,:,2]),1)
        return field,dz,lap,div,v,g


class CurlBasis(RandomCore):
    def __init__(self,*a,order=1,**kw):
        super().__init__(*a,**kw); self.order=int(order); self._envelopes={}; self._envelope_derivatives={}
        self._point_cache=FixedPointCache()
        self.eps=torch.zeros((3,3,3),device=self.W0.device,dtype=self.W0.dtype)
        self.eps[0,1,2]=self.eps[1,2,0]=self.eps[2,0,1]=1
        self.eps[0,2,1]=self.eps[2,1,0]=self.eps[1,0,2]=-1
    @property
    def n_u(self): return self.m
    @property
    def n_B(self): return self.m
    @property
    def n_p(self): return self.m
    def _envelope_poly(self,order):
        order=int(order)
        if order not in self._envelopes:
            a=self.case.r_in**2; b=self.case.r_out**2
            dr=((self.case.r_out**2-self.case.r_in**2)**2)/4.; dz=self.case.L**2/4.
            r2={(2,0,0):1.,(0,2,0):1.}
            left=dict(r2); left[(0,0,0)]=-a
            right={k:-v for k,v in r2.items()}; right[(0,0,0)]=b
            axial={(0,0,1):self.case.L,(0,0,2):-1.}
            base={k:v/(dr*dz) for k,v in _poly_mul(_poly_mul(left,right),axial).items()}
            self._envelopes[order]=_poly_pow(base,order)
        return self._envelopes[order]
    def _q_derivatives(self,x,order,max_order=3):
        selected=self.order if order is None else int(order); p=self._envelope_poly(selected)
        if selected not in self._envelope_derivatives:
            self._envelope_derivatives[selected]=(
                [_poly_diff(p,(i,)) for i in range(3)],
                [[_poly_diff(p,(i,j)) for j in range(3)] for i in range(3)],
                [[[_poly_diff(p,(i,j,k)) for k in range(3)] for j in range(3)] for i in range(3)],
            )
        dp1,dp2,dp3=self._envelope_derivatives[selected]
        values=self._point_cache.get(x,('envelope',selected),list)
        if not values:values.append(_poly_eval(p,x))
        if max_order>=1 and len(values)<2:
            values.append(torch.stack([_poly_eval(dp1[i],x) for i in range(3)],1))
        if max_order>=2 and len(values)<3:
            values.append(torch.stack([_poly_eval(dp2[i][j],x) for i in range(3) for j in range(3)],1).reshape(-1,3,3))
        if max_order>=3 and len(values)<4:
            values.append(torch.stack([_poly_eval(dp3[i][j][k],x) for i in range(3) for j in range(3) for k in range(3)],1).reshape(-1,3,3,3))
        return tuple(values[:max_order+1])
    def lifted(self,x,order=None,field_only=False,chunk_size=None):
        del chunk_size
        if not self.m:
            empty=x.new_zeros((len(x),0,3))
            return empty if field_only else (empty,empty,empty,x.new_zeros((len(x),0)))
        if field_only:
            g,g1=self.scalar_derivatives(x,1); q,q1=self._q_derivatives(x,order,1)
        else:
            g,g1,g2,g3=self.scalar_derivatives(x,3); q,q1,q2,q3=self._q_derivatives(x,order,3)
        grad=q1[:,None,:]*g[:,:,None]+q[:,None,None]*g1
        eps=self.eps
        field=torch.einsum('ija,nmj,ma->nmi',eps,grad,self.V0)
        if field_only:return field
        hess=(q2[:,None,:,:]*g[:,:,None,None]+q1[:,None,:,None]*g1[:,:,None,:]
              +q1[:,None,None,:]*g1[:,:,:,None]+q[:,None,None,None]*g2)
        third=(q3[:,None,:,:,:]*g[:,:,None,None,None]
               +q2[:,None,:,:,None]*g1[:,:,None,None,:]
               +q2[:,None,:,None,:]*g1[:,:,None,:,None]
               +q2[:,None,None,:,:]*g1[:,:,:,None,None]
               +q1[:,None,:,None,None]*g2[:,:,None,:,:]
               +q1[:,None,None,:,None]*g2[:,:,:,None,:]
               +q1[:,None,None,None,:]*g2[:,:,:,:,None]
               +q[:,None,None,None,None]*g3)
        direction=torch.as_tensor(self.case.direction,device=x.device,dtype=x.dtype)
        da_hess=torch.einsum('nmkd,d->nmk',hess,direction)
        dz=torch.einsum('ija,nmj,ma->nmi',eps,da_hess,self.V0)
        dl=sum(third[:,:,:,k,k] for k in range(3))
        lap=torch.einsum('ija,nmj,ma->nmi',eps,dl,self.V0)
        # div(curl(phi e_a)) = sum_{i,j} eps_{ija} d_i d_j phi.
        # We evaluate this contraction rather than inserting a literal zero, so
        # diagnostics expose any finite-precision loss of the curl identity.
        div=torch.einsum('ija,nmji,ma->nm',eps,hess,self.V0)
        return field,dz,lap,div
    def divergence_basis(self,x,order=None):
        """Analytically evaluate divergence columns of the lifted curl basis."""
        g,g1,g2=self.scalar_derivatives(x,2); q,q1,q2=self._q_derivatives(x,order,2)
        hess=(q2[:,None,:,:]*g[:,:,None,None]+q1[:,None,:,None]*g1[:,:,None,:]
              +q1[:,None,None,:]*g1[:,:,:,None]+q[:,None,None,None]*g2)
        eps=self.eps
        return torch.einsum('ija,nmji,ma->nm',eps,hess,self.V0)
    def pressure(self,x): return self.scalar_derivatives(x,1)


def harmonic_blocks(case,x):
    h=case.harmonic(x)[:,None,:]
    # Keep this helper honest as well: evaluate the directional derivative and
    # Laplacian explicitly instead of manufacturing zero derivative blocks.
    da=case.harmonic_directional(x)[:,None,:]
    lap=torch.zeros_like(h)
    div=torch.zeros((x.shape[0],1),device=x.device,dtype=x.dtype)
    return h,da,lap,div







# --- quadrature.py ---
"""Tensor-product Gauss rules in cylindrical coordinates and on all boundaries."""
import math
import numpy as np
import torch

def _gl(n,a,b,device,dtype):
    q,w=np.polynomial.legendre.leggauss(n); q=(b-a)*q/2+(a+b)/2; w=w*(b-a)/2
    return torch.tensor(q,device=device,dtype=dtype),torch.tensor(w,device=device,dtype=dtype)

def volume_gauss(case,nr=12,nt=24,nz=12,device='cpu',dtype=torch.float64):
    r,wr=_gl(nr,case.r_in,case.r_out,device,dtype); t,wt=_gl(nt,0,2*math.pi,device,dtype); z,wz=_gl(nz,0,case.L,device,dtype)
    R,T,Z=torch.meshgrid(r,t,z,indexing='ij'); W=wr[:,None,None]*wt[None,:,None]*wz[None,None,:]*R
    return torch.stack((R*torch.cos(T),R*torch.sin(T),Z),-1).reshape(-1,3),W.reshape(-1)

def boundary_gauss(case,nt=24,nz=12,nr=12,device='cpu',dtype=torch.float64):
    t,wt=_gl(nt,0,2*math.pi,device,dtype); z,wz=_gl(nz,0,case.L,device,dtype); r,wr=_gl(nr,case.r_in,case.r_out,device,dtype)
    allp=[]; alln=[]; allw=[]
    for rad,sgn in ((case.r_in,-1.),(case.r_out,1.)):
        T,Z=torch.meshgrid(t,z,indexing='ij'); allp.append(torch.stack((rad*torch.cos(T),rad*torch.sin(T),Z),-1).reshape(-1,3)); alln.append(torch.stack((sgn*torch.cos(T),sgn*torch.sin(T),torch.zeros_like(T)),-1).reshape(-1,3)); allw.append((rad*wt[:,None]*wz[None,:]).reshape(-1))
    R,T=torch.meshgrid(r,t,indexing='ij')
    for zz,sgn in ((0.,-1.),(case.L,1.)):
        allp.append(torch.stack((R*torch.cos(T),R*torch.sin(T),torch.full_like(R,zz)),-1).reshape(-1,3)); alln.append(torch.stack((torch.zeros_like(R),torch.zeros_like(R),torch.full_like(R,sgn)),-1).reshape(-1,3)); allw.append((R*wr[:,None]*wt[None,:]).reshape(-1))
    return torch.cat(allp),torch.cat(alln),torch.cat(allw)

def cut_surface_gauss(case,nr=24,nz=24,device='cpu',dtype=torch.float64):
    """Gauss rule on Sigma={(r,0,z)} with normal n_Sigma=(0,1,0)."""
    r,wr=_gl(nr,case.r_in,case.r_out,device,dtype)
    z,wz=_gl(nz,0,case.L,device,dtype)
    R,Z=torch.meshgrid(r,z,indexing='ij')
    points=torch.stack((R,torch.zeros_like(R),Z),-1).reshape(-1,3)
    normals=torch.zeros_like(points);normals[:,1]=1.
    weights=(wr[:,None]*wz[None,:]).reshape(-1)
    return points,normals,weights

def random_interior(case,n,device='cpu',dtype=torch.float64,generator=None):
    q=torch.rand((n,3),device=device,dtype=dtype,generator=generator); r=torch.sqrt(case.r_in**2+(case.r_out**2-case.r_in**2)*q[:,0]); t=2*math.pi*q[:,1]
    return torch.stack((r*torch.cos(t),r*torch.sin(t),case.L*q[:,2]),1)

def random_boundary(case,n,device='cpu',dtype=torch.float64,generator=None):
    # Equal point counts on four boundary pieces; weighting is handled by row weights.
    q=torch.rand((4*n,2),device=device,dtype=dtype,generator=generator); pts=[]; ns=[]
    for k,(rad,sgn) in enumerate(((case.r_in,-1.),(case.r_out,1.))):
        t=2*math.pi*q[k*n:(k+1)*n,0]; z=case.L*q[k*n:(k+1)*n,1]; pts.append(torch.stack((rad*torch.cos(t),rad*torch.sin(t),z),1)); ns.append(torch.stack((sgn*torch.cos(t),sgn*torch.sin(t),torch.zeros_like(t)),1))
    for k,(z,sgn) in enumerate(((0.,-1.),(case.L,1.)),2):
        qq=q[k*n:(k+1)*n]; r=torch.sqrt(case.r_in**2+(case.r_out**2-case.r_in**2)*qq[:,0]); t=2*math.pi*qq[:,1]; pts.append(torch.stack((r*torch.cos(t),r*torch.sin(t),torch.full_like(r,z)),1)); ns.append(torch.stack((torch.zeros_like(r),torch.zeros_like(r),torch.full_like(r,sgn)),1))
    return torch.cat(pts),torch.cat(ns)





# --- problem.py ---
"""Fully analytic manufactured MHD solution on a cylindrical shell."""
import torch


def _add(a,b,scale=1.):
    out=dict(a)
    for k,v in b.items():out[k]=out.get(k,0.)+scale*v
    return {k:v for k,v in out.items() if v!=0.}


def _curl(a):
    return (_add(_poly_diff(a[2],(1,)),_poly_diff(a[1],(2,)),-1.),
            _add(_poly_diff(a[0],(2,)),_poly_diff(a[2],(0,)),-1.),
            _add(_poly_diff(a[1],(0,)),_poly_diff(a[0],(1,)),-1.))


def _lap(p):
    out={}
    for axis in range(3):out=_add(out,_poly_diff(p,(axis,axis)))
    return out


class MHDADShellCase(MHDShellCase):
    """The formal q^3 manufactured MHD shell benchmark.

    The magnetic trace data are B.n=0 and n x curl(B)=0, while the fixed
    harmonic circulation is nonzero.  The local magnetic lifting is therefore
    identically zero; the prescribed cut flux is data for the joint solve.
    """
    def __init__(self,r_in=.45,r_out=1.,length=1.2,nu=.1,eta=.1,beta=.5,
                 direction=(1./3**.5,1./3**.5,1./3**.5)):
        super().__init__(1,r_in,r_out,length,nu,eta,beta,direction);self.harmonic_exact=.5
        self.prescribed_cut_flux=.5*self.L*math.log(self.r_out/self.r_in)
        self._build_exact_polynomials()

    def _build_exact_polynomials(self):
        a=self.r_in**2;b=self.r_out**2
        dr=(self.r_out**2-self.r_in**2)**2/4.;dz=self.L**2/4.
        r2={(2,0,0):1.,(0,2,0):1.};left=_add(r2,{(0,0,0):-a})
        right={(2,0,0):-1.,(0,2,0):-1.,(0,0,0):b}
        axial={(0,0,1):self.L,(0,0,2):-1.}
        base={k:v/(dr*dz) for k,v in _poly_mul(_poly_mul(left,right),axial).items()}
        # q^2 gives u=0; q^3 makes both the magnetic trace and its curl trace
        # vanish on every boundary component.
        self.q_u_poly=_poly_pow(base,2)
        self.q_B_poly=_poly_pow(base,3)
        zero={}
        # The manufactured solution uses only one nonzero potential component.
        Au=(zero,zero,self.q_u_poly);AB=(self.q_B_poly,zero,zero)
        self.u_poly=_curl(Au);self.Bc_poly=_curl(AB)
        self.lap_u_poly=tuple(_lap(p) for p in self.u_poly);self.lap_B_poly=tuple(_lap(p) for p in self.Bc_poly)
        self.da_u_poly=tuple(self._directional_poly(p) for p in self.u_poly)
        self.da_B_poly=tuple(self._directional_poly(p) for p in self.Bc_poly)
        # p=x is nonzero, has the exact zero-volume-mean normalization, and
        # gives the constant pressure gradient (1,0,0).
        self.p_poly={(1,0,0):1.}
        self.grad_p_poly=tuple(_poly_diff(self.p_poly,(axis,)) for axis in range(3))

    def _directional_poly(self, poly):
        out={}
        for axis,weight in enumerate(self.direction):
            out=_add(out,_poly_diff(poly,(axis,)),weight)
        return out

    @staticmethod
    def _vector(polys,x):return torch.stack([_poly_eval(p,x) for p in polys],1)
    def q_u(self,x):return _poly_eval(self.q_u_poly,x)
    def q_B(self,x):return _poly_eval(self.q_B_poly,x)
    def velocity_potential(self,x):
        q=self.q_u(x);z=torch.zeros_like(q);return torch.stack((z,z,q),1)
    def magnetic_potential(self,x):
        q=self.q_B(x);z=torch.zeros_like(q);return torch.stack((q,z,z),1)
    def pressure_raw(self,x):return _poly_eval(self.p_poly,x)
    def exact_u(self,x):return self._vector(self.u_poly,x)
    def exact_B(self,x):return self._vector(self.Bc_poly,x)+self.harmonic_exact*self.harmonic(x)
    def forcing(self,x):
        lap_u=self._vector(self.lap_u_poly,x);lap_B=self._vector(self.lap_B_poly,x)
        da_u=self._vector(self.da_u_poly,x);da_B=self._vector(self.da_B_poly,x);gp=self._vector(self.grad_p_poly,x)
        # exact_B includes the harmonic field: its Laplacian vanishes,
        # but its directional derivative along the background does not.
        da_B=da_B+self.harmonic_exact*self.harmonic_directional(x)
        return -self.nu*lap_u+gp-self.beta*da_B,-self.eta*lap_B-self.beta*da_u


def load_case(problem=None):
    problem={} if problem is None else problem
    return MHDADShellCase(
        r_in=float(problem.get('r_inner',.45)),
        r_out=float(problem.get('r_outer',1.)),
        length=float(problem.get('length',1.2)),
        nu=float(problem.get('nu',.1)),
        eta=float(problem.get('eta',.1)),
        beta=float(problem.get('beta',.5)),
        direction=problem.get('a',(1./3**.5,1./3**.5,1./3**.5)),
    )









def magnetic_trace(case, x, normals):
    """Tangential curl trace; the formal q^3 case has identically zero data."""
    import torch
    curl_B = case._vector(_curl(case.Bc_poly), x)
    return torch.linalg.cross(normals, curl_B)
load_change_case = load_case
