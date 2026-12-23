"""All problem definitions and explicit feature helpers for this case."""
from __future__ import annotations
import time
from collocation import synchronize
from reporting import coefficient_count, VERSION


# --- geometry.py ---
"""Annulus geometry, Monte Carlo sampling, boundary quadrature, and plotting grid."""
from dataclasses import dataclass
import math
import numpy as np
import torch


@dataclass(frozen=True)
class AnnulusGeometry:
    r_inner: float = 0.5
    r_outer: float = 1.0

    def sample_feature_centers(self, rng, width):
        radius = np.sqrt(self.r_inner**2 + (self.r_outer**2 - self.r_inner**2) * rng.random(width))
        angle = 2 * math.pi * rng.random(width)
        return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))

    @property
    def area(self):
        return math.pi * (self.r_outer**2 - self.r_inner**2)

    def contains(self, x, strict=True):
        r2 = torch.sum(x * x, dim=1)
        a2, b2 = self.r_inner**2, self.r_outer**2
        return ((r2 > a2) & (r2 < b2)) if strict else ((r2 >= a2) & (r2 <= b2))

    def q(self, x):
        r2 = torch.sum(x * x, dim=1)
        return (r2 - self.r_inner**2) * (self.r_outer**2 - r2)

    @property
    def qmax(self):
        return (self.r_outer**2 - self.r_inner**2)**2 / 4.0

    def Q(self, x, order=1):
        return (self.q(x) / self.qmax) ** order


@dataclass
class BoundaryCloud:
    points: torch.Tensor
    normals: torch.Tensor
    tangents_ccw: torch.Tensor
    weights: torch.Tensor
    component_ids: torch.Tensor  # 0=outer, 1=inner


def _gen(device, seed):
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(int(seed))
    return g


def sample_interior(n, g, seed=1, device='cpu', dtype=torch.float64):
    gen = _gen(device, seed)
    u = torch.rand(n, generator=gen, device=device, dtype=dtype)
    t = 2 * math.pi * torch.rand(n, generator=gen, device=device, dtype=dtype)
    r = torch.sqrt(g.r_inner**2 + (g.r_outer**2 - g.r_inner**2) * u)
    return torch.stack((r * torch.cos(t), r * torch.sin(t)), 1)


def sample_polar_grid(n_radial, n_angular, g, device='cpu', dtype=torch.float64):
    """Interior polar collocation grid, matching the reference annulus example."""
    r = torch.linspace(g.r_inner + 1e-8, g.r_outer - 1e-8, n_radial,
                       device=device, dtype=dtype)
    t = 2 * math.pi * torch.arange(n_angular, device=device, dtype=dtype) / n_angular
    rr, tt = torch.meshgrid(r, t, indexing='ij')
    return torch.stack((rr.flatten() * torch.cos(tt.flatten()),
                        rr.flatten() * torch.sin(tt.flatten())), 1)


def sample_boundary(n_outer, n_inner, g, seed=1, device='cpu', dtype=torch.float64):
    # Deterministic equally spaced circle rules; seed retained for interface symmetry.
    del seed
    blocks = []
    for cid, (r, n) in enumerate(((g.r_outer, n_outer), (g.r_inner, n_inner))):
        t = 2 * math.pi * torch.arange(n, device=device, dtype=dtype) / n
        radial = torch.stack((torch.cos(t), torch.sin(t)), 1)
        p = r * radial
        normal = radial if cid == 0 else -radial
        tangent = torch.stack((-torch.sin(t), torch.cos(t)), 1)
        w = torch.full((n,), 2 * math.pi * r / n, device=device, dtype=dtype)
        ids = torch.full((n,), cid, device=device, dtype=torch.long)
        blocks.append((p, normal, tangent, w, ids))
    return BoundaryCloud(*(torch.cat([b[i] for b in blocks], 0) for i in range(5)))


def make_cloud(ni, no, nh, g, seed=1, device='cpu', dtype=torch.float64):
    return sample_interior(ni, g, seed, device, dtype), sample_boundary(no, nh, g, seed + 1, device, dtype)


def sample_mc(n, g, seed=9, device='cpu', dtype=torch.float64):
    x = sample_interior(n, g, seed, device, dtype)
    return x, torch.full((n,), g.area / n, device=device, dtype=dtype)


def plot_grid(n, g, device='cpu', dtype=torch.float64):
    xs = torch.linspace(-g.r_outer, g.r_outer, n, device=device, dtype=dtype)
    ys = torch.linspace(-g.r_outer, g.r_outer, n, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(xs, ys, indexing='xy')
    p = torch.stack((xx.ravel(), yy.ravel()), 1)
    return xs, ys, p, g.contains(p, False)




# --- features.py ---
import math
import torch
from methods.ad.ad_tanh import centered_tanh_jet, sample_centered_tanh_bank, tanh_derivatives
from qjet import coordinate_jet, constant_jet, add_jet, scale_jet, product_jet, log_jet, power_jet

def annulus_q_power_jet(x, g, power):
    # q=(r^2-a^2)(b^2-r^2), Q_s=(q/qmax)^s; all derivatives are analytic.
    X=coordinate_jet(x,0);Y=coordinate_jet(x,1)
    r2=add_jet(product_jet(X,X),product_jet(Y,Y))
    qa=add_jet(r2,constant_jet(-g.r_inner**2,x[:,0]))
    qb=add_jet(constant_jet(g.r_outer**2,x[:,0]),scale_jet(r2,-1.))
    q=product_jet(qa,qb)
    return scale_jet(power_jet(q,int(power)),g.qmax**(-int(power)))


class TanhFeatures:
    """Shared centered tanh features with centers uniform in the annulus."""
    def __init__(self, m, g, seed=1, p=(6., 6.), device='cpu', dtype=torch.float64,
                 swap_half=False):
        self.m = int(m); self.geometry = g
        self.swap_half = bool(swap_half)
        self.bank = sample_centered_tanh_bank(m, seed, device=device,
                                               center_sampler=g.sample_feature_centers, dtype=dtype)
        self.p = torch.as_tensor(p, device=device, dtype=dtype)

    def set_p(self, p): self.p = torch.as_tensor(p, device=self.bank.directions.device, dtype=self.bank.directions.dtype); return self

    def jet(self, x, order=3):
        raw = centered_tanh_jet(x, self.bank, self.p, order, self.swap_half)
        names = {'v': (0,0), 'x': (1,0), 'y': (0,1), 'xx': (2,0), 'xy': (1,1),
                 'yy': (0,2), 'xxx': (3,0), 'xxy': (2,1), 'xyy': (1,2), 'yyy': (0,3)}
        out = {name: raw[key] for name, key in names.items() if key in raw}
        if order >= 2:
            # Evaluate the two mixed paths independently.  They are equal
            # analytically, but must not be aliased or assigned by identity.
            scales = self.p.reshape(-1, 2)
            if scales.shape[0] == 1:
                if self.swap_half:
                    split = (self.m + 1) // 2
                    scales = torch.cat((scales.expand(split, -1),
                                        scales.flip(1).expand(self.m - split, -1)), 0)
                else:
                    scales = scales.expand(self.m, -1)
            else:
                split = self.m // 2
                scales = torch.cat((scales[0:1].expand(split, -1),
                                    scales[1:2].expand(self.m - split, -1)), 0)
            W = self.bank.directions.to(x) * scales
            z = x @ W.T - (W * self.bank.centers.to(x)).sum(1)[None, :]
            t = torch.tanh(z); d2 = -2.0 * t * (1.0 - t*t)
            out['yx'] = torch.mul(torch.mul(d2, W[:, 1][None, :]), W[:, 0][None, :])
        return out


class AnnulusLogSources:
    """Exterior log sources: half inside the hole, half outside the outer circle.

    Each source has a fixed iid angle. Four AD scale parameters are used:
    (r_inner_x,r_inner_y) in (0,1)^2 and (r_outer_x,r_outer_y) in (1,inf)^2.
    """
    def __init__(self, m, g, seed=1, p=None, device='cpu', dtype=torch.float64):
        gen=torch.Generator(device=torch.device(device)); gen.manual_seed(seed)
        n0=(m+1)//2; n1=m-n0; self.counts=(n0,n1); self.geometry=g
        self.theta=2*math.pi*torch.rand(m,generator=gen,device=device,dtype=dtype)
        self.groups=torch.cat((torch.zeros(n0,device=device,dtype=torch.long),torch.ones(n1,device=device,dtype=torch.long)))
        default=torch.tensor([[.7,.7],[1.3,1.3]],device=device,dtype=dtype)
        self.p=default if p is None else torch.as_tensor(p,device=device,dtype=dtype).reshape(2,2)
        self.validate_p(self.p)

    @staticmethod
    def parameters_from_raw(raw):
        inner=torch.sigmoid(raw[:1]); outer=1.+torch.nn.functional.softplus(raw[1:2]); return torch.cat((inner,outer),0)
    @staticmethod
    def raw_from_parameters(p):
        p=torch.as_tensor(p); inner=torch.log(p[:1]/(1-p[:1])); outer=torch.log(torch.expm1(p[1:2]-1)); return torch.cat((inner,outer),0)
    @staticmethod
    def validate_p(p):
        if p.shape!=(2,2): raise ValueError('annulus log source scales must have shape (2,2)')
        if not p.requires_grad and (bool(torch.any(p[:1]<=0)) or bool(torch.any(p[:1]>=1)) or bool(torch.any(p[1:]<=1))):
            raise ValueError('inner source scales must be in (0,1), outer source scales must exceed 1')
    def set_p(self,p):
        p=torch.as_tensor(p,device=self.theta.device,dtype=self.theta.dtype).reshape(2,2); self.validate_p(p); self.p=p; return self
    def sources(self):
        scale=self.p[self.groups]
        base=torch.where(self.groups[:,None]==0,
                         torch.full((len(self.groups),2),self.geometry.r_inner,device=self.theta.device,dtype=self.theta.dtype),
                         torch.full((len(self.groups),2),self.geometry.r_outer,device=self.theta.device,dtype=self.theta.dtype))
        return torch.stack((base[:,0]*scale[:,0]*torch.cos(self.theta),base[:,1]*scale[:,1]*torch.sin(self.theta)),1)
    def jet(self,x,order=3): return log_jet(x,self.sources(),order)






# --- harmonic.py ---
"""Annulus data for the reusable harmonic-potential fit."""
import torch
from methods.ad3o.harmonic.harmonic_log import fit_harmonic_potential


def solve_harmonic(g, interior, boundary, m=500, seed=1, ad_steps=5, ad_lr=.03,
                   ridge=1e-7, initial_r=((.7,.7),(1.3,1.3)), w_boundary=1.):
    initial = torch.as_tensor(initial_r, device=interior.device, dtype=interior.dtype).reshape(2, 2)
    AnnulusLogSources.validate_p(initial)
    source = AnnulusLogSources(m, g, seed, p=initial, device=interior.device, dtype=interior.dtype)
    target = (boundary.component_ids == 1).to(interior.dtype)
    model, history, info = fit_harmonic_potential(
        source, boundary.points, target, AnnulusLogSources.raw_from_parameters(initial),
        AnnulusLogSources.parameters_from_raw,
        steps=ad_steps, lr=ad_lr, ridge=ridge, boundary_weight=w_boundary,
    )
    synchronize(model.device); verification_started = time.perf_counter()
    volume, volume_w = sample_mc(max(2000, len(interior)), g, seed + 40009, model.device, model.dtype)
    verify_boundary = sample_boundary(
        max(600, int((boundary.component_ids == 0).sum())),
        max(600, int((boundary.component_ids == 1).sum())),
        g, seed + 50021, model.device, model.dtype,
    )
    with torch.no_grad():
        jet = model.jet(volume, 2)
        div = jet['xx'] + jet['yy']
        curl = jet['yx'] - jet['xy']
        bj = model.jet(verify_boundary.points, 1)
        field = torch.stack((bj['x'], bj['y']), dim=1)
        tangent = (field * verify_boundary.tangents_ccw).sum(1)
        boundary_target = (verify_boundary.component_ids == 1).to(model.dtype)
        info.update({
            'h_div': float(torch.sqrt((volume_w * div.square()).sum())),
            'h_curl': float(torch.sqrt((volume_w * curl.square()).sum())),
            'h_tangential': float(torch.sqrt((verify_boundary.weights * tangent.square()).sum())),
            'omega_boundary': float(torch.sqrt((verify_boundary.weights * (bj['v'] - boundary_target).square()).sum())),
            'source_parameters_r': source.p.detach().cpu().tolist(),
            'sources_outside_domain': not bool(torch.any(g.contains(source.sources().detach(), False))),
        })
    synchronize(model.device)
    info['harmonic_verification_time'] = time.perf_counter() - verification_started
    info['AuxDOF_H'] = coefficient_count(model.coefficients)
    info['TimingScopeVersion'] = VERSION
    model.metadata = info
    return model, history, info





# --- problem.py ---
"""Manufactured irrotational annulus benchmark from the supplied TeX.

All derivatives used by the manufactured solution are analytic jets.  No
runtime autograd differentiation is used for the known exact solution or
forcing.
"""
import math
import torch
from qjet import (
    coordinate_jet, constant_jet, add_jet, scale_jet, product_jet,
    exp_jet, sin_jet, cos_jet, log_jet,
)


class IrrotationalAnnulusCase:
    def __init__(self, g=None, harmonic_coeff=0.5):
        self.geometry = g or AnnulusGeometry(0.5, 1.0)
        self.harmonic_coeff = float(harmonic_coeff)

    def _G3_jet(self, x):
        X=coordinate_jet(x,0);Y=coordinate_jet(x,1);one=constant_jet(1.,x[:,0])
        def C(v): return constant_jet(float(v),x[:,0])
        def lin(cx,cy,c0=0.): return add_jet(scale_jet(X,cx),scale_jet(Y,cy),C(c0))
        def sq(a): return product_jet(a,a)

        # 1.10 exp(-13[1.7(x-.57)^2+(y+.23)^2]) sin(phi1)
        xm=add_jet(X,C(-.57));yp=add_jet(Y,C(.23))
        e1arg=scale_jet(add_jet(scale_jet(sq(xm),1.7),sq(yp)),-13.)
        phi1=add_jet(scale_jet(lin(.81,-.36,.14),15*math.pi),scale_jet(product_jet(X,Y),7*math.pi),scale_jet(sq(Y),2*math.pi))
        t1=scale_jet(product_jet(exp_jet(e1arg),sin_jet(phi1)),1.10)

        # -0.88 exp(-15[(x+.48)^2+1.9(y-.51)^2]) cos(phi2)
        xp=add_jet(X,C(.48));ym=add_jet(Y,C(-.51))
        e2arg=scale_jet(add_jet(sq(xp),scale_jet(sq(ym),1.9)),-15.)
        phi2=add_jet(scale_jet(lin(.27,.91,-.08),18*math.pi),scale_jet(add_jet(sq(X),scale_jet(product_jet(X,Y),.6)),5*math.pi))
        t2=scale_jet(product_jet(exp_jet(e2arg),cos_jet(phi2)),-.88)

        # +0.73 exp(-11[1.4(x+.16)^2+(y+.73)^2]) sin(phi3)
        xp3=add_jet(X,C(.16));yp3=add_jet(Y,C(.73))
        e3arg=scale_jet(add_jet(scale_jet(sq(xp3),1.4),sq(yp3)),-11.)
        phi3=add_jet(scale_jet(lin(-.62,.47,.19),13*math.pi),scale_jet(product_jet(Y,add_jet(X,scale_jet(Y,-1.))),6*math.pi))
        t3=scale_jet(product_jet(exp_jet(e3arg),sin_jet(phi3)),.73)

        # +0.38 sin(12pi(...)) cos(10pi(...))
        ph4=scale_jet(lin(1.,.29,.07),12*math.pi)
        ph5=scale_jet(lin(-.17,1.,.12),10*math.pi)
        t4=scale_jet(product_jet(sin_jet(ph4),cos_jet(ph5)),.38)
        return add_jet(t1,t2,t3,t4)

    def G3(self, x): return self._G3_jet(x)['v']

    def psi_jet(self, x):
        Q3=annulus_q_power_jet(x,self.geometry,3)
        return scale_jet(product_jet(Q3,self._G3_jet(x)),.06)

    def psi(self, x): return self.psi_jet(x)['v']

    def harmonic_jet(self, x):
        zero=torch.zeros((1,2),device=x.device,dtype=x.dtype)
        j=log_jet(x,zero,3);den=math.log(self.geometry.r_inner/self.geometry.r_outer)
        return {k:(v[:,0]/den) for k,v in j.items()}

    def harmonic(self, x):
        j=self.harmonic_jet(x);return torch.stack((j['x'],j['y']),1)

    def exact_u(self, x):
        j=self.psi_jet(x);h=self.harmonic(x)
        return torch.stack((j['x'],j['y']),1)+self.harmonic_coeff*h

    def exact_curl(self, x):
        j=self.psi_jet(x);h=self.harmonic_jet(x)
        return (j['yx']-j['xy'])+self.harmonic_coeff*(h['yx']-h['xy'])

    def exact_div(self, x):
        j=self.psi_jet(x);h=self.harmonic_jet(x)
        return j['xx']+j['yy']+self.harmonic_coeff*(h['xx']+h['yy'])

    def forcing(self, x):
        # f = grad(psi - Delta psi) + gamma h, evaluated from exact third derivatives.
        j=self.psi_jet(x);h=self.harmonic(x)
        pred=torch.stack((j['x']-j['xxx']-j['xyy'],j['y']-j['xxy']-j['yyy']),1)
        return pred+self.harmonic_coeff*h


def load_case(): return IrrotationalAnnulusCase()









