"""All problem definitions and explicit feature helpers for this case."""
from __future__ import annotations
import time
from collocation import synchronize
from reporting import coefficient_count, VERSION
from linear_solver import ridge_objective
from model_io import save_payload, load_payload


# --- geometry.py ---
"""Geometry, sampling, and shared point-cloud utilities for the two-hole disk.

Domain
------
    Omega is the unit disk with two radius-0.15 circular holes removed.

Boundary component ids
----------------------
    0: outer circle
    1: left hole
    2: right hole
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import math

import numpy as np
import torch


@dataclass(frozen=True)
class TwoHoleDiskGeometry:
    outer_center: Tuple[float, float] = (0.0, 0.0)
    outer_radius: float = 1.0
    hole_centers: Tuple[Tuple[float, float], Tuple[float, float]] = (
        (-0.4, 0.0),
        (0.4, 0.0),
    )
    hole_radii: Tuple[float, float] = (0.15, 0.15)

    @property
    def area(self) -> float:
        return math.pi * (
            self.outer_radius**2
            - self.hole_radii[0] ** 2
            - self.hole_radii[1] ** 2
        )

    def contains(self, pts: torch.Tensor, *, strict: bool = True) -> torch.Tensor:
        """Boolean mask for points in the physical domain."""
        c0 = torch.as_tensor(self.outer_center, device=pts.device, dtype=pts.dtype)
        d0 = torch.linalg.vector_norm(pts - c0, dim=1)
        if strict:
            mask = d0 < self.outer_radius
        else:
            mask = d0 <= self.outer_radius
        for center, radius in zip(self.hole_centers, self.hole_radii):
            c = torch.as_tensor(center, device=pts.device, dtype=pts.dtype)
            d = torch.linalg.vector_norm(pts - c, dim=1)
            mask = mask & (d > radius if strict else d >= radius)
        return mask

    def level_factors(self, pts: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Return q0, q1, q2 with qj=0 on its boundary component."""
        x, y = pts[:, 0:1], pts[:, 1:2]
        q0 = self.outer_radius**2 - x * x - y * y
        factors = [q0]
        for (cx, cy), radius in zip(self.hole_centers, self.hole_radii):
            factors.append((x - cx) ** 2 + (y - cy) ** 2 - radius**2)
        return tuple(factors)

    def envelope_raw(self, pts: torch.Tensor) -> torch.Tensor:
        q0, q1, q2 = self.level_factors(pts)
        return q0 * q1 * q2

    def envelope_value_gradient(self, pts: torch.Tensor):
        """Return Q and grad(Q) analytically, without constructing an AD graph."""
        x, y = pts[:, 0:1], pts[:, 1:2]
        q = self.level_factors(pts)
        gradients = (
            torch.cat((-2.0 * x, -2.0 * y), dim=1),
            torch.cat((2.0 * (x - self.hole_centers[0][0]),
                       2.0 * (y - self.hole_centers[0][1])), dim=1),
            torch.cat((2.0 * (x - self.hole_centers[1][0]),
                       2.0 * (y - self.hole_centers[1][1])), dim=1),
        )
        value = q[0] * q[1] * q[2]
        grad = (gradients[0] * (q[1] * q[2])
                + gradients[1] * (q[0] * q[2])
                + gradients[2] * (q[0] * q[1]))
        return value.squeeze(1), grad

    def estimate_envelope_scale(
        self,
        *,
        n_grid: int = 401,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> float:
        xs = torch.linspace(-self.outer_radius, self.outer_radius, n_grid, device=device, dtype=dtype)
        ys = torch.linspace(-self.outer_radius, self.outer_radius, n_grid, device=device, dtype=dtype)
        xx, yy = torch.meshgrid(xs, ys, indexing="xy")
        pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        mask = self.contains(pts, strict=False)
        q = torch.abs(self.envelope_raw(pts[mask]))
        scale = float(torch.max(q).detach().cpu()) if q.numel() else 1.0
        return max(scale, 1.0e-14)

    def q3(self, pts: torch.Tensor, scale: Optional[float] = None) -> torch.Tensor:
        if scale is None:
            scale = self.estimate_envelope_scale(device=pts.device, dtype=pts.dtype)
        return (self.envelope_raw(pts) / float(scale)) ** 3


@dataclass
class BoundaryCloud:
    points: torch.Tensor
    normals: torch.Tensor
    tangents_ccw: torch.Tensor
    weights: torch.Tensor
    component_ids: torch.Tensor


@dataclass
class SharedPointCloud:
    interior: torch.Tensor
    boundary: BoundaryCloud

    def save(self, path: str | Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_payload(
            {
                "interior": self.interior.detach().cpu(),
                "boundary_points": self.boundary.points.detach().cpu(),
                "boundary_normals": self.boundary.normals.detach().cpu(),
                "boundary_tangents_ccw": self.boundary.tangents_ccw.detach().cpu(),
                "boundary_weights": self.boundary.weights.detach().cpu(),
                "boundary_component_ids": self.boundary.component_ids.detach().cpu(),
            },
            path,
        )
        return str(path.resolve())

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "SharedPointCloud":
        data = load_payload(path, map_location="cpu")
        return cls(
            interior=data["interior"].to(device=device, dtype=dtype),
            boundary=BoundaryCloud(
                points=data["boundary_points"].to(device=device, dtype=dtype),
                normals=data["boundary_normals"].to(device=device, dtype=dtype),
                tangents_ccw=data["boundary_tangents_ccw"].to(device=device, dtype=dtype),
                weights=data["boundary_weights"].to(device=device, dtype=dtype),
                component_ids=data["boundary_component_ids"].to(device=device, dtype=torch.long),
            ),
        )


def _make_generator(device: str | torch.device, seed: int) -> torch.Generator:
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(int(seed))
    return g


def sample_two_hole_interior(
    n_points: int,
    geometry: TwoHoleDiskGeometry,
    *,
    seed: int = 2026,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    if n_points <= 0:
        raise ValueError("n_points must be positive.")
    g = _make_generator(device, seed)
    parts = []
    remaining = int(n_points)
    r = geometry.outer_radius
    while remaining > 0:
        batch = max(4 * remaining, 2048)
        cand = (2.0 * torch.rand(batch, 2, generator=g, device=device, dtype=dtype) - 1.0) * r
        keep = cand[geometry.contains(cand)]
        if keep.numel() == 0:
            continue
        take = keep[:remaining]
        parts.append(take)
        remaining -= take.shape[0]
    return torch.cat(parts, dim=0)


def sample_two_hole_boundary(
    n_outer: int,
    n_hole: int,
    geometry: TwoHoleDiskGeometry,
    *,
    random_angles: bool = False,
    seed: int = 2027,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> BoundaryCloud:
    if n_outer <= 2 or n_hole <= 2:
        raise ValueError("n_outer and n_hole must both be greater than 2.")

    def circle_directions(count: int, component_seed: int):
        if random_angles:
            generator = _make_generator(device, component_seed)
            theta = 2.0 * math.pi * torch.rand(
                count, generator=generator, device=device, dtype=dtype
            )
            theta, _ = torch.sort(theta)
        else:
            theta = 2.0 * math.pi * torch.arange(
                count, device=device, dtype=dtype
            ) / float(count)
        radial = torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)
        tangent = torch.stack([-torch.sin(theta), torch.cos(theta)], dim=1)
        return radial, tangent

    points = []
    normals = []
    tangents = []
    weights = []
    ids = []

    outer_radial, outer_tangent = circle_directions(n_outer, seed)
    c0 = torch.as_tensor(geometry.outer_center, device=device, dtype=dtype)
    points.append(c0 + geometry.outer_radius * outer_radial)
    normals.append(outer_radial)
    tangents.append(outer_tangent)
    weights.append(torch.full((n_outer,), 2.0 * math.pi * geometry.outer_radius / n_outer, device=device, dtype=dtype))
    ids.append(torch.zeros(n_outer, device=device, dtype=torch.long))

    for idx, (center, radius) in enumerate(zip(geometry.hole_centers, geometry.hole_radii), start=1):
        radial, tangent = circle_directions(n_hole, seed + 1009 * idx)
        c = torch.as_tensor(center, device=device, dtype=dtype)
        points.append(c + radius * radial)
        # Outward normal of the physical domain points into the hole.
        normals.append(-radial)
        # Keep counterclockwise tangent for circulation diagnostics.
        tangents.append(tangent)
        weights.append(torch.full((n_hole,), 2.0 * math.pi * radius / n_hole, device=device, dtype=dtype))
        ids.append(torch.full((n_hole,), idx, device=device, dtype=torch.long))

    return BoundaryCloud(
        points=torch.cat(points, dim=0),
        normals=torch.cat(normals, dim=0),
        tangents_ccw=torch.cat(tangents, dim=0),
        weights=torch.cat(weights, dim=0),
        component_ids=torch.cat(ids, dim=0),
    )


def make_shared_point_cloud(
    n_interior: int,
    n_boundary_outer: int,
    n_boundary_hole: int,
    geometry: TwoHoleDiskGeometry,
    *,
    interior_seed: int = 2026,
    boundary_seed: int = 2027,
    random_boundary_angles: bool = False,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> SharedPointCloud:
    return SharedPointCloud(
        interior=sample_two_hole_interior(
            n_interior,
            geometry,
            seed=interior_seed,
            device=device,
            dtype=dtype,
        ),
        boundary=sample_two_hole_boundary(
            n_boundary_outer,
            n_boundary_hole,
            geometry,
            random_angles=random_boundary_angles,
            seed=boundary_seed,
            device=device,
            dtype=dtype,
        ),
    )


def sample_two_hole_monte_carlo(
    n_points: int,
    geometry: TwoHoleDiskGeometry,
    *,
    seed: int = 9102,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pts = sample_two_hole_interior(
        n_points, geometry, seed=seed, device=device, dtype=dtype
    )
    weights = torch.full(
        (n_points,), geometry.area / float(n_points), device=device, dtype=dtype
    )
    return pts, weights


def make_plot_grid(
    n_grid: int,
    geometry: TwoHoleDiskGeometry,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
):
    r = geometry.outer_radius
    xs = torch.linspace(-r, r, n_grid, device=device, dtype=dtype)
    ys = torch.linspace(-r, r, n_grid, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(xs, ys, indexing="xy")
    pts_all = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    mask = geometry.contains(pts_all, strict=False)
    return xs, ys, xx, yy, pts_all, mask





# --- features.py ---
"""Adaptive-distribution tanh random features with an explicit output layer.

    PDAD optimizes one shared anisotropic scale pair
p=(r_x,r_y); the final least-squares coefficients are copied into
``predict.weight`` so the solved approximation is a standard ``nn.Module``.
"""

from typing import Sequence
import torch
from torch import nn
from methods.ad.ad_tanh import linear_tanh_jet_2d



class PDADTanhFeatureNet2D(nn.Module):
    def __init__(
        self,
        m: int,
        n_outputs: int,
        geometry: TwoHoleDiskGeometry,
        p: Sequence[float] | torch.Tensor = (5.0, 5.0),
        *,
        seed: int = 100,
        swapped_half_distribution: bool = False,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        if m <= 0 or n_outputs <= 0:
            raise ValueError("m and n_outputs must be positive.")
        self.m = int(m)
        self.n_outputs = int(n_outputs)
        self.geometry = geometry
        self.swapped_half_distribution = bool(swapped_half_distribution)
        self.primary_feature_count = (self.m + 1) // 2 if self.swapped_half_distribution else self.m

        g = torch.Generator(device=torch.device(device))
        g.manual_seed(int(seed))
        W0 = 2.0 * torch.rand(self.m, 2, generator=g, device=device, dtype=dtype) - 1.0
        centers = sample_two_hole_interior(
            self.m,
            geometry,
            seed=seed + 7919,
            device=device,
            dtype=dtype,
        )
        self.register_buffer("W0", W0)
        self.register_buffer("centers", centers)
        self.register_buffer("p_value", torch.as_tensor(p, device=device, dtype=dtype).clone())
        self.predict = nn.Linear(self.m, self.n_outputs, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.predict.weight)

    @property
    def device(self):
        return self.W0.device

    @property
    def dtype(self):
        return self.W0.dtype

    @property
    def p(self) -> torch.Tensor:
        return self.p_value

    def set_distribution(self, p: Sequence[float] | torch.Tensor):
        p_tensor = torch.as_tensor(p, device=self.device, dtype=self.dtype)
        if p_tensor.shape != (2,):
            raise ValueError("p must have shape (2,).")
        if not p_tensor.requires_grad and torch.any(p_tensor <= 0.0):
            raise ValueError("r_x and r_y must be positive.")
        # During PDAD, preserve the graph by replacing the tensor attribute.
        self.p_value = p_tensor
        return self

    def freeze_distribution(self, p: Sequence[float] | torch.Tensor):
        p_tensor = torch.as_tensor(p, device=self.device, dtype=self.dtype).detach().clone()
        if p_tensor.shape != (2,) or torch.any(p_tensor <= 0.0):
            raise ValueError("p must contain two positive entries.")
        # Re-register a detached buffer for reliable state_dict saving.
        if "p_value" in self._buffers:
            self._buffers["p_value"] = p_tensor
        else:
            self.register_buffer("p_value", p_tensor)
        return self

    def _affine_coordinates(self, pts: torch.Tensor):
        if self.swapped_half_distribution:
            primary = self.p[None, :].expand(self.primary_feature_count, -1)
            secondary = self.p.flip(0)[None, :].expand(self.m-self.primary_feature_count, -1)
            feature_scales = torch.cat((primary, secondary), dim=0)
        else:
            feature_scales = self.p[None, :]
        W = self.W0 * feature_scales
        d = pts[:, None, :] - self.centers[None, :, :]
        z = d[:, :, 0] * W[None, :, 0] + d[:, :, 1] * W[None, :, 1]
        return W, z

    def feature_derivatives(self, pts: torch.Tensor, order: int = 3):
        """Return only the requested derivatives, avoiding unused large tensors."""
        if order not in (0, 1, 2, 3):
            raise ValueError("order must be 0, 1, 2, or 3.")
        W, z = self._affine_coordinates(pts)
        return linear_tanh_jet_2d(z, W, order)

    def features(self, pts: torch.Tensor) -> torch.Tensor:
        return self.feature_derivatives(pts, order=0)["v"]

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        return self.predict(self.features(pts))

    def set_output_coefficients(self, coeffs: torch.Tensor):
        coeffs = torch.as_tensor(coeffs, device=self.device, dtype=self.dtype)
        if coeffs.shape == (self.m, self.n_outputs):
            weight = coeffs.T
        elif coeffs.shape == (self.n_outputs, self.m):
            weight = coeffs
        else:
            raise ValueError(
                f"Expected coefficients with shape ({self.m},{self.n_outputs}) "
                f"or ({self.n_outputs},{self.m}); got {tuple(coeffs.shape)}."
            )
        with torch.no_grad():
            self.predict.weight.copy_(weight)
        return self

    def output_derivative(self, pts: torch.Tensor, key: str) -> torch.Tensor:
        derivative_order = {"v": 0, "x": 1, "y": 1, "xx": 2, "xy": 2,
                            "yy": 2, "xxx": 3, "xxy": 3, "xyy": 3, "yyy": 3}
        basis = self.feature_derivatives(pts, order=derivative_order[key])[key]
        return basis @ self.predict.weight.T

    def save_checkpoint(self, path: str, *, metadata: dict | None = None) -> str:
        payload = {
            "config": {
                "activation": "tanh",
                "m": self.m,
                "n_outputs": self.n_outputs,
                "swapped_half_distribution": self.swapped_half_distribution,
                "geometry": {
                    "outer_center": self.geometry.outer_center,
                    "outer_radius": self.geometry.outer_radius,
                    "hole_centers": self.geometry.hole_centers,
                    "hole_radii": self.geometry.hole_radii,
                },
            },
            "state_dict": self.state_dict(),
            "metadata": metadata or {},
        }
        save_payload(payload, path)
        return path

    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> tuple["PDADTanhFeatureNet2D", dict]:
        payload = load_payload(path, map_location="cpu")
        cfg = payload["config"]
        activation = cfg.get("activation")
        if activation != "tanh":
            raise ValueError(
                "This checkpoint is not a tanh random-feature model. "
                "Legacy Gaussian checkpoints must be retrained."
            )
        gcfg = cfg["geometry"]
        geometry = TwoHoleDiskGeometry(
            outer_center=tuple(gcfg["outer_center"]),
            outer_radius=float(gcfg["outer_radius"]),
            hole_centers=tuple(tuple(v) for v in gcfg["hole_centers"]),
            hole_radii=tuple(float(v) for v in gcfg["hole_radii"]),
        )
        state = payload["state_dict"]
        p = state["p_value"].to(device=device, dtype=dtype)
        model = cls(
            m=int(cfg["m"]),
            n_outputs=int(cfg["n_outputs"]),
            geometry=geometry,
            p=p,
            swapped_half_distribution=bool(cfg.get("swapped_half_distribution", False)),
            device=device,
            dtype=dtype,
        )
        converted = {k: v.to(device=device, dtype=dtype) for k, v in state.items()}
        model.load_state_dict(converted)
        return model, dict(payload.get("metadata", {}))

# Algorithm-neutral public name. The same adaptive random-feature primitive is
# used by AD-RaNN and ADSP-RaNN; structure preservation is determined by the
# surrounding trial-space construction, not by this scalar feature generator.
AdaptiveTanhFeatureNet2D = PDADTanhFeatureNet2D







# --- harmonic_model.py ---
"""Analytic logarithmic source features and normalized harmonic fields."""
from pathlib import Path
import math
import torch
from methods.adsp.coordinate_jets import log_distance_jet_2d


class AdaptiveLogSources:
    """Exterior sources s=c+w*(rx,ry), grouped outside/left-hole/right-hole."""
    def __init__(self, m, geometry=None, *, seed=1, p=None, swapped_half_distribution=False, device="cpu", dtype=torch.float64):
        self.m=int(m); self.geometry=geometry or TwoHoleDiskGeometry(); self.swapped_half_distribution=bool(swapped_half_distribution)
        if self.m <= 0: raise ValueError("m must be positive")
        counts=[self.m//3]*3
        for k in range(self.m-sum(counts)): counts[k]+=1
        gen=torch.Generator(device=torch.device(device)); gen.manual_seed(int(seed))
        ws=[]; cs=[]; gids=[]
        for g,(count,center,radius) in enumerate(zip(counts,[self.geometry.outer_center,*self.geometry.hole_centers],[1.35,.08,.08])):
            phase=2*math.pi*torch.rand((),generator=gen,device=device,dtype=dtype)
            theta=phase+2*math.pi*torch.arange(count,device=device,dtype=dtype)/max(count,1)
            ws.append(radius*torch.stack((torch.cos(theta),torch.sin(theta)),1))
            cs.append(torch.as_tensor(center,device=device,dtype=dtype).repeat(count,1))
            gids.append(torch.full((count,),g,device=device,dtype=torch.long))
        self.w=torch.cat(ws); self.centers=torch.cat(cs); self.group_ids=torch.cat(gids)
        self.p=torch.ones(3,2,device=device,dtype=dtype) if p is None else torch.as_tensor(p,device=device,dtype=dtype).reshape(3,2)
    def set_p(self,p): self.p=torch.as_tensor(p,device=self.w.device,dtype=self.w.dtype).reshape(3,2); return self
    def sources(self):
        scales=self.p[self.group_ids]
        if self.swapped_half_distribution:
            split=(self.m+1)//2
            scales=torch.cat((scales[:split],scales[split:].flip(1)),0)
        return self.centers+self.w*scales
    def validate(self):
        bad=self.geometry.contains(self.sources().detach(),strict=False)
        if bool(torch.any(bad)): raise RuntimeError(f"{int(bad.sum())} logarithmic sources entered Omega")
        return True
    def state(self):
        return {"m":self.m,"w":self.w.detach().cpu(),"centers":self.centers.detach().cpu(),"group_ids":self.group_ids.detach().cpu(),"p":self.p.detach().cpu(),"swapped_half_distribution":self.swapped_half_distribution}
    @classmethod
    def from_state(cls,state,geometry,device="cpu",dtype=torch.float64):
        o=cls(int(state["m"]),geometry,swapped_half_distribution=bool(state.get("swapped_half_distribution",False)),device=device,dtype=dtype)
        o.w=state["w"].to(device=device,dtype=dtype); o.centers=state["centers"].to(device=device,dtype=dtype)
        o.group_ids=state["group_ids"].to(device=device); o.p=state["p"].to(device=device,dtype=dtype); o.validate(); return o


def log_derivatives(points,sources,order=2):
    """Explicit derivatives of log(||x-s||); no spatial autograd or differences."""
    return log_distance_jet_2d(points,sources,order)


class HarmonicFieldModel:
    """Two log harmonic measures and circulation-normalized perp-grad fields."""
    def __init__(self,source_model,coefficients,transform=None,metadata=None):
        self.source_model=source_model
        self.coefficients=torch.as_tensor(coefficients,device=source_model.w.device,dtype=source_model.w.dtype)
        self.transform=(torch.eye(2,device=self.coefficients.device,dtype=self.coefficients.dtype) if transform is None
                        else torch.as_tensor(transform,device=self.coefficients.device,dtype=self.coefficients.dtype))
        self.metadata=metadata or {}
    @property
    def device(self): return self.coefficients.device
    @property
    def dtype(self): return self.coefficients.dtype
    @property
    def m(self): return self.source_model.m
    def _d(self,pts,order=2): return log_derivatives(pts,self.source_model.sources(),order)
    def raw_potentials(self,pts):
        d=self._d(pts,0); return torch.cat((torch.ones(len(pts),1,device=pts.device,dtype=pts.dtype),d["v"]),1)@self.coefficients
    def potentials(self,pts): return self.raw_potentials(pts)@self.transform
    def fields(self,pts):
        d=self._d(pts,1); ox=d["x"]@self.coefficients[1:]; oy=d["y"]@self.coefficients[1:]
        raw=torch.stack((oy,-ox),2)
        return torch.einsum("nkd,kl->nld",raw,self.transform)
    def divergence(self,pts):
        d=self._d(pts,2); raw=(d["yx"]-d["xy"])@self.coefficients[1:]; return raw@self.transform
    def curl(self,pts):
        d=self._d(pts,2); raw=-(d["xx"]+d["yy"])@self.coefficients[1:]; return raw@self.transform
    def laplacian(self,pts):
        d=self._d(pts,2); return ((d["xx"]+d["yy"])@self.coefficients[1:])@self.transform
    def raw_laplacian(self,pts):
        d=self._d(pts,2); return (d["xx"]+d["yy"])@self.coefficients[1:]
    def normal_trace(self,pts,normals): return torch.einsum("nkd,nd->nk",self.fields(pts),normals)
    def geometry_dict(self):
        g=self.source_model.geometry
        return {"outer_center":g.outer_center,"outer_radius":g.outer_radius,"hole_centers":g.hole_centers,"hole_radii":g.hole_radii}
    def save(self,path,metadata=None):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); meta=dict(self.metadata); meta.update(metadata or {})
        with path.open("wb") as stream:
            save_payload({"format":"log_harmonic_v1","geometry":self.geometry_dict(),"sources":self.source_model.state(),
                        "coefficients":self.coefficients.detach().cpu(),"transform":self.transform.detach().cpu(),"metadata":meta},stream)
        return str(path.resolve())
    @classmethod
    def load(cls,path,device="cpu",dtype=torch.float64):
        with Path(path).open("rb") as stream:
            q=load_payload(stream,map_location="cpu")
        if q.get("format")!="log_harmonic_v1": raise ValueError("Not a logarithmic harmonic checkpoint; regenerate it.")
        g=TwoHoleDiskGeometry(**q["geometry"]); sm=AdaptiveLogSources.from_state(q["sources"],g,device=device,dtype=dtype)
        return cls(sm,q["coefficients"].to(device=device,dtype=dtype),q["transform"].to(device=device,dtype=dtype),q.get("metadata",{}))







# --- harmonic_solver.py ---
"""Adaptive logarithmic harmonic-measure solver for the two-wire domain."""
from dataclasses import dataclass, asdict
import torch
from methods.ad3o.harmonic.harmonic_log import harmonic_least_squares


@dataclass
class HarmonicADRANNConfig:
    m:int=100; seed:int=1; ad_steps:int=20; ad_lr:float=.03; ridge_lambda:float=1e-12
    p_min:float=.9; p_max:float=1.1; w_boundary:float=1.
    verify_mc:int=20000; verify_outer:int=1200; verify_hole:int=600; assembly_chunk:int=2048;eval_chunk:int=4096
    show_iterations:bool=False


def boundary_targets(boundary):
    ids=boundary.component_ids
    return torch.stack(((ids==1).to(boundary.points.dtype),(ids==2).to(boundary.points.dtype)),1)


@torch.no_grad()
def _interior_rms(model, interior, chunk):
    """Check harmonicity independently of the Dirichlet fit."""
    sums=interior.new_zeros(2)
    for x in interior.split(chunk):
        sums+=model.raw_laplacian(x).square().sum(0)
    return (sums/len(interior)).sqrt()


def _system(source_model, boundary, cfg):
    """Log sources lie outside the domain, so only boundary data enter the fit."""
    s=source_model.sources(); blocks=[]; rhs=[]
    targets=boundary_targets(boundary)
    for lo in range(0,len(boundary.points),cfg.assembly_chunk):
        v=log_derivatives(boundary.points[lo:lo+cfg.assembly_chunk],s,0)["v"]
        blocks.append(cfg.w_boundary*torch.cat((torch.ones(len(v),1,device=v.device,dtype=v.dtype),v),1))
        rhs.append(cfg.w_boundary*targets[lo:lo+cfg.assembly_chunk])
    return torch.cat(blocks),torch.cat(rhs)


def _lstsq(A,b,ridge=0.):
    return harmonic_least_squares(A,b,ridge,'torch')[0]


def circulation_matrix(model,boundary):
    C=torch.empty(2,2,device=model.device,dtype=model.dtype)
    with torch.no_grad():
        f=model.fields(boundary.points)
        for row,cid in enumerate((1,2)):
            q=boundary.component_ids==cid
            C[row]=torch.sum(torch.einsum("nkd,nd->nk",f[q],boundary.tangents_ccw[q])*boundary.weights[q,None],0)
    return C


def validate_harmonic_space(model,geometry,boundary,*,n_mc=20000,seed=9001,chunk=1024):
    pts,w=sample_two_hole_monte_carlo(n_mc,geometry,seed=seed,device=model.device,dtype=model.dtype)
    sums={k:torch.zeros(2,device=model.device,dtype=model.dtype) for k in ("omega_pde","h_div","h_curl")}
    with torch.no_grad():
        for lo in range(0,n_mc,chunk):
            x=pts[lo:lo+chunk]; ww=w[lo:lo+chunk,None]
            lap=model.raw_laplacian(x); div=model.divergence(x); curl=model.curl(x)
            sums["omega_pde"]+=torch.sum(ww*lap*lap,0); sums["h_div"]+=torch.sum(ww*div*div,0); sums["h_curl"]+=torch.sum(ww*curl*curl,0)
        # Raw potentials are the actual Dirichlet harmonic measures.
        raw=model.raw_potentials(boundary.points); target=boundary_targets(boundary)
        bw=boundary.weights[:,None]; omega_b=torch.sqrt(torch.sum(bw*(raw-target)**2,0))
        normal=model.normal_trace(boundary.points,boundary.normals)
        h_normal=torch.sqrt(torch.sum(bw*normal*normal,0))
        C=circulation_matrix(model,boundary); circ=torch.linalg.norm(C-torch.eye(2,device=C.device,dtype=C.dtype))
    ans={k:torch.sqrt(v).detach().cpu().tolist() for k,v in sums.items()}
    ans.update(omega_boundary=omega_b.cpu().tolist(),h_normal=h_normal.cpu().tolist(),circulation_matrix=C.cpu().tolist(),circulation_error=float(circ.cpu()))
    return ans


def build_and_solve_harmonic_model(geometry,interior,boundary,config,*,device="cpu",dtype=torch.float64):
    sm=AdaptiveLogSources(config.m,geometry,seed=config.seed,device=device,dtype=dtype)
    raw=torch.zeros(3,2,device=device,dtype=dtype,requires_grad=True); opt=torch.optim.Adam([raw],lr=config.ad_lr)
    history=[]; best=None; check_time=0.
    for step in range(config.ad_steps+1):
        p=config.p_min+(config.p_max-config.p_min)*torch.sigmoid(raw); sm.set_p(p); sm.validate()
        A,b=_system(sm,boundary,config); coeff=_lstsq(A.detach(),b.detach(),config.ridge_lambda)
        res=A@coeff-b; objective=ridge_objective(res,coeff,config.ridge_lambda)
        bd=torch.sqrt(torch.mean((res.detach()/config.w_boundary)**2,0))
        synchronize(device); check_started=time.perf_counter()
        pde=_interior_rms(HarmonicFieldModel(sm,coeff),interior,config.eval_chunk)
        synchronize(device); check_time+=time.perf_counter()-check_started
        row={"step":step,"objective":float(objective.detach()),"omega_pde":pde.detach().cpu().tolist(),"omega_boundary":bd.detach().cpu().tolist(),"p":p.detach().cpu().tolist()}; history.append(row)
        if config.show_iterations:
            print(f"harmonic step={step} objective={row['objective']:.6e} r={row['p']}")
        if best is None or row["objective"]<best[0]: best=(row["objective"],raw.detach().clone(),step)
        if step == config.ad_steps: break
        opt.zero_grad(); objective.backward(); opt.step()
    with torch.no_grad():
        raw.copy_(best[1]); p=config.p_min+(config.p_max-config.p_min)*torch.sigmoid(raw); sm.set_p(p.detach()); sm.validate()
        A,b=_system(sm,boundary,config); coeff=_lstsq(A,b,0.)
    raw_model=HarmonicFieldModel(sm,coeff)
    C=circulation_matrix(raw_model,boundary)
    transform=torch.linalg.inv(C)
    model=HarmonicFieldModel(sm,coeff,transform)
    synchronize(model.device); verification_started=time.perf_counter()
    # A different resolution supplies an independent periodic trapezoidal grid;
    # unlike randomly sorted angles, its arc-length weights are exact.
    vb=sample_two_hole_boundary(config.verify_outer,config.verify_hole,geometry,random_angles=False,seed=config.seed+50021,device=device,dtype=dtype)
    metrics=validate_harmonic_space(model,geometry,vb,n_mc=config.verify_mc,seed=config.seed+40009,chunk=config.eval_chunk)
    metrics.update(best_ad_iteration=best[2],source_parameters=p.detach().cpu().tolist(),sources_outside=True,raw_circulation_matrix=C.detach().cpu().tolist())
    synchronize(model.device)
    metrics.update(harmonic_verification_time=check_time+(time.perf_counter()-verification_started),
                   AuxDOF_H=coefficient_count(coeff), harmonic_matrix_shape=list(A.shape),
                   TimingScopeVersion=VERSION)
    model.metadata={"config":asdict(config),"harmonic_metrics":metrics}
    return model,history,metrics






# --- problem.py ---
"""Explicit manufactured field for the two-current-wire benchmark."""
import math
import torch


class TwoWireManufacturedCase:
    """H*=grad(Phi)+a1 grad(theta1)+a2 grad(theta2).

    The exact field is evaluated directly and never uses the learned harmonic
    basis.  With counter-clockwise contours, I_j=2*pi*a_j.
    """
    def __init__(self, geometry=None):
        self.name = "manufactured"
        self.geometry = geometry or TwoHoleDiskGeometry()
        self.a = (0.5, -0.3)
        self.currents = tuple(2.0 * math.pi * v for v in self.a)

    def potential_gradient(self, pts):
        x, y = pts[:, 0], pts[:, 1]
        return torch.stack((1 + .6*x + .6*x*x - .6*y*y,
                            -.6*y - 1.2*x*y), dim=1)

    def theta_gradient(self, pts, index):
        cx = self.geometry.hole_centers[index][0]
        dx, y = pts[:, 0] - cx, pts[:, 1]
        r2 = dx*dx + y*y
        return torch.stack((-y/r2, dx/r2), dim=1)

    def exact_H(self, pts):
        h = self.potential_gradient(pts)
        for j, coefficient in enumerate(self.a):
            h = h + coefficient * self.theta_gradient(pts, j)
        return h

    def normal_data(self, pts, normals):
        return torch.sum(self.exact_H(pts) * normals, dim=1)


def load_case():
    return TwoWireManufacturedCase()










