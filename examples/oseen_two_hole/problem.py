"""All problem definitions and explicit feature helpers for this case."""
from __future__ import annotations
import time
from collocation import synchronize
from reporting import coefficient_count, VERSION
from linear_solver import ridge_objective
from model_io import save_payload, load_payload


# --- geometry.py ---
"""Elliptical two-hole geometry, quadrature and sampling."""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class TwoEllipseGeometry:
    outer_axes: tuple=(1.2,.9)
    hole_centers: tuple=((-0.5,.2),(.4,-.2))
    hole_axes: tuple=((.2,.1),(.1,.2))
    @property
    def area(self):
        return math.pi*(self.outer_axes[0]*self.outer_axes[1]-sum(a*b for a,b in self.hole_axes))
    def contains(self,x,strict=True):
        q=(x[:,0]/self.outer_axes[0])**2+(x[:,1]/self.outer_axes[1])**2
        m=q < 1 if strict else q <= 1
        for (cx,cy),(a,b) in zip(self.hole_centers,self.hole_axes):
            q=((x[:,0]-cx)/a)**2+((x[:,1]-cy)/b)**2
            m &= q > 1 if strict else q >= 1
        return m
    def factors(self,x):
        q0=1-(x[:,0]/1.2)**2-(x[:,1]/.9)**2
        q1=(x[:,0]+.5)**2+4*(x[:,1]-.2)**2-.2**2
        q2=4*(x[:,0]-.4)**2+(x[:,1]+.2)**2-.2**2
        return q0,q1,q2
    def Q(self,x):
        q=self.factors(x); return q[0]*q[1]*q[2]

@dataclass
class BoundaryCloud:
    points:torch.Tensor; normals:torch.Tensor; tangents_ccw:torch.Tensor; weights:torch.Tensor; component_ids:torch.Tensor

def _gen(device,seed):
    g=torch.Generator(device=torch.device(device)); g.manual_seed(seed); return g

def sample_interior(n,g,seed=1,device='cpu',dtype=torch.float64):
    out=[]; left=n; gen=_gen(device,seed)
    while left:
        z=2*torch.rand(max(3*left,1024),2,generator=gen,device=device,dtype=dtype)-1
        z[:,0]*=g.outer_axes[0]; z[:,1]*=g.outer_axes[1]; z=z[g.contains(z)][:left]
        out.append(z); left-=len(z)
    return torch.cat(out)

def sample_boundary(no,nh,g,seed=1,device='cpu',dtype=torch.float64):
    ps=[]; ns=[]; ts=[]; ws=[]; ids=[]
    for cid,(c,ab,n) in enumerate([((0.,0.),g.outer_axes,no),*( (c,a,nh) for c,a in zip(g.hole_centers,g.hole_axes) )]):
        t=2*math.pi*torch.arange(n,device=device,dtype=dtype)/n
        a,b=ab; radial=torch.stack((a*torch.cos(t),b*torch.sin(t)),1); p=radial+torch.tensor(c,device=device,dtype=dtype)
        normal=torch.stack((torch.cos(t)/a,torch.sin(t)/b),1); normal/=torch.linalg.vector_norm(normal,dim=1,keepdim=True)
        tangent=torch.stack((-a*torch.sin(t),b*torch.cos(t)),1); speed=torch.linalg.vector_norm(tangent,dim=1); tangent/=speed[:,None]
        if cid: normal=-normal
        ps.append(p); ns.append(normal); ts.append(tangent); ws.append(speed*(2*math.pi/n)); ids.append(torch.full((n,),cid,device=device,dtype=torch.long))
    return BoundaryCloud(torch.cat(ps),torch.cat(ns),torch.cat(ts),torch.cat(ws),torch.cat(ids))

def make_cloud(ni,no,nh,g,seed=1,device='cpu',dtype=torch.float64): return sample_interior(ni,g,seed,device,dtype),sample_boundary(no,nh,g,seed+1,device,dtype)
def sample_mc(n,g,seed=9,device='cpu',dtype=torch.float64):
    x=sample_interior(n,g,seed,device,dtype); return x,torch.full((n,),g.area/n,device=device,dtype=dtype)
def volume_gauss(g,n_radial=24,n_angular=96,device='cpu',dtype=torch.float64):
    """Integrate over the outer ellipse minus both holes, without sampling noise."""
    import numpy as np
    qr,wr=np.polynomial.legendre.leggauss(n_radial)
    qt,wt=np.polynomial.legendre.leggauss(n_angular)
    r=torch.as_tensor((qr+1)/2,device=device,dtype=dtype)
    rw=torch.as_tensor(wr/2,device=device,dtype=dtype)
    theta=torch.as_tensor(math.pi*(qt+1),device=device,dtype=dtype)
    tw=torch.as_tensor(math.pi*wt,device=device,dtype=dtype)
    points=[];weights=[]
    for sign,center,axes in [(1.,(0.,0.),g.outer_axes),*((-1.,c,a) for c,a in zip(g.hole_centers,g.hole_axes))]:
        R,T=torch.meshgrid(r,theta,indexing='ij')
        points.append(torch.stack((center[0]+axes[0]*R*torch.cos(T),center[1]+axes[1]*R*torch.sin(T)),dim=-1).reshape(-1,2))
        weights.append((sign*axes[0]*axes[1]*rw[:,None]*tw[None,:]*R).reshape(-1))
    return torch.cat(points),torch.cat(weights)
def plot_grid(n,g,device='cpu',dtype=torch.float64):
    xs=torch.linspace(-1.2,1.2,n,device=device,dtype=dtype); ys=torch.linspace(-.9,.9,n,device=device,dtype=dtype); xx,yy=torch.meshgrid(xs,ys,indexing='xy'); p=torch.stack((xx.ravel(),yy.ravel()),1); return xs,ys,p,g.contains(p,False)





# --- features.py ---
"""Analytic random-feature jets through third order."""
import math, torch
from methods.ad.ad_tanh import linear_tanh_jet_2d
from methods.adsp.coordinate_jets import log_distance_jet_2d
from qjet import coordinate_jet, constant_jet, add_jet, scale_jet, power_jet, sin_jet, cos_jet, product_jet
KEYS=('v','x','y','xx','xy','yy','xxx','xxy','xyy','yyy')

class TanhFeatures:
    def __init__(self,m,g,seed=1,p=(5.,5.),device='cpu',dtype=torch.float64):
        gen=torch.Generator(device=torch.device(device)); gen.manual_seed(seed); self.m=m
        self.W0=2*torch.rand(m,2,generator=gen,device=device,dtype=dtype)-1; self.centers=None; self.p=torch.as_tensor(p,device=device,dtype=dtype)
        self.centers=sample_interior(m,g,seed+7919,device,dtype)
    def set_p(self,p): self.p=p
    def jet(self,x,order=3):
        W=self.W0*self.p; z=torch.einsum('nmd,md->nm',x[:,None]-self.centers,W)
        return linear_tanh_jet_2d(z,W,order)

def scalar_jet(fun,x,order=3,create_graph=False):
    # Compatibility helper retained for callers that request the geometry's Q.
    # It is fully explicit; no coordinate autograd is used.
    obj=getattr(fun,'__self__',None)
    if obj is not None and hasattr(obj,'factors'):
        X=coordinate_jet(x,0); Y=coordinate_jet(x,1); ox,oy=obj.outer_axes
        q0=add_jet(constant_jet(1.,X['v']),scale_jet(power_jet(X,2),-1/ox**2),scale_jet(power_jet(Y,2),-1/oy**2))
        q1=add_jet(power_jet(add_jet(X,constant_jet(.5,X['v'])),2),scale_jet(power_jet(add_jet(Y,constant_jet(-.2,X['v'])),2),4),constant_jet(-.04,X['v']))
        q2=add_jet(scale_jet(power_jet(add_jet(X,constant_jet(-.4,X['v'])),2),4),power_jet(add_jet(Y,constant_jet(.2,X['v'])),2),constant_jet(-.04,X['v']))
        return product_jet(product_jet(q0,q1),q2)
    raise TypeError('scalar_jet only supports explicit geometry Q; use a dedicated jet for other functions')


log_jet = log_distance_jet_2d

class LogSources:
    """Exterior log sources with six independent ellipse scale parameters.

    Groups 0/1 are inside holes 1/2 and group 2 is outside the outer ellipse.
    Each theta is sampled independently once and remains fixed during AD.
    """
    def __init__(self,m,g,seed=1,p=None,device='cpu',dtype=torch.float64):
        gen=torch.Generator(device=torch.device(device));gen.manual_seed(seed);counts=[m//3]*3
        for i in range(m-sum(counts)):counts[i]+=1
        self.geometry=g;self.counts=tuple(counts)
        self.theta=2*math.pi*torch.rand(m,generator=gen,device=device,dtype=dtype)
        self.groups=torch.cat([torch.full((n,),i,device=device,dtype=torch.long) for i,n in enumerate(counts)])
        default=torch.tensor([[.7,.7],[.7,.7],[1.3,1.3]],device=device,dtype=dtype)
        self.p=default if p is None else torch.as_tensor(p,device=device,dtype=dtype).reshape(3,2)
        self.validate_p(self.p)
    @staticmethod
    def parameters_from_raw(raw):
        holes=torch.sigmoid(raw[:2]);outer=1.+torch.nn.functional.softplus(raw[2:3]);return torch.cat((holes,outer),0)
    @staticmethod
    def raw_from_parameters(p):
        p=torch.as_tensor(p);holes=torch.log(p[:2]/(1.-p[:2]));outer=torch.log(torch.expm1(p[2:3]-1.));return torch.cat((holes,outer),0)
    @staticmethod
    def validate_p(p):
        if p.shape!=(3,2):raise ValueError('log source scales must have shape (3,2)')
        if not p.requires_grad and (bool(torch.any(p[:2]<=0)) or bool(torch.any(p[:2]>=1)) or bool(torch.any(p[2]<=1))):raise ValueError('hole scales must be in (0,1) and outer scales must exceed 1')
    def set_p(self,p):
        p=torch.as_tensor(p,device=self.theta.device,dtype=self.theta.dtype).reshape(3,2);self.validate_p(p);self.p=p;return self
    def sources(self):
        centers=torch.tensor([self.geometry.hole_centers[0],self.geometry.hole_centers[1],(0.,0.)],device=self.theta.device,dtype=self.theta.dtype)
        axes=torch.tensor([self.geometry.hole_axes[0],self.geometry.hole_axes[1],self.geometry.outer_axes],device=self.theta.device,dtype=self.theta.dtype)
        scales=self.p[self.groups];ab=axes[self.groups];c=centers[self.groups]
        return c+torch.stack((ab[:,0]*scales[:,0]*torch.cos(self.theta),ab[:,1]*scales[:,1]*torch.sin(self.theta)),1)
    def jet(self,x,order=3): return log_jet(x,self.sources(),order)







# --- harmonic.py ---
"""Two independently trained logarithmic harmonic measures and H-space audit."""
from pathlib import Path
import torch
from methods.ad3o.harmonic.harmonic_log import harmonic_least_squares

class HarmonicBasis:
    def __init__(self,sources,coefficients,transform=None,metadata=None):
        self.sources=list(sources);self.coefficients=list(coefficients);dev=self.coefficients[0].device;dt=self.coefficients[0].dtype
        self.transform=torch.eye(2,device=dev,dtype=dt) if transform is None else transform;self.metadata=metadata or {}
    @property
    def device(self):return self.coefficients[0].device
    @property
    def dtype(self):return self.coefficients[0].dtype
    def raw_jet(self,x,order=3):
        cols={}
        for source,coeff in zip(self.sources,self.coefficients):
            for key,val in source.jet(x,order).items():
                basis=torch.cat((torch.ones(len(x),1,device=x.device,dtype=x.dtype),val),1) if key=='v' else val
                cols.setdefault(key,[]).append(basis@(coeff if key=='v' else coeff[1:]))
        return {key:torch.stack(val,1) for key,val in cols.items()}
    def jet(self,x):return {key:value@self.transform for key,value in self.raw_jet(x,3).items()}
    def fields(self,x):
        d={key:value@self.transform for key,value in self.raw_jet(x,1).items()};return torch.stack((d['y'],-d['x']),2)
    def save(self,p):
        p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('wb') as stream: save_payload({'format':'independent_log_harmonic_v6_ellipse_sources','sources':[{'theta':s.theta.cpu(),'groups':s.groups.cpu(),'counts':s.counts,'p':s.p.detach().cpu()} for s in self.sources],'coefficients':[c.detach().cpu() for c in self.coefficients],'transform':self.transform.detach().cpu(),'metadata':self.metadata},stream)
        return str(p.resolve())
    @classmethod
    def load(cls,p,g,device='cpu',dtype=torch.float64):
        with Path(p).open('rb') as stream:q=load_payload(stream,map_location='cpu')
        if q.get('format')!='independent_log_harmonic_v6_ellipse_sources':raise ValueError('legacy harmonic source layout; regenerate it')
        ss=[]
        for state in q['sources']:
            s=LogSources(len(state['theta']),g,p=state['p'],device=device,dtype=dtype);s.theta=state['theta'].to(device=device,dtype=dtype);s.groups=state['groups'].to(device);s.counts=tuple(state['counts']);ss.append(s)
        return cls(ss,[c.to(device=device,dtype=dtype) for c in q['coefficients']],q['transform'].to(device=device,dtype=dtype),q['metadata'])

def _stable_lstsq(A,b,ridge,solver):
    return harmonic_least_squares(A,b,ridge,solver)

def solve_harmonic(g,interior,boundary,m=100,seed=1,ad_steps=20,ad_lr=.03,ridge=1e-12,initial_r=((.7,.7),(.7,.7),(1.3,1.3)),w_boundary=1.,ad_lstsq_solver='scipy-gelsd',final_lstsq_solver='scipy-gelsd',ad_optimizer='adam'):
    initial_r=torch.as_tensor(initial_r,device=interior.device,dtype=interior.dtype).reshape(3,2);LogSources.validate_p(initial_r)
    if w_boundary<=0 or ridge<0:raise ValueError('w_boundary must be positive and ridge nonnegative')
    ni=len(interior);nb=len(boundary.points);hist=[];sources=[];coefficients=[];best_rows=[]
    harmonic_diagnostic_time=0.0
    raw0=LogSources.raw_from_parameters(initial_r)
    for basis_index,cid in enumerate((1,2),start=1):
        source=LogSources(m,g,seed+1009*(basis_index-1),p=initial_r,device=interior.device,dtype=interior.dtype);raw=raw0.detach().clone().requires_grad_(True)
        if ad_optimizer!='adam':raise ValueError('currently supported AD optimizer: adam')
        opt=torch.optim.Adam([raw],lr=ad_lr);target=(boundary.component_ids==cid).to(interior.dtype);best=None
        def system():
            bd=source.jet(boundary.points,1);Ab=torch.cat((torch.ones(nb,1,device=interior.device,dtype=interior.dtype),bd['v']),1)
            return w_boundary*Ab,w_boundary*target,bd
        for step in range(max(0,ad_steps)+1):
            r=LogSources.parameters_from_raw(raw);source.set_p(r);A,b,bd=system();c,rank,condition=_stable_lstsq(A.detach(),b.detach(),ridge,ad_lstsq_solver);res=A@c-b
            boundary_mse=torch.mean(res**2);objective=ridge_objective(res,c,ridge)
            synchronize(interior.device); diagnostic_started=time.perf_counter()
            with torch.no_grad():
                di=source.jet(interior,2);lap=(di['xx']+di['yy'])@c[1:];pde_mse=torch.mean(lap**2)
                bd_diag=source.jet(boundary.points,1);gradx=bd_diag['x']@c[1:];grady=bd_diag['y']@c[1:];hn=grady*boundary.normals[:,0]-gradx*boundary.normals[:,1]
            synchronize(interior.device); harmonic_diagnostic_time+=time.perf_counter()-diagnostic_started
            row={'basis':basis_index,'step':step,'matrix_rows':int(A.shape[0]),'matrix_cols':int(A.shape[1]),'rank':rank,'condition':condition,'objective':float(objective.detach()),'pde_mse_diagnostic':float(pde_mse.detach()),'omega_boundary_mse_weighted':float(boundary_mse.detach()),'r':r.detach().cpu().tolist(),'omega_pde_rms':float(torch.sqrt(pde_mse).detach()),'omega_boundary_rms':float(torch.sqrt(torch.mean((res/w_boundary)**2)).detach()),'h_normal_boundary_rms':float(torch.sqrt(torch.mean(hn**2)).detach())};hist.append(row)
            print(f"harmonic h{basis_index} AD step {step:4d}  matrix={tuple(A.shape)} rank={rank} cond={condition:.3e}  omega PDE={row['omega_pde_rms']:.6e}  omega boundary={row['omega_boundary_rms']:.6e}  h.normal={row['h_normal_boundary_rms']:.6e}  r={row['r']}")
            if best is None or row['objective']<best[0]:best=(row['objective'],raw.detach().clone(),step,row)
            if step == max(0,ad_steps):break
            opt.zero_grad();objective.backward();opt.step()
        source.set_p(LogSources.parameters_from_raw(best[1]));A,b,_=system();c,rank,condition=_stable_lstsq(A,b,0.,final_lstsq_solver)
        print(f"selected h{basis_index} AD step {best[2]}  final-solver={final_lstsq_solver} final-ridge=0  matrix={tuple(A.shape)} rank={rank} cond={condition:.3e}  objective={best[0]:.6e}  r={source.p.detach().cpu().tolist()}")
        sources.append(source);coefficients.append(c);best_rows.append(best)
    synchronize(interior.device); verification_started=time.perf_counter()
    model=HarmonicBasis(sources,coefficients);vx,vw=sample_mc(max(2000,ni),g,seed+40009,model.device,model.dtype);vb=sample_boundary(max(600,int((boundary.component_ids==0).sum())),max(300,int((boundary.component_ids==1).sum())),g,seed+50021,model.device,model.dtype)
    with torch.no_grad():
        f=model.fields(boundary.points);C=[]
        for cid in (1,2):
            q=boundary.component_ids==cid;C.append(torch.sum(torch.einsum('nkd,nd->nk',f[q],boundary.tangents_ccw[q])*boundary.weights[q,None],0))
        C=torch.stack(C);raw_C=C.detach().clone()
        raw=model.raw_jet(vx,2);raw_lap=raw['xx']+raw['yy'];raw_v=model.raw_jet(vb.points,0)['v'];raw_target=torch.stack(((vb.component_ids==1).to(model.dtype),(vb.component_ids==2).to(model.dtype)),1)
        omega_pde=[float(torch.sqrt(torch.sum(vw*raw_lap[:,i]**2))) for i in range(2)];omega_boundary=[float(torch.sqrt(torch.sum(vb.weights*(raw_v[:,i]-raw_target[:,i])**2))) for i in range(2)]
        d={key:value@model.transform for key,value in raw.items()};div=d['yx']-d['xy'];curl=-(d['xx']+d['yy'])
        h_div=[float(torch.sqrt(torch.sum(vw*div[:,i]**2))) for i in range(2)];h_curl=[float(torch.sqrt(torch.sum(vw*curl[:,i]**2))) for i in range(2)]
        normal=torch.einsum('nkd,nd->nk',model.fields(vb.points),vb.normals);h_normal=[float(torch.sqrt(torch.sum(vb.weights*normal[:,i]**2))) for i in range(2)]
        nf=model.fields(vb.points);NC=[]
        for cid in (1,2):
            q=vb.component_ids==cid;NC.append(torch.sum(torch.einsum('nkd,nd->nk',nf[q],vb.tangents_ccw[q])*vb.weights[q,None],0))
        NC=torch.stack(NC)
    matrices=[[nb,c.numel()] for c in coefficients]
    metrics={'best_ad_iteration':[b[2] for b in best_rows],'best_ad_objective':[b[0] for b in best_rows],'best_training_diagnostics':[b[3] for b in best_rows],'ad_objective_definition':'independent sum(|w_boundary*(omega_k-g_k)|^2) + ridge*sum(|c_k|^2); no residual-count averaging; Laplace residual is diagnostic only','laplace_rows_assembled':False,'log_source_group_order':['hole1','hole2','outer'],'theta_distribution':'iid_uniform_0_2pi_fixed_by_seed','training_matrix_shapes':matrices,'ad_ridge_lambda':ridge,'final_ridge_lambda':0.,'ad_optimizer':ad_optimizer,'ad_lstsq_solver':ad_lstsq_solver,'final_lstsq_solver':final_lstsq_solver,'harmonic_normalized':False,'div_curl_verification':'explicit log derivatives with separately evaluated xy and yx paths','initial_r':initial_r.detach().cpu().tolist(),'w_boundary':w_boundary,'source_parameters_r':[s.p.detach().cpu().tolist() for s in sources],'sources_outside_domain':[not bool(torch.any(g.contains(s.sources().detach(),False))) for s in sources],'omega_pde':omega_pde,'omega_boundary':omega_boundary,'w_boundary_error':omega_boundary,'h_div':h_div,'h_curl':h_curl,'h_normal':h_normal,'circulation_matrix':raw_C.cpu().tolist(),'verification_circulation_matrix':NC.detach().cpu().tolist()}
    for i in range(2):print(f"h{i+1}: matrix={tuple(matrices[i])}  L2(div)={h_div[i]:.12e}  L2(curl)={h_curl[i]:.12e}  boundary-normal={h_normal[i]:.6e}  omega-boundary={omega_boundary[i]:.6e}")
    print(f"harmonic circulation matrix (diagnostic only, no normalization)={NC.detach().cpu().tolist()}")
    synchronize(interior.device); harmonic_diagnostic_time+=time.perf_counter()-verification_started
    metrics.update(harmonic_verification_time=harmonic_diagnostic_time,
                   AuxDOF_H=coefficient_count(coefficients),TimingScopeVersion=VERSION)
    model.metadata=metrics;return model,hist,metrics






# --- problem.py ---
"""Manufactured Oseen--Brinkman solution from the supplied TeX."""
import math, torch
def _manufactured_psi_jet(x, geometry, order=3):
    X=coordinate_jet(x,0); Y=coordinate_jet(x,1); ox,oy=geometry.outer_axes
    q0=add_jet(constant_jet(1.,X["v"]),scale_jet(power_jet(X,2),-1/ox**2),scale_jet(power_jet(Y,2),-1/oy**2))
    q1=add_jet(power_jet(add_jet(X,constant_jet(.5,X["v"])),2),scale_jet(power_jet(add_jet(Y,constant_jet(-.2,X["v"])),2),4),constant_jet(-.04,X["v"]))
    q2=add_jet(scale_jet(power_jet(add_jet(X,constant_jet(-.4,X["v"])),2),4),power_jet(add_jet(Y,constant_jet(.2,X["v"])),2),constant_jet(-.04,X["v"]))
    f=add_jet(product_jet(sin_jet(scale_jet(X,2*math.pi)),sin_jet(scale_jet(Y,math.pi))),scale_jet(product_jet(cos_jet(scale_jet(X,math.pi)),sin_jet(scale_jet(Y,2*math.pi))),.3),scale_jet(product_jet(power_jet(X,2),Y),.2))
    return scale_jet(product_jet(product_jet(product_jet(q0,q1),q2),f),.2)

def _manufactured_pressure_jet(x):
    X=coordinate_jet(x,0); Y=coordinate_jet(x,1)
    return add_jet(scale_jet(product_jet(sin_jet(scale_jet(X,math.pi)),cos_jet(scale_jet(Y,2*math.pi))),.4),scale_jet(product_jet(X,Y),.2),scale_jet(power_jet(X,2),.1))

class OseenCase:
    alpha=2.; nu=.05
    def __init__(self,g=None):
        self.geometry=g or TwoEllipseGeometry()
        x,w=volume_gauss(self.geometry,32,128); self.p_mean=float(torch.sum(w*self.p0(x))/self.geometry.area)
    def F(self,x): return torch.sin(2*math.pi*x[:,0])*torch.sin(math.pi*x[:,1])+.3*torch.cos(math.pi*x[:,0])*torch.sin(2*math.pi*x[:,1])+.2*x[:,0]**2*x[:,1]
    def psi(self,x): return _manufactured_psi_jet(x,self.geometry)['v']
    def p0(self,x): return _manufactured_pressure_jet(x)['v']
    def p(self,x): return self.p0(x)-self.p_mean
    def _v_jet(self,x,i,order=3):
        c=torch.tensor([self.geometry.hole_centers[i]],device=x.device,dtype=x.dtype)
        l=log_distance_jet_2d(x,c,3)
        g=lambda k:l[k][:,0]; return {"v":torch.stack((-g("y"),g("x")),1)/(2*math.pi),"x":torch.stack((-g("xy"),g("xx")),1)/(2*math.pi),"y":torch.stack((-g("yy"),g("xy")),1)/(2*math.pi),"lap":torch.stack((-(g("xxy")+g("yyy")),g("xxx")+g("xyy")),1)/(2*math.pi)}
    def exact_u(self,x):
        j=_manufactured_psi_jet(x,self.geometry,1)
        return torch.stack((j["y"],-j["x"]),1)+.8*self._v_jet(x,0,1)["v"]-.6*self._v_jet(x,1,1)["v"]
    def exact_curl(self,x):
        j=_manufactured_psi_jet(x,self.geometry,2)
        return -(j["xx"]+j["yy"])
    def forcing(self,x):
        j=_manufactured_psi_jet(x,self.geometry,3); v0=self._v_jet(x,0,3); v1=self._v_jet(x,1,3)
        u=torch.stack((j["y"],-j["x"]),1)+.8*v0["v"]-.6*v1["v"]
        ux=torch.stack((j["yx"],-j["xx"]),1)+.8*v0["x"]-.6*v1["x"]
        uy=torch.stack((j["yy"],-j["xy"]),1)+.8*v0["y"]-.6*v1["y"]
        lap=torch.stack((j["xxy"]+j["yyy"],-j["xxx"]-j["xyy"]),1)+.8*v0["lap"]-.6*v1["lap"]
        pj=_manufactured_pressure_jet(x); gp=torch.stack((pj["x"],pj["y"]),1)
        beta=torch.stack((1+x[:,1],-x[:,0]),1)
        # ux and uy contain both velocity components differentiated along x/y.
        conv=beta[:,0,None]*ux+beta[:,1,None]*uy
        return self.alpha*u-self.nu*lap+conv+gp
    def normal_data(self,x,n): return torch.sum(self.exact_u(x)*n,1)
def load_case(): return OseenCase()













