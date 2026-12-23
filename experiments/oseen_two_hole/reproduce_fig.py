"""Reproduce the manuscript's combined u1/u2/p figure for this entry only."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from experiments import run_common


def plot_solution(sol, name, out, m_exact, seed, n=181):
    import numpy as np
    import torch
    from examples.oseen_two_hole import solve_set as solver
    from plot import save_component_triptych

    geometry = sol.case.geometry
    xs,ys,points,mask = solver.plot_grid(n,geometry,sol.device,sol.dtype)
    valid = mask.cpu().numpy()
    with torch.no_grad():
        ue = sol.case.exact_u(points[mask]).cpu().numpy()
        un = sol.u(points[mask]).cpu().numpy()
        pe = sol.case.p(points[mask]).cpu().numpy()
        pn = sol.p(points[mask]).cpu().numpy()
    truth = {}; numerical = {}
    for key,exact,computed in (('u1',ue[:,0],un[:,0]),
                               ('u2',ue[:,1],un[:,1]),('p',pe,pn)):
        a = np.full(n*n,np.nan); b = np.full(n*n,np.nan)
        a[valid] = exact; b[valid] = computed
        truth[key] = a.reshape(n,n); numerical[key] = b.reshape(n,n)
    path = Path(out)/f'{name}_mExact{m_exact}_seed{seed}_field.png'
    return save_component_triptych(truth,numerical,['u1','u2','p'],
                xs.cpu().numpy(),ys.cpu().numpy(),valid.reshape(n,n),path,
                outline=lambda ax:solver._outline(ax,geometry))


def main():
    from examples.oseen_two_hole import solve_set as solver
    case = 'oseen_two_hole'
    original_plot = solver.plot_solution
    original_variables = run_common.VARIABLES[case]
    # These temporary overrides affect this figure invocation only.
    solver.plot_solution = plot_solution
    run_common.VARIABLES[case] = ('u_p',)
    argv = list(sys.argv[1:])
    for i, value in enumerate(argv):
        if i and argv[i-1] == '--variable' and value in ('u','u1','u2','p','all'):
            argv[i] = 'u_p'
        elif value in ('--variable=u','--variable=u1','--variable=u2','--variable=p','--variable=all'):
            argv[i] = '--variable=u_p'
    try:
        run_common.run_cli(case, 'fig', argv)
    finally:
        solver.plot_solution = original_plot
        run_common.VARIABLES[case] = original_variables


if __name__ == '__main__':
    main()
