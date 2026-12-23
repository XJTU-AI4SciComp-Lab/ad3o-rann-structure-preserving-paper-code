"""Reproduce the manuscript's combined u1/u2/p figure for this entry only."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from experiments import run_common


def plot_solution(a, pairs, pp, r, name, cu, cp, pm, path):
    import numpy as np
    import torch
    from examples.periodic_brinkman import solve_set as solver
    from plot import save_component_triptych

    with torch.no_grad():
        t = torch.linspace(0, 1, a.n_grid, device=cu.device, dtype=cu.dtype)
        X, Y = torch.meshgrid(t, t, indexing='xy')
        points = torch.stack((X.flatten(), Y.flatten()), 1)
        ue, pe, _ = solver.exact(points, a.alpha, a.nu)
        un = torch.einsum('nki,k->ni',
                         solver.blocks(points,pairs,r,name,a.delta,0)['U'],cu)
        pn = (solver.feature(points,pp,r[-1],0)[0,0]-pm)@cp

    def grid(value):
        return value.detach().cpu().numpy().reshape(a.n_grid,a.n_grid)

    truth = {'u1':grid(ue[:,0]), 'u2':grid(ue[:,1]), 'p':grid(pe)}
    numerical = {'u1':grid(un[:,0]), 'u2':grid(un[:,1]), 'p':grid(pn)}
    return save_component_triptych(truth,numerical,['u1','u2','p'],
                grid(X),grid(Y),np.ones((a.n_grid,a.n_grid),dtype=bool),path)


def main():
    from examples.periodic_brinkman import solve_set as solver
    case = 'periodic_brinkman'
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
