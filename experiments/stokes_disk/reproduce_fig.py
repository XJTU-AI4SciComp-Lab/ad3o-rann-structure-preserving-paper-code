"""Reproduce a combined u1/u2/p figure for this entry point only."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from experiments import run_common


def save_solution_figure(problem, cfg, state, path):
    import numpy as np
    import torch
    from examples.stokes_disk import solve_set as solver
    from plot import save_component_triptych

    vis = cfg.get('visualization', {})
    n = int(vis.get('grid_size', 161))
    x = np.linspace(-1.0, 1.0, n)
    y = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(x, y, indexing='xy')
    points = np.stack((xx.reshape(-1), yy.reshape(-1)), axis=1)
    mask = (xx**2 + yy**2) < 1.0 + 1.0e-14
    tpoints = torch.tensor(points, dtype=torch.get_default_dtype(), device=state['c'].device)
    exact_u = problem.exact_velocity(tpoints).detach().cpu().numpy()
    exact_p = problem.exact_pressure(tpoints).detach().cpu().numpy().reshape(-1)
    num_u, num_p = solver.evaluate_fields(
        problem, cfg, state['method'], state['bank'], state['r'], state['c'],
        state['p'], state['pbank'], state['pmean'], state['r_p'], tpoints)
    num_u = num_u.detach().cpu().numpy()
    num_p = num_p.detach().cpu().numpy().reshape(-1)
    truth = {'u1':exact_u[:,0].reshape(n,n), 'u2':exact_u[:,1].reshape(n,n),
             'p':exact_p.reshape(n,n)}
    numerical = {'u1':num_u[:,0].reshape(n,n), 'u2':num_u[:,1].reshape(n,n),
                 'p':num_p.reshape(n,n)}
    return save_component_triptych(truth,numerical,['u1','u2','p'],xx,yy,mask,path,
                                   cmap=vis.get('cmap','coolwarm'))


def main():
    from examples.stokes_disk import solve_set as solver
    case = 'stokes_disk'
    original_plot = solver.save_solution_figure
    original_variables = run_common.VARIABLES[case]
    # Restore both overrides even if solving or plotting raises an exception.
    solver.save_solution_figure = save_solution_figure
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
        solver.save_solution_figure = original_plot
        run_common.VARIABLES[case] = original_variables


if __name__ == '__main__':
    main()
