"""Shared entry points. Numerical solves remain in each case's solve_set module."""
from pathlib import Path
import argparse
import copy
import gc
import importlib
import json
import torch
from collocation import resolve_device
from model_io import load_experiment_config, parse_int_sequence
from reporting import format_run
from result_output import detail_row, SweepWriter, publish_figures

ROOT = Path(__file__).resolve().parents[1]
VARIABLES = {'stokes_disk': ('u','p'), 'annulus_hodge': ('u',),
             'periodic_brinkman': ('u','p'), 'two_wire': ('H',),
             'oseen_two_hole': ('u','p'), 'mhd_shell': ('u','B','p')}


def section(cfg, mode):
    if mode == 'example':
        return cfg['example']
    return cfg.get('reproduce_' + mode, cfg.get('reprodece_' + mode, {}))


def widths_from_spec(case, spec):
    spec = dict(spec)
    if case == 'periodic_brinkman' and 'm_u' not in spec:
        spec['m_u'] = spec['m']
    if case == 'annulus_hodge':
        return {'m': int(spec['m'])}
    if case in ('two_wire', 'oseen_two_hole'):
        out = dict(m_lift=int(spec['m_u'][0]), m_exact=int(spec['m_u'][1]))
        if case == 'oseen_two_hole':
            out['m_p'] = int(spec['m_p'])
        return out
    keys = ('m_u','m_B','m_p') if case == 'mhd_shell' else ('m_u','m_p')
    return {k: int(spec[k]) for k in keys}


def table_widths(case, spec):
    if case == 'annulus_hodge':
        return [{'m': m} for m in parse_int_sequence(spec['widths'])]
    pairs = spec['pairs']
    if case == 'two_wire':
        return [widths_from_spec(case, {'m_u': p}) for p in pairs]
    if case == 'oseen_two_hole':
        return [widths_from_spec(case, {'m_u': p[0], 'm_p': p[1]}) for p in pairs]
    keys = ('m_u','m_B','m_p') if case == 'mhd_shell' else ('m_u','m_p')
    return [dict(zip(keys, map(int, p))) for p in pairs]


class CaseRunner:
    def __init__(self, case, cfg, device=None, root=ROOT):
        self.case, self.cfg, self.device, self.root = case, copy.deepcopy(cfg), device, Path(root)
        self.module = importlib.import_module('examples.' + case + '.solve_set')
        self.harmonic = None
        self.harmonic_time = 0.
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(int(cfg.get('performance', {}).get('torch_threads', 1)))
        if case == 'stokes_disk':
            dev = resolve_device(device or cfg['performance']['device'])
            self.cfg['performance']['resolved_device'] = str(dev)
            self.problem = self.module.DiskStokesProblem(**cfg['problem'], truth_param_chunk=cfg['chunking']['truth_chunk_size']).to(dev)
        elif case == 'annulus_hodge':
            self.problem, self.device = self.module.prepare(self.cfg, device)

    def solve(self, method, widths, seed, plot=False, variable=None, output=None):
        m, cfg, case = self.module, self.cfg, self.case
        out = self.root / 'figures' / case
        paths = []
        if case == 'stokes_disk':
            row = m.run_case(self.problem, cfg, method, widths['m_u'], widths['m_p'], seed,
                             cfg['adapt']['r_init'], cfg['pressure']['r_init'], return_state=plot)
            if plot:
                paths = m.save_solution_figure(self.problem, cfg, row.pop('_state'), out / '_render.png')
        elif case == 'annulus_hodge':
            if method in m.NUMERICAL_HARMONIC_METHODS and self.harmonic is None:
                self.harmonic, info = m.prepare_harmonic(self.problem, cfg, self.device,
                                                        results_dir=self.root/'results'/case)
                self.harmonic_time = info['harmonic_time']
            row, sol = m.run_case(self.problem, cfg, self.device, method, widths['m'], seed,
                                  self.harmonic, True, cfg['adapt']['r_init'], self.harmonic_time)
            if plot:
                paths = m.plot_solution(sol, '_render', out, cfg['visualization']['grid_size'])
        elif case == 'mhd_shell':
            local = copy.deepcopy(cfg)
            local.update(widths)
            row, sol = m.run_one(local, method, seed, self.device)
            if plot:
                v = cfg.get('visualization', {})
                paths = m.save_example_figures(sol, method, seed, out, v.get('grid_size',201),
                                                v.get('dpi',220), v.get('z_slice'))
        else:
            kwargs = dict(method=method, seed=seed, device=self.device, show_iterations=False, plot=plot)
            if case in ('two_wire','oseen_two_hole'):
                kwargs['m_u'] = [widths['m_lift'], widths['m_exact']]
            else:
                kwargs['m_u'] = widths['m_u']
            if 'm_p' in widths:
                kwargs['m_p'] = widths['m_p']
            args = m.build_args(cfg, **kwargs)
            args.methods = [method]
            args.results_dir = str(self.root/'results'/case)
            args.figures_dir = str(out)
            row = m.run(args)[0]
            paths = row.get('Figure') or []
        if plot:
            paths = publish_figures(paths, VARIABLES[case], out, case, method, widths, seed)
            selected = [p for p, v in zip(paths, VARIABLES[case]) if variable is None or v == variable]
            if output:
                target = Path(output).resolve()
                if target.suffix.lower() == '.png' and len(selected) != 1:
                    raise ValueError('a PNG output path requires selection of one physical variable')
                relocated = []
                for path in selected:
                    destination = target if target.suffix.lower() == '.png' else target/Path(path).name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if Path(path).resolve() != destination:
                        Path(path).replace(destination)
                    relocated.append(str(destination))
                selected = relocated
            print('Figures saved to: ' + ', '.join(selected), flush=True)
        print(format_run(row), flush=True)
        gc.collect()
        return detail_row(case, row, widths)


def run_cli(case, mode='example', argv=None):
    parser = argparse.ArgumentParser(description=f'{case}: {mode} (unified output)')
    parser.add_argument('--config', default=str(ROOT/'config'/f'{case}.json'))
    parser.add_argument('--device')
    parser.add_argument('--method', '--methods', dest='methods')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--seeds')
    parser.add_argument('--m', type=int)
    parser.add_argument('--m-u', nargs='+', type=int)
    parser.add_argument('--m-B', type=int)
    parser.add_argument('--m-p', type=int)
    parser.add_argument('--sizes', '--widths', dest='sizes')
    parser.add_argument('--pairs', help='JSON list of width pairs/triples')
    parser.add_argument('--dry-run', action='store_true')
    if mode == 'fig':
        parser.add_argument('--variable', choices=VARIABLES[case])
        parser.add_argument('--output', help='move selected figure(s) to a PNG path or directory')
    plotting = parser.add_mutually_exclusive_group()
    plotting.add_argument('--plot', dest='plot', action='store_true')
    plotting.add_argument('--no-plot', dest='plot', action='store_false')
    parser.set_defaults(plot=None)
    args = parser.parse_args(argv)
    cfg = load_experiment_config(args.config)
    spec = copy.deepcopy(section(cfg, mode))
    if args.pairs:
        spec['pairs'] = json.loads(args.pairs)
    if mode == 'table':
        widths = table_widths(case, spec)
        methods = spec.get('methods', cfg['methods'])
        seeds = parse_int_sequence(spec['seeds'])
    else:
        widths = [widths_from_spec(case, spec)]
        methods = [spec['method']] if 'method' in spec else spec.get('methods', ['AD3O-RaNN'])
        seeds = [int(spec['seed'])]
    if args.sizes:
        if case == 'annulus_hodge':
            widths = [{'m': n} for n in parse_int_sequence(args.sizes)]
        elif case == 'two_wire':
            widths = [dict(m_lift=n, m_exact=cfg['example']['m_u'][1]) for n in parse_int_sequence(args.sizes)]
        elif case == 'oseen_two_hole':
            widths = [dict(m_lift=n, m_exact=n, m_p=n) for n in parse_int_sequence(args.sizes)]
        else:
            widths = [dict.fromkeys(widths[0], n) for n in parse_int_sequence(args.sizes)]
    if args.m is not None:
        if case == 'annulus_hodge':
            widths = [dict(m=args.m)]
        elif case == 'periodic_brinkman':
            widths = [dict(widths[0], m_u=args.m)]
        else:
            parser.error('--m is supported by annulus and periodic cases; use --m-u for other cases')
    if any(x is not None for x in (args.m_u, args.m_B, args.m_p)):
        width = dict(widths[0])
        if args.m_u is not None:
            if case in ('two_wire', 'oseen_two_hole'):
                if len(args.m_u) != 2:
                    parser.error('--m-u requires lifting and exact widths for this case')
                width.update(m_lift=args.m_u[0], m_exact=args.m_u[1])
            else:
                if len(args.m_u) != 1:
                    parser.error('--m-u requires one width for this case')
                width['m_u'] = args.m_u[0]
        if args.m_B is not None:
            width['m_B'] = args.m_B
        if args.m_p is not None:
            width['m_p'] = args.m_p
        widths = [width]
    if args.methods:
        methods = [x.strip() for x in args.methods.split(',') if x.strip()]
    if args.seeds:
        seeds = parse_int_sequence(args.seeds)
    if args.seed is not None:
        seeds = [args.seed]
    allowed = cfg['methods']
    if not methods or any(m not in allowed for m in methods):
        parser.error('methods must be selected from ' + ', '.join(allowed))
    if not widths or not seeds or len(set(seeds)) != len(seeds) or len(set(methods)) != len(methods):
        parser.error('widths, methods and seeds must be nonempty and unique')
    if len({tuple(w.items()) for w in widths}) != len(widths):
        parser.error('duplicate widths')
    expected_keys = set(widths_from_spec(case, cfg['example']))
    for w in widths:
        if set(w) != expected_keys or any(v <= 0 for k,v in w.items() if not(case == 'two_wire' and k == 'm_exact')) or (case == 'two_wire' and w['m_exact'] < 0):
            parser.error(f'invalid widths: {w}')
    plot = True if mode == 'fig' else (cfg.get('visualization', {}).get('enabled', True) if args.plot is None else args.plot)
    print(f'{case}: mode={mode}, widths={widths}, methods={methods}, seeds={seeds}, plot={plot}', flush=True)
    if args.dry_run:
        return
    runner = CaseRunner(case, cfg, args.device)
    writer = SweepWriter(ROOT/'results'/case, widths[0].keys()) if mode == 'table' else None
    for w in widths:
        for seed in seeds:
            for method in methods:
                row = runner.solve(method, w, seed, plot,
                                   getattr(args, 'variable', None), getattr(args, 'output', None))
                if writer is not None:
                    writer.append(row)
    if writer is not None:
        print(f'Saved {len(writer.rows)} detail rows to {writer.directory}', flush=True)
