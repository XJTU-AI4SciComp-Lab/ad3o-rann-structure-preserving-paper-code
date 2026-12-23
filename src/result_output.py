"""One scalar CSV schema and one figure naming rule for all six cases."""
from pathlib import Path
import math
from model_io import save_csv
from reporting import public_result

METRICS = {
    'Relative L2 Error u': 'error_u_rel_l2', 'uRelL2': 'error_u_rel_l2',
    'Relative L2 Error p': 'error_p_rel_l2', 'pRelL2': 'error_p_rel_l2',
    'L2 Error u': 'error_u_abs_l2', 'L2 Error p': 'error_p_abs_l2',
    'BRelL2': 'error_B_rel_l2', 'HRelL2': 'error_H_rel_l2',
    'H2 Error psi': 'error_psi_h2', 'Structure Error': 'residual_div_u_l2',
    'L2(div u)': 'residual_div_u_l2', 'DivUL2': 'residual_div_u_l2',
    'DivBL2': 'residual_div_B_l2', 'L2(curl u)': 'residual_curl_u_l2',
    'Boundary Error': 'residual_boundary_u_l2',
    'Boundary Tangential Error': 'residual_boundary_tangential_l2',
    'Boundary Div Error': 'residual_boundary_div_l2',
    'NormalBCL2': 'residual_boundary_normal_l2',
    'CurlBCL2': 'residual_boundary_curl_l2',
    'BoundaryUL2': 'residual_boundary_u_l2',
    'BoundaryBnL2': 'residual_boundary_B_normal_l2',
    'BoundaryCurlL2': 'residual_boundary_B_curl_l2',
    'CirculationError': 'residual_circulation_max_abs', 'FluxError': 'residual_flux_abs',
    'p Constraint Error': 'residual_pressure_mean_abs', '|mean(p)|': 'residual_pressure_mean_abs',
    'pMean': 'residual_pressure_mean_abs', 'Periodic Velocity Error': 'residual_periodic_u_l2',
    'Periodic Pressure Error': 'residual_periodic_p_l2', 'PDE Residual': 'residual_pde_l2',
    'MomentumL2': 'residual_momentum_l2', 'InductionL2': 'residual_induction_l2',
    'pGaussRefinementDelta': 'diagnostic_p_gauss_refinement_delta',
    'p_recovery_residual': 'diagnostic_p_recovery_residual',
    'FitResidual': 'diagnostic_fit_residual',
    'LiftTrainRMS': 'diagnostic_lift_train_rms', 'LiftNormalTrainRMS': 'diagnostic_lift_train_rms',
    'HarmonicNormalMax': 'diagnostic_harmonic_normal_max',
    'HarmonicAmplitude': 'harmonic_amplitude', 'PrescribedCutFlux': 'prescribed_cut_flux',
}
COUNTS = ('MainDOF', 'AuxDOF_L', 'AuxDOF_H', 'PressureDOF')
TIMES = ('TL', 'TH', 'TS', 'Tp', 'TSum')


def _flatten(out, prefix, value):
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            label = 'xyz'[i] if len(value) in (2, 3) and not isinstance(v, (list, tuple)) else str(i + 1)
            _flatten(out, prefix + '_' + label, v)
    elif isinstance(value, (int, float)):
        out[prefix] = value


def detail_row(case, row, widths):
    """Export native scalars; solver-specific histories remain in memory only."""
    row = public_result(row)
    out = dict(Case=case, Method=row['Method'], seed=int(row['seed']), **widths)
    for k in COUNTS + TIMES + ('PressureSolveMode', 'TimingScope', 'BookkeepingVersion',
                               'HasLiftingStage', 'HasHarmonicStage',
                               'n_interior', 'n_boundary'):
        if k in row:
            out[k] = row[k]
    for old, new in METRICS.items():
        if old in row and row[old] is not None:
            out[new] = row[old]
    if 'DivL2' in row:
        out['residual_div_H_l2' if case == 'two_wire' else 'residual_div_u_l2'] = row['DivL2']
    if case == 'two_wire':
        out['residual_curl_H_l2'] = row['CurlL2']
        out['residual_boundary_H_normal_l2'] = row['BoundaryL2']
    if case == 'annulus_hodge':
        out['residual_curl_u_l2'] = out.pop('residual_div_u_l2')
    for key in ('best_ad_iteration', 'BestStep'):
        if key in row:
            out['best_ad_iteration'] = row[key]
    # Keep each selected scale in a numeric column, including local/log banks.
    for key, val in row.items():
        if (key.startswith('r_') or key.startswith('r2_')) and key not in ('r_init_info', 'r_p_init_info'):
            _flatten(out, key, val)
    for old in ('initial_r', 'final_r'):
        if old in row:
            _flatten(out, 'r_' + old.split('_')[0], row[old])
    for k in ('m_harm', 'patch_count', 'features_per_patch', 'column_normalized'):
        if k in row:
            out[k] = row[k]
    return out


def summarize(rows, width_keys):
    groups = {}
    for row in rows:
        key = (row['Method'],) + tuple(row[k] for k in width_keys)
        groups.setdefault(key, []).append(row)
    summary = []
    for group in groups.values():
        first = group[0]
        out = {k: first[k] for k in ('Case', 'Method') + tuple(width_keys)}
        out['n_seeds'] = len(group)
        for k in COUNTS + ('PressureSolveMode', 'TimingScope', 'BookkeepingVersion', 'HasLiftingStage', 'HasHarmonicStage'):
            if k in first:
                if any(r.get(k) != first[k] for r in group):
                    raise ValueError(f'inconsistent {k} in summary group')
                out[k] = first[k]
        for k in TIMES:
            vals = [r[k] for r in group if k in r]
            if vals:
                out[k + '_mean'] = sum(vals) / len(vals)
        for k in first:
            if k.startswith(('error_', 'residual_', 'diagnostic_')):
                vals = [r[k] for r in group if r.get(k) is not None]
                if vals:
                    out[k + '_rms'] = math.sqrt(sum(v * v for v in vals) / len(vals))
        for k in ('harmonic_amplitude', 'prescribed_cut_flux'):
            if k in first:
                out[k + '_mean'] = sum(r[k] for r in group) / len(group)
        summary.append(out)
    # Consecutive-width H2 convergence rate for the Stokes stream function.
    selected = sorted((r for r in summary if 'error_psi_h2_rms' in r), key=lambda r:r['m_u'])
    for prev, cur in zip(selected, selected[1:]):
        if cur['Method'] == prev['Method'] and cur['m_u'] > prev['m_u'] and min(cur['error_psi_h2_rms'], prev['error_psi_h2_rms']) > 0:
            cur['psi_h2_rate_vs_m_u'] = math.log(prev['error_psi_h2_rms']/cur['error_psi_h2_rms']) / math.log(cur['m_u']/prev['m_u'])
    return summary


class SweepWriter:
    """Replace the current sweep, then checkpoint after every completed solve."""
    def __init__(self, directory, width_keys):
        self.directory = Path(directory)
        self.width_keys = tuple(width_keys)
        self.rows = []
        self.flush()

    def append(self, row):
        key = tuple(row[k] for k in ('Method', 'seed') + self.width_keys)
        if any(tuple(r[k] for k in ('Method', 'seed') + self.width_keys) == key for r in self.rows):
            raise ValueError(f'duplicate sweep row: {key}')
        self.rows.append(row)
        self.flush()

    def flush(self):
        for filename, rows in (('sweep_details.csv', self.rows),
                               ('sweep_summary.csv', summarize(self.rows, self.width_keys))):
            target = self.directory / filename
            temp = target.with_suffix('.csv.tmp')
            save_csv(rows, temp)
            temp.replace(target)


def publish_figures(paths, variables, directory, case, method, widths, seed):
    if len(paths) != len(variables):
        raise ValueError(f'{case}: expected {len(variables)} physical-variable figures, got {len(paths)}')
    labels = {'m': 'm', 'm_u': 'mu', 'm_B': 'mB', 'm_p': 'mp',
              'm_lift': 'mLift', 'm_exact': 'mExact'}
    tag = '_'.join(labels[k] + str(v) for k, v in widths.items())
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    published = []
    for path, variable in zip(paths, variables):
        target = directory / f'{case}__{method}__{tag}__seed{seed}__{variable}.png'
        source = Path(path)
        if source.resolve() != target.resolve():
            source.replace(target)
        published.append(str(target.resolve()))
    return published
