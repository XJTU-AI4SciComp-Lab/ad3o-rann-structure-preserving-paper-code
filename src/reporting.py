"""Chapter 10 coefficient counts and stage-cost reporting.

TS includes adaptation, assembly and coefficient fitting. Separate pressure
recovery is included in TS, but its coefficients are recorded separately.
Cached auxiliaries retain their original construction cost, not load latency.
"""
from __future__ import annotations
import math
from statistics import mean
import numpy as np
import torch

VERSION = 2
COUNTS = ('MainDOF', 'AuxDOF_L', 'AuxDOF_H', 'PressureDOF')
TIMES = ('TL', 'TH', 'TS', 'TSum')
META = ('HasLiftingStage', 'HasHarmonicStage', 'PressureSolveMode',
        'BookkeepingVersion', 'TimingScope')
LEGACY = ('Reported count', 'DOF', 'ReportedCount', 'LiftingDOF', 'HarmonicDOF',
          'AuxiliaryDOF', 'LiftTime', 'LiftingTime', 'HarmonicTime', 'MainTime',
          'TrainSolveTime', 'TotalSolveTime', 'SolveTime', 'SumTime',
          'LiftingSolveTime', 'HarmonicSolveTime', 'MainSolveTime', 'AuxiliaryTime',
          'velocity_DOF', 'pressure_DOF')


def public_result(value):
    """Export canonical names and native values; keep solver objects internal."""
    if torch.is_tensor(value):
        return public_result(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return public_result(value.tolist())
    if isinstance(value, np.generic):
        return public_result(value.item())
    if isinstance(value, dict):
        excluded = set()
        if value.get('BookkeepingVersion') == VERSION:
            excluded.update(LEGACY)
            excluded.update(k + 'Mean' for k in LEGACY + TIMES)
            excluded.update(('TpMean', 'PressureRecoveryTime', 'PressureRecoveryTimeMean'))
        return {k: public_result(v) for k, v in value.items() if k not in excluded}
    if isinstance(value, (list, tuple)):
        return [public_result(v) for v in value]
    return value


def coefficient_count(coefficients):
    """Count all fitted coefficients, including multiple harmonic RHS columns."""
    if isinstance(coefficients, (list, tuple)):
        return sum(coefficient_count(c) for c in coefficients)
    return int(coefficients.numel())


def record(row, *, main, ts, lift=0, harmonic=0, tl=0.0, th=0.0,
           pressure=None, pressure_mode='none'):
    counts = (main, lift, harmonic)
    if any(int(n) != n or n < 0 for n in counts):
        raise ValueError('Coefficient counts must be nonnegative integers')
    if any(not math.isfinite(t) or t < 0 for t in (tl, th, ts)):
        raise ValueError('Stage times must be finite and nonnegative')
    if (not lift and tl) or (not harmonic and th):
        raise ValueError('Absent auxiliary stages must have zero time')
    row.update(MainDOF=int(main), AuxDOF_L=int(lift), AuxDOF_H=int(harmonic),
               TL=float(tl), TH=float(th), TS=float(ts), TSum=float(tl + th + ts),
               HasLiftingStage=bool(lift), HasHarmonicStage=bool(harmonic),
               PressureSolveMode=pressure_mode, BookkeepingVersion=VERSION,
               TimingScope='adaptation+assembly+fitting; excludes loading/evaluation/postprocessing')
    if pressure is not None:
        row['PressureDOF'] = int(pressure)
    if 'Reported count' in row:
        row['Reported count'] = row['MainDOF']
    return row


def fields(row):
    return {k: row[k] for k in COUNTS + TIMES + META if k in row}


def aggregate(rows):
    """Aggregate only matching counts and scopes; stage times are seed means."""
    if not rows:
        raise ValueError('Cannot aggregate empty results')
    result = {}
    for key in COUNTS + META:
        if key not in rows[0]:
            continue
        values = [r[key] for r in rows]
        if any(v != values[0] for v in values):
            raise ValueError(f'Inconsistent {key} within one table row')
        result[key] = values[0]
    for key in TIMES:
        result[key] = mean(r[key] for r in rows)
        result[key + 'Mean'] = result[key]
    if 'Tp' in rows[0]:
        result['Tp'] = mean(r['Tp'] for r in rows)
    result['TimeAggregation'] = 'arithmetic mean over seeds'
    return result


def format_fields(row):
    parts = [f'{k}={row[k]}' for k in COUNTS if k in row]
    parts += [f'{k}={row[k]:.6f}s' for k in TIMES]
    return ' | '.join(parts)


def print_aggregate(rows):
    """Print a single canonical table, including each problem's RMS metrics."""
    rows = [public_result(r) for r in rows]
    if not rows:
        return
    extra = [k for k in rows[0] if k in ('m', 'm_u', 'm_p', 'm_B', 'm_lift', 'm_exact', 'seeds')
             or 'RMS' in k or k == 'Tp']
    columns = ('Method',) + tuple(extra) + COUNTS + TIMES
    print('\n' + ','.join(columns), flush=True)
    for row in rows:
        print(','.join(str(row.get(k, '--')) for k in columns), flush=True)


def format_run(row):
    parts = [str(row.get('Method', ''))]
    parts += [f'{k}={row[k]}' for k in ('m', 'm_u', 'm_B', 'm_p', 'seed') if k in row]
    parts += [f'{label}={row[key]}' for key, label in (('u', 'm_u'), ('B', 'm_B'), ('p', 'm_p'))
              if label not in row and isinstance(row.get(key), int)]
    parts += [format_fields(row)]
    parts += [f'{k}={v:.6e}' for k, v in row.items()
              if isinstance(v, (int, float)) and ('Error' in k or 'L2' in k or k in ('pMean', 'HarmonicAmplitude', 'PrescribedCutFlux'))
              and 'Time' not in k]
    parts += [f'{k}={v}' for k, v in row.items()
              if k.startswith('r_') or k in ('initial_r', 'final_r')]
    if 'Tp' in row:
        parts.append(f"Tp={row['Tp']:.6f}s")
    return ' | '.join(parts)


def table_value(row, key):
    """Keep numeric zero in exports while allowing absent stages to show --."""
    if key in ('AuxDOF_L', 'TL') and not row['HasLiftingStage']:
        return '--'
    if key in ('AuxDOF_H', 'TH') and not row['HasHarmonicStage']:
        return '--'
    return row[key]
