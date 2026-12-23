"""Small, explicit model serialization helpers."""
from pathlib import Path
import torch

def save_model(model, path, metadata=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'model': model, 'metadata': dict(metadata or {}), 'format': 'unified-model-v1'}
    torch.save(payload, path)

def load_model(path, map_location="cpu"):
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    return payload['model'] if isinstance(payload, dict) and payload.get('format') == 'unified-model-v1' else payload

def load_model_metadata(path, map_location="cpu"):
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    return dict(payload.get('metadata', {})) if isinstance(payload, dict) else {}

def save_payload(payload, destination):
    """Serialize a structured checkpoint through the single model I/O layer."""
    target = destination if hasattr(destination, 'write') else Path(destination)
    if isinstance(target, Path):
        target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)

def load_payload(source, map_location="cpu"):
    """Load a structured checkpoint from a path or open binary stream."""
    target = source if hasattr(source, 'read') else Path(source)
    return torch.load(target, map_location=map_location, weights_only=False)


def harmonic_cache_matches(path, signature, timing_version):
    """Check metadata before reconstructing a cache with possibly changed geometry."""
    path = Path(path)
    if not path.exists():
        return False
    payload = load_payload(path, map_location='cpu')
    metadata = payload.get('metadata', {})
    metadata = metadata.get('harmonic_metrics', metadata)
    return (metadata.get('cache_signature') == signature and
            metadata.get('TimingScopeVersion') == timing_version and
            'harmonic_time' in metadata)

import csv, json
import copy
from pathlib import Path

def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

def save_json(obj, path):
    ensure_parent(path)
    from reporting import public_result
    obj = public_result(obj)
    def _jsonable(value):
        if torch.is_tensor(value):
            return value.detach().cpu().tolist()
        if isinstance(value, dict):
            return {str(k): _jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonable(v) for v in value]
        return value
    Path(path).write_text(json.dumps(_jsonable(obj), indent=2, ensure_ascii=False), encoding='utf-8')

def save_csv(rows, path):
    from reporting import public_result
    rows = [public_result(row) for row in rows]
    ensure_parent(path)
    if not rows:
        Path(path).write_text('', encoding='utf-8'); return
    fields=[]
    for row in rows:
        for k in row:
            if k not in fields: fields.append(k)
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row in rows:
            # Structured CSV cells use the same JSON representation in every case.
            w.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                        else value for key, value in row.items()})

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def _deep_update(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base

def load_experiment_config(path):
    """Load one unified case configuration."""
    return load_json(path)


def parse_int_sequence(value):
    """Parse integer sequences such as [1,2,3], 5, or strings like '1-20' / '1-20:2'."""
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    if not isinstance(value, str):
        raise TypeError(f"unsupported integer-sequence specification: {type(value).__name__}")
    text = value.strip()
    if not text:
        return []
    out = []
    for token in text.split(','):
        token = token.strip()
        if not token:
            continue
        step = 1
        core = token
        if ':' in token:
            core, step_text = token.split(':', 1)
            step = int(step_text)
            if step == 0:
                raise ValueError('range step cannot be zero')
        # Treat a-b as an inclusive integer range. Negative singleton integers remain supported.
        if '-' in core[1:]:
            pos = core[1:].find('-') + 1
            a = int(core[:pos])
            b = int(core[pos+1:])
            if step > 0 and a > b:
                step = -step
            if step < 0 and a < b:
                step = -step
            stop = b + (1 if step > 0 else -1)
            out.extend(range(a, stop, step))
        else:
            out.append(int(core))
    return out





def cache_signature(settings, *tensors):
    """Fingerprint algorithm settings and the actual data used by an auxiliary solve."""
    import hashlib
    digest=hashlib.sha256(json.dumps(settings,sort_keys=True,default=str).encode())
    for tensor in tensors:
        value=tensor.detach().cpu().contiguous()
        digest.update(str((tuple(value.shape),value.dtype)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()
