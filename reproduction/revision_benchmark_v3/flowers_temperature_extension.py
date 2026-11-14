"""Only the 18 directly user-supplied Flowers RN50 historical LA scalar records."""
import hashlib,json
from .portable_paths import records_root, asset_path
from pathlib import Path

ROOT=records_root(Path(__file__).resolve().parents[1])
PATH=ROOT/'execution_tracking/flowers_exact_input_v1/historical_temperature_extension.json'
SHA='92518b2f8974e32f9990efed80df388b7069aa84188eafaa7ca3f792a255745c'
BASE_SHA='314c461a6bc75e8e60499e4041f4d4b8b4ebf6d2eabd8d0e26677c8cf4af9c6c'

def registry_extension():
    raw=PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:raise ValueError('Flowers historical extension SHA changed')
    value=json.loads(raw)
    if (value.get('schema')!='FLOWERS102_USER_SUPPLIED_RN50_TEMPERATURE_EXTENSION_V1'
            or value.get('old72_overwritten') is not False or value.get('frozen72_registry_sha256')!=BASE_SHA
            or value.get('counts')!={'adopted':18}):
        raise ValueError('Invalid Flowers historical extension')
    base=ROOT/'execution_tracking/historical_temperature_registry_20261030.json'
    if hashlib.sha256(base.read_bytes()).hexdigest()!=BASE_SHA:raise ValueError('Frozen historical72 registry changed')
    rows={}
    for row in value['exact_backbone_records']:
        key=(row['dataset'],row['shot'],row['seed'],row['backbone'])
        if (key in rows or row.get('status')!='user_supplied_notebook_temperature' or row.get('value_verified') is not True
                or row.get('original_run_binding_independently_verified') is not False
                or not isinstance(row.get('source'),dict)):
            raise ValueError('Invalid/duplicate Flowers historical record')
        rows[key]=row
    expected={('oxford_flowers',shot,seed,'RN50') for shot in (1,2,4,8,16,32) for seed in (1,2,3)}
    if set(rows)!=expected:raise ValueError('Flowers extension must contain precisely18 RN50 keys')
    # The ordinary resolver re-verifies the exact source-file SHA and JSON pointer.
    return rows,SHA,PATH
