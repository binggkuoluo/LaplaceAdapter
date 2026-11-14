"""Only the direct-user ImageNet RN50 eighteen historical scalar records."""
import hashlib
import json
from .portable_paths import records_root, asset_path
from pathlib import Path

ROOT = records_root(Path(__file__).resolve().parents[1])
PATH = ROOT / 'execution_tracking/imagenet_exact18_user_20261106/historical_temperature_extension.json'
SHA = '0fbefbdf5722c4aa6505791680fab55b1eaeac797f5f47130d91f5305e0b2b45'
BASE_SHA = '314c461a6bc75e8e60499e4041f4d4b8b4ebf6d2eabd8d0e26677c8cf4af9c6c'
USER_PATH = 'execution_tracking/imagenet_exact18_user_20261106/ImageNet_RN50_user_historical_temperatures_20261104.json'
USER_SHA = 'cd70e2992e62684690d14d4b1680e0d8728589ca07d3cc5c699dd9b3d9c8b521'


def registry_extension():
    raw = PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('ImageNet historical extension SHA changed')
    value = json.loads(raw)
    if (value.get('schema') != 'IMAGENET_EXACT18_USER_HISTORICAL_TEMPERATURE_EXTENSION_V1'
            or value.get('old72_overwritten') is not False
            or value.get('frozen72_registry_sha256') != BASE_SHA
            or value.get('counts') != {'adopted': 18}):
        raise ValueError('Invalid ImageNet exact18 extension metadata')
    base = ROOT / 'execution_tracking/historical_temperature_registry_20261030.json'
    if hashlib.sha256(base.read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError('Frozen historical72 registry changed')
    user_raw = (ROOT / USER_PATH).read_bytes()
    if hashlib.sha256(user_raw).hexdigest() != USER_SHA:
        raise ValueError('ImageNet direct-user source SHA changed')
    user = json.loads(user_raw)
    if (user.get('schema') != 'IMAGENET_RN50_DIRECT_USER_HISTORICAL_TEMPERATURE18_V1'
            or user.get('dataset') != 'imagenet' or user.get('backbone') != 'RN50'
            or user.get('known_exact_keys') != 18
            or user.get('shots') != [1, 2, 4, 8, 16, 32] or user.get('seeds') != [1, 2, 3]
            or user.get('value_provenance') != 'direct_human_user_statement_in_current_thread'
            or user.get('ViT_P2_explicit_RN50_fixed_temperature_transfer') is not True):
        raise ValueError('Wrong ImageNet direct-user source identity')
    rows = {}
    for row in value['exact_backbone_records']:
        key = (row['dataset'], row['shot'], row['seed'], row['backbone'])
        shot, seed = row['shot'], row['seed']
        if (key in rows or isinstance(shot, bool) or isinstance(seed, bool)
                or not isinstance(shot, int) or not isinstance(seed, int)
                or shot not in [1, 2, 4, 8, 16, 32] or seed not in [1, 2, 3]
                or row.get('temperature') != .9 or isinstance(row.get('temperature'), bool)
                or row.get('status') != 'user_supplied_direct_historical_temperature'
                or row.get('value_verified') is not True
                or row.get('original_run_binding_independently_verified') is not False
                or row.get('historical_raw_logs_independently_verified') is not False
                or row.get('source') != {'path': USER_PATH, 'sha256': USER_SHA,
                       'json_pointer': '/temperatures_by_shot/%d/%d' % (shot, seed - 1)}
                or user['temperatures_by_shot'][str(shot)][seed - 1] != .9):
            raise ValueError('Invalid ImageNet historical key/value/source pointer')
        rows[key] = row
    expected = {('imagenet', s, z, 'RN50') for s in [1, 2, 4, 8, 16, 32] for z in [1, 2, 3]}
    if set(rows) != expected:
        raise ValueError('ImageNet extension must contain precisely18 RN50 keys')
    return rows, SHA, PATH
