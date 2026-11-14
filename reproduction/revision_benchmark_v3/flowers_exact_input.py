"""Exact Flowers102 original-split input extension; no training operator changes."""
import copy,hashlib,json,random
from collections import Counter
from .portable_paths import records_root, asset_path
from pathlib import Path

ROOT=records_root(Path(__file__).resolve().parents[1])
INPUT=ROOT/'execution_tracking/flowers_exact_input_v1'
POLICY='Flowers102_at_most_shot_original_split_v1'
INDEX_SHA='7bbef7ca969236047269d6cb01113dabc027b3ed0a12ba85321884847658939f'
ALLOW_SHA='bdab060901da0f58a52fe2e123b0433062596e54ed6ef0734ce4d9154aecf092'
ARCHIVE_SHA='3f525de4ec54943cc7894c79d2d1aca5c22e3976344cc7f2150742d2d0488e3e'
FLOWERS_AT_MOST32_COUNTS=(20, 30, 20, 28, 32, 22, 20, 32, 23, 22, 32, 32, 24, 24, 24, 20, 32, 32, 24, 28, 20, 30, 32, 21, 20, 20, 20, 32, 32, 32, 26, 22, 23, 20, 22, 32, 32, 28, 20, 32, 32, 30, 32, 32, 20, 32, 32, 32, 24, 32, 32, 32, 32, 30, 32, 32, 32, 32, 32, 32, 25, 28, 27, 26, 32, 30, 21, 27, 27, 31, 32, 32, 32, 32, 32, 32, 32, 32, 20, 32, 32, 32, 32, 32, 32, 29, 32, 32, 32, 32, 32, 32, 23, 32, 32, 32, 32, 32, 32, 24, 29, 24)

def _read(path,digest):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest: raise ValueError('Exact Flowers policy asset SHA changed')
    return json.loads(raw)

def frozen_index():return _read(INPUT/'oxford_flowers_source_index.json',INDEX_SHA)

def _strict_key(dataset,shot,seed):
    if (dataset!='oxford_flowers' or type(shot) is not int or shot not in (1,2,4,8,16,32)
            or type(seed) is not int or seed not in (1,2,3)):
        raise ValueError('Flowers policy is restricted to the frozen 18 shot/seed cells')

def _sample(source,shot,seed):
    groups={label:[] for label in range(102)}
    for row in source['train']:groups[row['label']].append(row)
    rng=random.Random(seed);rows=[]
    for label in range(102):
        group=groups[label]
        rows.extend(copy.deepcopy(group if len(group)<shot else rng.sample(group,shot)))
    return rows,[len(groups[k]) for k in range(102)]

def create_manifest_from_exact_index(index_path,image_root,dataset,shot,seed,*,include_validation,
                                    calibration_per_class,calibration_seed):
    from .data import _refresh_identity,stratified_calibration,canonical_hash
    _strict_key(dataset,shot,seed)
    source=_read(index_path,INDEX_SHA)
    if (include_validation is not True or type(calibration_per_class) is not int or calibration_per_class!=8
            or type(calibration_seed) is not int or calibration_seed!=20261030):
        raise ValueError('Flowers requires the frozen common-protocol auxiliary calibration budget 8/class and seed20261030')
    support,counts=_sample(source,shot,seed)
    calibration,unused=stratified_calibration(source['val'],102,8,calibration_seed)
    value=dict(schema='LA_INDEXED_MANIFEST_V1',dataset=dataset,shot=shot,support_seed=seed,
        support_seed_is_new_plan=True,sampling='keep_source_train_order_if_below_requested_else_python_random_sample_class_label_order',
        sampling_policy=POLICY,sampling_policy_version='FLOWERS102_EXACT_ORIGINAL_SPLIT_AT_MOST_V1_20261103',
        requested_shot=shot,source_train_per_class_counts=counts,effective_per_class_counts=[min(shot,n) for n in counts],
        realN=len(support),split_sha256=INDEX_SHA,source_split_sha256=INDEX_SHA,image_root=str(image_root),
        original_zhou_split_sha256='2f50c42fc1a17ca13c271cb4269b1347bdb43d2be672e34f74a4e4cbfbcca794',
        classnames=copy.deepcopy(source['classnames']),support=support,test=copy.deepcopy(source['test']),
        validation=copy.deepcopy(source['val']),calibration=calibration,unused_validation=unused,
        calibration_seed=calibration_seed,calibration_per_class=8,
        source_partition_counts={k:len(source[k]) for k in ('train','val','test')},
        support_source_partition='train',support_replacement=False,validation_test_used_for_support=False,
        support_id_label_sha256=canonical_hash([[r['id'],r['label']] for r in support]),
        exact_original_split_duplicate_policy='FLOWERS102_EXACT_ORIGINAL_SPLIT_DUPLICATE_ALLOWLIST_V1',
        exact_duplicate_allowlist_sha256=ALLOW_SHA,source_archive_sha256=ARCHIVE_SHA,
        sampling_authorization=dict(scope='oxford_flowers_exact_source_index_18_cells',
            user_instruction='保留原划分，32-shot每类最多32张',explicit_policy_selection_required=True,other_datasets_unchanged=True),
        input_domain_extension_not_historical_balanced_reproduction=True,
        auxiliary_calibration_protocol='min(16,min_source_val_class_count)',
        auxiliary_calibration_used_for_P3_selection=False)
    return _refresh_identity(value)

def _row_core(row):
    # bind_manifest adds only these two derived fields after checking the raw bytes.
    return {k:v for k,v in row.items() if k not in ('image_identity_encoding','image_identity_bytes')}

def validate_manifest_policy(manifest):
    from .data import canonical_hash
    _strict_key(manifest.get('dataset'),manifest.get('shot'),manifest.get('support_seed'))
    expected=create_manifest_from_exact_index(INPUT/'oxford_flowers_source_index.json',manifest.get('image_root'),
        manifest['dataset'],manifest['shot'],manifest['support_seed'],include_validation=True,
        calibration_per_class=8,calibration_seed=20261030)
    for key,value in expected.items():
        if key in ('identity_hash','image_root'):continue
        actual=manifest.get(key)
        if key in ('support','test','validation','calibration','unused_validation'):
            if not isinstance(actual,list) or [_row_core(r) for r in actual]!=value:
                raise ValueError('Flowers original source rows/order/labels/bytes/storage changed: '+key)
        elif actual!=value or (isinstance(actual,bool) and not isinstance(value,bool)):
            raise ValueError('Flowers exact input metadata mismatch: '+key)
    if manifest.get('training_regime')=='full_ID':raise ValueError('Flowers policy cannot be full-ID')
    return dict(sampling_policy=POLICY,requested_shot=manifest['shot'],
        effective_per_class_counts=expected['effective_per_class_counts'],realN=expected['realN'],
        source_split_sha256=INDEX_SHA,input_domain_extension_not_historical_balanced_reproduction=True)

def verify_archive(image_root):
    from .data import file_sha256
    if file_sha256(Path(image_root)/'oxford_flowers-data.zip')!=ARCHIVE_SHA:
        raise ValueError('Flowers exact source archive SHA changed')

def validate_observed_duplicates(rows,roles,duplicates):
    source=frozen_index();allow=_read(INPUT/'duplicate_allowlist.json',ALLOW_SHA)
    table={r['id']:(partition,r) for partition in ('train','val','test') for r in source[partition]}
    role_partition={'support':'train','test':'test','validation':'val','calibration':'val','unused_validation':'val'}
    for row in rows:
        partition,expected=table.get(row['id'],(None,None))
        if (expected is None or row['label']!=expected['label'] or row['image_sha256']!=expected['image_sha256']
                or row['storage']!=expected['storage'] or row['image_identity_encoding']!='original_encoded_image_bytes'
                or type(row['image_identity_bytes']) is not int or row['image_identity_bytes']!=expected['storage']['bytes']
                or any(role_partition.get(role)!=partition for role in roles[row['id']])):
            raise ValueError('Flowers observed byte/ID/label/partition/storage differs from exact source index')
    by_sha={g['sha256']:g for g in allow['groups']}
    for group in duplicates:
        expected=by_sha.get(group['sha256'])
        if (expected is None or group['encoding']!=expected['encoding'] or len(group['ids'])<2
                or len(set(group['ids']))!=len(group['ids'])
                or not set(group['ids'])<={r['id'] for r in expected['rows']}
                or group['roles']!={i:roles[i] for i in group['ids']}):
            raise ValueError('Unapproved exact-byte duplicate group')
    # Audit keeps all observed duplicate groups; no row is removed or relabeled.
    return dict(policy='FLOWERS102_EXACT_ORIGINAL_SPLIT_DUPLICATE_ALLOWLIST_V1',allowlist_sha256=ALLOW_SHA,
        frozen_source_index_sha256=INDEX_SHA,source_duplicate_groups=4,cross_source_partition_groups=3,
        observed_duplicate_groups=len(duplicates),original_source_rows_preserved=True,
        user_instruction='保留原划分，32-shot每类最多32张',semantic_duplicates_checked=False)

def validate_saved_identity_audit(manifest):
    from .data import canonical_hash
    validate_manifest_policy(manifest)
    table={};roles={}
    for role in ('support','test','validation','calibration','unused_validation'):
        for row in manifest.get(role,[]):table[row['id']]=row;roles.setdefault(row['id'],[]).append(role)
    rows=list(table.values());groups={}
    for row in rows:groups.setdefault((row.get('image_identity_encoding'),row['image_sha256']),[]).append(row['id'])
    duplicates=[dict(encoding=k[0],sha256=k[1],ids=ids,roles={i:roles[i] for i in ids}) for k,ids in groups.items() if len(ids)>1]
    extension=validate_observed_duplicates(rows,roles,duplicates)
    expected=dict(schema='LA_ORIGINAL_BYTE_IDENTITY_AUDIT_V1',unique_IDs=len(rows),
        duplicate_distinct_ID_groups=duplicates,status='passed_preserved_user_authorized_exact_original_split_duplicates',
        decoding_or_model_execution_performed=False,reencoded_or_semantic_duplicates_checked=False,
        original_identity_table_sha256=canonical_hash([{k:r[k] for k in ('id','image_sha256','image_identity_encoding','image_identity_bytes')} for r in rows]),
        exact_original_split_duplicate_policy=extension)
    if manifest.get('original_byte_identity_audit')!=expected:raise ValueError('Flowers saved exact-byte audit does not match observed original rows')
    return expected
