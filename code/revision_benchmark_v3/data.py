"""Identity-preserving manifests, feature banks and shared epoch sampling."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path, PurePosixPath


CIFAR_FULL_ID_SPLIT_NAMESPACE = 'LA_CIFAR10_FULL_ID_RESERVE_V1'
CALTECH_BA_AT_MOST_SHOT = 'BA_at_most_shot'
CALTECH_BA_SAMPLING_VERSION = 'CALTECH_BA_AT_MOST_SHOT_V1_20261031'
CALTECH_BA_SAMPLING_DESCRIPTION = 'keep_source_train_order_if_below_requested_else_python_random_sample_class_label_order'


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _relative_id(value):
    value = str(value).replace('\\', '/')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or not path.parts or not value or ':' in value:
        raise ValueError('Image IDs must be nonempty relative paths within the dataset')
    return path.as_posix()


def create_manifest(split_path, image_root, dataset, shot, support_seed,
                    include_validation=False, calibration_per_class=None,
                    calibration_seed=20261030, sampling_policy='exact'):
    """Sample once from a fixed full train pool; no historical-seed identity claim."""
    if isinstance(shot, bool) or int(shot) != shot or shot < 1:
        raise ValueError('shot must be a positive integer')
    _check_sampling_policy(dataset,sampling_policy)
    if sampling_policy == 'Flowers102_at_most_shot_original_split_v1':
        raise ValueError('The Flowers policy requires the exact frozen source index, not a Zhou input')
    split_path, image_root = Path(split_path), Path(image_root)
    source = json.loads(split_path.read_text(encoding='utf-8'))
    groups, classnames, partitions = defaultdict(list), {}, {}
    for partition in ('train', 'val', 'test'):
        rows, seen = [], set()
        for row in source.get(partition, []):
            image_id, label, classname = _relative_id(row[0]), int(row[1]), str(row[2])
            if image_id in seen:
                raise ValueError('Duplicate image in ' + partition + ': ' + image_id)
            seen.add(image_id)
            if label in classnames and classnames[label] != classname:
                raise ValueError('Inconsistent class-name mapping')
            classnames[label] = classname
            rows.append({'id': image_id, 'label': label})
        partitions[partition] = rows
    labels = sorted(classnames)
    if labels != list(range(len(labels))):
        raise ValueError('Class labels must be contiguous from zero')
    for first, second in (('train', 'test'), ('train', 'val'), ('val', 'test')):
        if {r['id'] for r in partitions[first]} & {r['id'] for r in partitions[second]}:
            raise ValueError('Overlapping source partitions: ' + first + '/' + second)
    for row in partitions['train']:
        groups[row['label']].append(row)
    rng, support = random.Random(int(support_seed)), []
    for label in labels:
        if len(groups[label]) < shot:
            if sampling_policy != CALTECH_BA_AT_MOST_SHOT or not groups[label]:
                raise ValueError('Insufficient support images in class ' + str(label))
            support.extend(groups[label])
        else:
            support.extend(rng.sample(groups[label], int(shot)))
    for row in support + partitions['test']:
        if not (image_root/row['id']).is_file():
            raise FileNotFoundError(image_root/row['id'])
    manifest = {
        'schema': 'LA_SHARED_MANIFEST_V1', 'dataset': str(dataset), 'shot': int(shot),
        'support_seed': int(support_seed), 'support_seed_is_new_plan': True,
        'sampling': 'python_random_class_label_order_source_train_row_order',
        'split_sha256': file_sha256(split_path), 'image_root': str(image_root),
        'classnames': [classnames[k] for k in labels], 'support': support,
        'test': partitions['test'], 'source_partition_counts': {k: len(v) for k, v in partitions.items()}
    }
    _record_sampling_policy(manifest,groups,sampling_policy)
    # Identity hash excludes machine-specific root paths.
    manifest['identity_hash'] = canonical_hash({k: v for k, v in manifest.items() if k != 'image_root'})
    # Deliberately leave the legacy default dictionary and its identity unchanged.
    if include_validation or calibration_per_class is not None:
        for row in partitions['val']:
            if not (image_root/row['id']).is_file():
                raise FileNotFoundError(image_root/row['id'])
        manifest['validation'] = partitions['val']
        if calibration_per_class is not None:
            calibration, unused = stratified_calibration(partitions['val'], len(labels),
                                                         calibration_per_class, calibration_seed)
            manifest.update(calibration=calibration, unused_validation=unused,
                            calibration_seed=int(calibration_seed),
                            calibration_per_class=int(calibration_per_class))
        _refresh_identity(manifest)
    return manifest


def _check_sampling_policy(dataset,policy):
    if policy == 'Flowers102_at_most_shot_original_split_v1':
        if dataset != 'oxford_flowers': raise ValueError('Flowers input policy is dataset-specific')
        return
    if policy not in ('exact',CALTECH_BA_AT_MOST_SHOT):
        raise ValueError('Unknown explicit support sampling policy')
    if policy == CALTECH_BA_AT_MOST_SHOT and dataset != 'caltech101':
        raise ValueError('BA_at_most_shot is explicitly authorized only for Caltech101')


def _record_sampling_policy(manifest,groups,policy):
    """Leave every exact-policy manifest byte-for-byte compatible with S3."""
    if policy == 'exact':return
    c=len(manifest['classnames']);shot=manifest['shot']
    source_counts=[len(groups[label]) for label in range(c)]
    effective=[min(shot,n) for n in source_counts]
    manifest.update(sampling_policy=policy,sampling_policy_version=CALTECH_BA_SAMPLING_VERSION,
        sampling=CALTECH_BA_SAMPLING_DESCRIPTION,requested_shot=shot,
        effective_per_class_counts=effective,realN=len(manifest['support']),
        source_train_per_class_counts=source_counts,source_split_sha256=manifest['split_sha256'],
        support_source_partition='train',support_replacement=False,validation_test_used_for_support=False,
        support_id_label_sha256=canonical_hash([[r['id'],r['label']] for r in manifest['support']]),
        sampling_authorization={'scope':'caltech101_only','user_instruction':'Caltech 的采样规则 和BA一致即可',
            'explicit_policy_selection_required':True,'other_datasets_unchanged':True},
        sampling_limitations='BA at-most-shot branch/count alignment; not a claim of historical BA per-run IDs/cache/loader equivalence.')


def _validate_support_sampling_policy(manifest):
    """Validate the explicit Caltech cap contract without weakening exact defaults."""
    policy=manifest.get('sampling_policy','exact')
    if policy == 'Flowers102_at_most_shot_original_split_v1':
        from .flowers_exact_input import validate_manifest_policy
        return validate_manifest_policy(manifest)
    _check_sampling_policy(manifest.get('dataset'),policy)
    if policy == 'exact':
        if any(k in manifest for k in ('sampling_policy_version','effective_per_class_counts','source_train_per_class_counts','realN')):
            raise ValueError('Caltech at-most-shot metadata requires its explicit sampling_policy')
        return {}
    c=len(manifest['classnames']);shot=manifest.get('shot')
    if (manifest.get('training_regime')=='full_ID' or isinstance(shot,bool)
            or not isinstance(shot,int) or shot<1 or manifest.get('requested_shot')!=shot
            or isinstance(manifest.get('requested_shot'),bool)
            or manifest.get('sampling_policy_version')!=CALTECH_BA_SAMPLING_VERSION
            or manifest.get('sampling')!=CALTECH_BA_SAMPLING_DESCRIPTION):
        raise ValueError('Invalid explicit Caltech requested-shot/sampling-version contract')
    source_counts=manifest.get('source_train_per_class_counts')
    if (not isinstance(source_counts,list) or len(source_counts)!=c
            or any(isinstance(n,bool) or not isinstance(n,int) or n<1 for n in source_counts)
            or sum(source_counts)!=manifest.get('source_partition_counts',{}).get('train')):
        raise ValueError('Caltech source training class counts are missing or inconsistent')
    expected=[min(shot,n) for n in source_counts]
    recorded=manifest.get('effective_per_class_counts')
    actual=[sum(r['label']==label for r in manifest['support']) for label in range(c)]
    split_sha=manifest.get('split_sha256')
    auth=manifest.get('sampling_authorization',{})
    if (recorded!=expected or any(isinstance(n,bool) or not isinstance(n,int) for n in recorded) or actual!=expected
            or isinstance(manifest.get('realN'),bool) or manifest.get('realN')!=len(manifest['support']) or sum(expected)!=manifest.get('realN')
            or not isinstance(split_sha,str) or len(split_sha)!=64
            or any(ch not in '0123456789abcdef' for ch in split_sha)
            or manifest.get('source_split_sha256')!=split_sha
            or manifest.get('support_source_partition')!='train' or manifest.get('support_replacement') is not False
            or manifest.get('validation_test_used_for_support') is not False
            or auth.get('scope')!='caltech101_only' or auth.get('explicit_policy_selection_required') is not True
            or auth.get('user_instruction')!='Caltech 的采样规则 和BA一致即可'
            or manifest.get('support_id_label_sha256')!=canonical_hash([[r['id'],r['label']] for r in manifest['support']])):
        raise ValueError('Caltech at-most-shot metadata/actual support identities disagree')
    return {'sampling_policy':policy,'requested_shot':shot,'effective_per_class_counts':expected,
            'realN':manifest['realN'],'source_split_sha256':split_sha}


def _refresh_identity(manifest):
    manifest['identity_hash'] = canonical_hash({k: v for k, v in manifest.items()
                                              if k not in ('image_root', 'identity_hash')})
    return manifest


def stratified_calibration(rows, n_classes, per_class, seed):
    """One deterministic, class-stratified subset; preserve original source order."""
    if isinstance(per_class, bool) or int(per_class) != per_class or per_class < 1:
        raise ValueError('calibration_per_class must be a positive integer')
    groups = defaultdict(list)
    for row in rows:
        groups[row['label']].append(row['id'])
    rng, chosen = random.Random(int(seed)), set()
    for label in range(n_classes):
        if len(groups[label]) < per_class:
            raise ValueError('Insufficient validation examples in class ' + str(label))
        chosen.update(rng.sample(groups[label], int(per_class)))
    return ([dict(r) for r in rows if r['id'] in chosen],
            [dict(r) for r in rows if r['id'] not in chosen])


def stratified_hash_reserve(rows,n_classes,per_class,split_seed):
    """Classwise SHA256 rank selection, independent of source annotation order.

    Digest ties use the literal stable ID as an explicit deterministic tie-break.
    Both returned lists preserve their original source row order.
    """
    if isinstance(per_class,bool) or not isinstance(per_class,int) or per_class < 1:
        raise ValueError('validation_per_class must be a positive integer')
    groups,chosen = defaultdict(list),set()
    for row in rows:
        groups[row['label']].append(row['id'])
    for label in range(n_classes):
        if len(groups[label]) < per_class:
            raise ValueError('Insufficient full-ID training pool in class '+str(label))
        ordered = sorted(groups[label],key=lambda image_id:(
            canonical_hash([CIFAR_FULL_ID_SPLIT_NAMESPACE,int(split_seed),image_id]),image_id))
        chosen.update(ordered[:per_class])
    return ([dict(r) for r in rows if r['id'] in chosen],
            [dict(r) for r in rows if r['id'] not in chosen])


def create_full_id_manifest(index_path, image_root, dataset='cifar10',
                            split_seed=20261029, validation_per_class=500,
                            calibration_per_class=100, calibration_seed=20261030,
                            training_seed=None, expected_counts=(50000, 10000),
                            check_files=True):
    """Split an explicitly indexed full ID train pool, never infer it from shot names.

    Input is LA_SOURCE_INDEX_V1, created from actual local source metadata. Rows
    carry stable IDs, integer labels and optional storage locators. No image is
    decoded here. CIFAR's official 50k pool becomes 45k train + 5k held-out;
    calibration is a 1k subset of the held-out pool, never an extra train subset.
    """
    index_path, image_root = Path(index_path), Path(image_root)
    if training_seed is not None:
        raise ValueError('A physical full-ID bank is shared across training seeds; training_seed must be None')
    source = json.loads(index_path.read_text(encoding='utf-8'))
    if source.get('schema') != 'LA_SOURCE_INDEX_V1' or source.get('dataset') != dataset:
        raise ValueError('Explicit matching LA_SOURCE_INDEX_V1 is required')
    classnames = source['classnames']
    train, test = source['train'], source['test']
    if expected_counts is not None and (len(train), len(test)) != tuple(expected_counts):
        raise ValueError('Source train/test counts do not match the declared full-ID regime')
    if source.get('val'):
        raise ValueError('Full-ID split must originate from the unsplit train pool')
    for rows in (train, test):
        for row in rows:
            _relative_id(row['id'])
            if isinstance(row['label'], bool) or not isinstance(row['label'], int) or not 0 <= row['label'] < len(classnames):
                raise ValueError('Invalid source label')
            if check_files:
                storage = row.get('storage', {'kind':'image', 'path':row['id']})
                if storage['kind'] == 'image' and not (image_root/_relative_id(storage['path'])).is_file():
                    raise FileNotFoundError(image_root/storage['path'])
    train_ids, test_ids = [r['id'] for r in train], [r['id'] for r in test]
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids) or set(train_ids) & set(test_ids):
        raise ValueError('Source IDs repeat or overlap')
    validation,support = stratified_hash_reserve(train,len(classnames),validation_per_class,split_seed)
    selected,_ = stratified_calibration(sorted(validation,key=lambda r:r['id']),len(classnames),
                                        calibration_per_class,calibration_seed)
    calibration_ids = {r['id'] for r in selected}
    calibration = [dict(r) for r in validation if r['id'] in calibration_ids]
    unused = [dict(r) for r in validation if r['id'] not in calibration_ids]
    result = {'schema':'LA_FULL_ID_MANIFEST_V1', 'dataset':dataset,
              'training_regime':'full_ID', 'shot':None, 'support_seed':None,
              'training_seed':None, 'physical_bank_training_seed_independent':True,
              'split_seed':int(split_seed),
              'calibration_seed':int(calibration_seed),
              'validation_per_class':int(validation_per_class),
              'calibration_per_class':int(calibration_per_class),
              'sampling':'classwise_SHA256_reserve_fixed_calibration_source_order_preserved',
              'split_rule':{'namespace':CIFAR_FULL_ID_SPLIT_NAMESPACE,
                            'ranking':'canonical_hash([namespace,split_seed,id]) ascending; literal ID tie-break',
                            'reserve':'first_validation_per_class_in_each_class',
                            'output_order':'original_source_row_order',
                            'calibration':'python_random_on_ID_sorted_reserve_per_class_then_original_source_order'},
              'split_sha256':file_sha256(index_path), 'image_root':str(image_root),
              'source_index_schema':source['schema'], 'source_provenance':source.get('provenance', {}),
              'classnames':list(classnames), 'support':support, 'validation':validation,
              'calibration':calibration, 'unused_validation':unused, 'test':[dict(r) for r in test],
              'source_partition_counts':{'train':len(train), 'val':0, 'test':len(test)}}
    return _refresh_identity(result)


def validate_manifest(manifest):
    """Validate IDs, labels, partition relationships and the root-independent hash."""
    expected = canonical_hash({k:v for k,v in manifest.items() if k not in ('image_root','identity_hash')})
    if manifest.get('identity_hash') != expected:
        raise ValueError('Manifest identity hash mismatch')
    c = len(manifest['classnames'])
    if c < 1 or any(not isinstance(v,str) or not v.strip() for v in manifest['classnames']):
        raise ValueError('Display class names must be nonempty strings')
    if 'class_ids' in manifest and (len(manifest['class_ids'])!=c
            or len(set(manifest['class_ids']))!=c
            or any(not isinstance(v,str) or not v for v in manifest['class_ids'])):
        raise ValueError('Class identity IDs must be unique and align with integer labels')
    identities = {}
    for partition in ('support','test','validation','calibration','unused_validation'):
        rows = manifest.get(partition, [])
        ids = []
        for row in rows:
            ids.append(_relative_id(row['id']))
            if isinstance(row['label'], bool) or not isinstance(row['label'], int) or not 0 <= row['label'] < c:
                raise ValueError('Invalid label in ' + partition)
        if len(ids) != len(set(ids)):
            raise ValueError('Repeated ID in ' + partition)
        identities[partition] = {r['id']:r['label'] for r in rows}
    for a,b in (('support','test'),('support','validation'),('test','validation')):
        if set(identities[a]) & set(identities[b]):
            raise ValueError('Overlapping partitions: ' + a + '/' + b)
    for subset in ('calibration','unused_validation'):
        if any(identities['validation'].get(k) != v for k,v in identities[subset].items()):
            raise ValueError(subset + ' is not an ID/label subset of validation')
    if set(identities['calibration']) & set(identities['unused_validation']):
        raise ValueError('Calibration and unused validation overlap')
    if 'unused_validation' in manifest and set(identities['calibration']) | set(identities['unused_validation']) != set(identities['validation']):
        raise ValueError('Validation is not exactly calibration plus unused validation')
    if manifest.get('training_regime') == 'full_ID':
        if manifest.get('shot') is not None:
            raise ValueError('full_ID must declare shot=null')
        if manifest.get('training_seed') is not None:
            raise ValueError('Physical full-ID bank may not bind a training seed')
    _validate_support_sampling_policy(manifest)
    return {name:len(value) for name,value in identities.items()}


def create_manifest_from_index(index_path, image_root, dataset, shot, support_seed,
                               include_validation=False, calibration_per_class=None,
                               calibration_seed=20261030, sampling_policy='exact'):
    """Few-shot sampling from a metadata-derived native index (no invented IDs)."""
    if sampling_policy == 'Flowers102_at_most_shot_original_split_v1':
        from .flowers_exact_input import create_manifest_from_exact_index
        return create_manifest_from_exact_index(index_path,image_root,dataset,shot,support_seed,
            include_validation=include_validation,calibration_per_class=calibration_per_class,calibration_seed=calibration_seed)
    source = json.loads(Path(index_path).read_text(encoding='utf-8'))
    if source.get('schema') != 'LA_SOURCE_INDEX_V1' or source.get('dataset') != dataset:
        raise ValueError('Source index dataset/schema mismatch')
    if isinstance(shot, bool) or int(shot) != shot or shot < 1:
        raise ValueError('shot must be a positive integer')
    _check_sampling_policy(dataset,sampling_policy)
    if sampling_policy == CALTECH_BA_AT_MOST_SHOT:
        source_ids={}
        for partition in ('train','val','test'):
            rows=source.get(partition,[]);ids=[_relative_id(r['id']) for r in rows]
            if len(ids)!=len(set(ids)):
                raise ValueError('Repeated Caltech source ID in '+partition)
            for row in rows:
                if isinstance(row['label'],bool) or not isinstance(row['label'],int) or not 0<=row['label']<len(source['classnames']):
                    raise ValueError('Invalid Caltech source class label')
            source_ids[partition]=set(ids)
        for first,second in (('train','val'),('train','test'),('val','test')):
            if source_ids[first]&source_ids[second]:
                raise ValueError('Overlapping Caltech source partitions: '+first+'/'+second)
    groups, selected = defaultdict(list), []
    for row in source['train']:
        groups[row['label']].append(row)
    rng = random.Random(int(support_seed))
    for label in range(len(source['classnames'])):
        if len(groups[label]) < shot:
            if sampling_policy != CALTECH_BA_AT_MOST_SHOT or not groups[label]:
                raise ValueError('Insufficient source examples in class ' + str(label))
            selected.extend(dict(r) for r in groups[label])
        else:
            selected.extend(dict(r) for r in rng.sample(groups[label], int(shot)))
    result = {'schema':'LA_INDEXED_MANIFEST_V1','dataset':dataset,'shot':int(shot),
              'support_seed':int(support_seed),'support_seed_is_new_plan':True,
              'sampling':'python_random_class_label_order_source_train_row_order',
              'split_sha256':file_sha256(index_path),'image_root':str(image_root),
              'classnames':source['classnames'],'support':selected,'test':source['test'],
              'source_partition_counts':{k:len(source.get(k,[])) for k in ('train','val','test')},
              'source_provenance':source.get('provenance',{})}
    _record_sampling_policy(result,groups,sampling_policy)
    if 'class_ids' in source:
        result['class_ids'] = list(source['class_ids'])
    if include_validation or calibration_per_class is not None:
        result['validation'] = source.get('val',[])
    if calibration_per_class is not None:
        cal,unused = stratified_calibration(result['validation'],len(source['classnames']),calibration_per_class,calibration_seed)
        result.update(calibration=cal,unused_validation=unused,
                      calibration_seed=int(calibration_seed),calibration_per_class=int(calibration_per_class))
    _refresh_identity(result)
    validate_manifest(result)
    return result


def _stream_seed(seed, epoch, stream):
    raw = f'LA_SHARED_BATCH_V1:{int(seed)}:{int(epoch)}:{stream}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:16], 'big')


def epoch_plan(n_support, n_augmentations, batch_size, epoch, batch_seed, augmentation_seed):
    """Each original once, one view each, deterministic order, retained tail."""
    for name, value in [('n_support', n_support), ('n_augmentations', n_augmentations), ('batch_size', batch_size)]:
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(name + ' must be a positive integer')
    order = list(range(n_support))
    random.Random(_stream_seed(batch_seed, epoch, 'order')).shuffle(order)
    view_rng = random.Random(_stream_seed(augmentation_seed, epoch, 'views'))
    views = [view_rng.randrange(n_augmentations) for _ in range(n_support)]
    return [[(i, views[i]) for i in order[start:start + batch_size]]
            for start in range(0, n_support, batch_size)]


def validate_bank(bank):
    """Reject incomplete banks; legacy flat caches require explicit conversion."""
    import torch
    required = ('schema', 'manifest', 'support_features', 'support_labels', 'test_features',
                'test_labels', 'text_prototypes', 'logit_scale', 'metadata')
    missing = [k for k in required if k not in bank]
    if missing:
        raise ValueError('Missing bank fields: ' + ', '.join(missing))
    if bank['schema'] != 'LA_SHARED_BANK_V1':
        raise ValueError('Unsupported bank schema')
    manifest = bank['manifest']
    validate_manifest(manifest)
    expected_hash = canonical_hash({k: v for k, v in manifest.items() if k not in ('image_root', 'identity_hash')})
    if manifest['identity_hash'] != expected_hash:
        raise ValueError('Manifest identity hash mismatch')
    x, y, xt, yt, w = [bank[k] for k in ('support_features', 'support_labels', 'test_features', 'test_labels', 'text_prototypes')]
    if x.ndim != 3 or xt.ndim != 2 or w.ndim != 2 or y.ndim != 1 or yt.ndim != 1:
        raise ValueError('Expected [N,A,d], [N], [Nt,d], [Nt], [C,d]')
    n, a, d = x.shape
    c = len(manifest['classnames'])
    if n != len(manifest['support']) or xt.shape != (len(manifest['test']), d) or w.shape != (c, d):
        raise ValueError('Feature/identity/class dimensions do not agree')
    if y.shape[0] != n or yt.shape[0] != xt.shape[0] or a < 1:
        raise ValueError('Label/augmentation dimensions do not agree')
    if y.dtype != torch.int64 or yt.dtype != torch.int64:
        raise ValueError('Labels must be int64')
    for tensor in (x, xt, w):
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError('Public features must be finite unnormalized float32')
        if (tensor.norm(dim=-1) == 0).any():
            raise ValueError('Zero-norm features are not allowed')
    if y.cpu().tolist() != [r['label'] for r in manifest['support']] or yt.cpu().tolist() != [r['label'] for r in manifest['test']]:
        raise ValueError('Labels are not aligned with image identities')
    support_ids = [r['id'] for r in manifest['support']]
    test_ids = [r['id'] for r in manifest['test']]
    if len(set(support_ids)) != n or len(set(test_ids)) != len(test_ids) or set(support_ids) & set(test_ids):
        raise ValueError('Image IDs overlap or repeat')
    if xt.shape[0] == 0:
        raise ValueError('Test features must be nonempty')
    if set(y.cpu().tolist()) != set(range(c)) or min(yt.cpu().tolist()) < 0 or max(yt.cpu().tolist()) >= c:
        raise ValueError('Invalid or missing class labels')
    shot = manifest.get('shot')
    counts = torch.bincount(y.cpu(), minlength=c)
    if manifest.get('training_regime') == 'full_ID':
        if shot is not None:
            raise ValueError('Full-ID bank must not claim a shot count')
    else:
        if isinstance(shot, bool) or not isinstance(shot, int) or shot < 1:
            raise ValueError('Manifest shot must be a positive integer')
        if manifest.get('sampling_policy') in (CALTECH_BA_AT_MOST_SHOT,'Flowers102_at_most_shot_original_split_v1'):
            _validate_support_sampling_policy(manifest)
        elif n != c*shot or not bool((counts == shot).all()):
            raise ValueError('Every class must contain exactly the declared shot count')
    for partition in ('validation','calibration'):
        key = partition + '_features'
        if key in bank or partition + '_labels' in bank:
            features, labels = bank[key], bank[partition + '_labels']
            rows = manifest.get(partition, [])
            if features.shape != (len(rows), d) or labels.shape != (len(rows),) or labels.dtype != torch.int64:
                raise ValueError('Invalid ' + partition + ' feature/label dimensions')
            if features.dtype != torch.float32 or not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
                raise ValueError('Invalid ' + partition + ' features')
            if labels.cpu().tolist() != [r['label'] for r in rows]:
                raise ValueError(partition + ' labels do not align with IDs')
    if 'calibration_features' in bank and 'validation_features' in bank:
        positions = {r['id']:i for i,r in enumerate(manifest['validation'])}
        indices = [positions[r['id']] for r in manifest['calibration']]
        if not torch.allclose(bank['calibration_features'],bank['validation_features'][indices],rtol=2e-4,atol=3e-5):
            raise ValueError('Calibration features disagree with the same validation IDs')
    pool = bank.get('text_template_features', bank.get('text_pool'))
    if 'text_pool' in bank and 'text_template_features' in bank:
        raise ValueError('Store only text_template_features, not a duplicate text_pool alias')
    if pool is not None:
        if pool.ndim != 3 or pool.shape[0] != c or pool.shape[2] != d or pool.shape[1] < 1:
            raise ValueError('Text template features must have shape [C,T,d]')
        if pool.dtype != torch.float32 or not torch.isfinite(pool).all() or (pool.norm(dim=-1) == 0).any():
            raise ValueError('Text template features must be nonzero finite float32')
        if len(bank.get('text_templates', [])) != pool.shape[1]:
            raise ValueError('Template strings and feature pool disagree')
        if not torch.allclose(w, pool.mean(dim=1), rtol=1e-5, atol=1e-6):
            raise ValueError('Text prototypes must be raw template means')
    scale = float(bank['logit_scale'])
    if not (0 < scale < float('inf')):
        raise ValueError('logit_scale must be the finite positive exponentiated scale')
    return {'N_support': n, 'N_aug_bank': n*a, 'N_test': xt.shape[0], 'C': c, 'd': d,
            'declared_shot': shot, 'min_support_per_class': int(counts.min()),
            'max_support_per_class': int(counts.max()),
            'manifest_identity_hash': manifest['identity_hash'],**_validate_support_sampling_policy(manifest)}


def iter_bank_partition(index_path, partition, verify_hashes=True):
    """Yield bounded feature shards; this does not make a tensor runner streaming."""
    import torch
    index_path = Path(index_path)
    index = json.loads(index_path.read_text(encoding='utf-8'))
    if index.get('schema') != 'LA_SHARDED_BANK_V1':
        raise ValueError('Expected LA_SHARDED_BANK_V1 index')
    validate_manifest(index['manifest'])
    rows, offset = index['manifest'][partition], 0
    for shard in index['partitions'][partition]:
        path = index_path.parent/_relative_id(shard['path'])
        if verify_hashes and file_sha256(path) != shard['sha256']:
            raise ValueError('Shard SHA256 mismatch: ' + str(path))
        value = torch.load(path, map_location='cpu', weights_only=True)
        ids = [r['id'] for r in rows[offset:offset+shard['n_originals']]]
        labels = [r['label'] for r in rows[offset:offset+shard['n_originals']]]
        if value['sample_ids'] != ids or value['labels'].dtype != torch.int64 or value['labels'].tolist() != labels:
            raise ValueError('Shard ID/label alignment mismatch')
        features = value['features']
        expected_ndim = 3 if partition == 'support' else 2
        if features.ndim != expected_ndim or len(features) != len(ids) or features.dtype != torch.float32 or not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
            raise ValueError('Invalid shard features')
        offset += len(ids)
        yield value
    if offset != len(rows):
        raise ValueError('Shard partition is incomplete')


def validate_sharded_index(index_path, verify_shard_hashes=False):
    """Validate header and declared shapes without materializing the train cache.

    Optional SHA verification reads shard bytes. iter_bank_partition also verifies
    payload values and identities as shards are consumed. Neither trains models.
    """
    import torch
    index_path = Path(index_path)
    index = json.loads(index_path.read_text(encoding='utf-8'))
    if index.get('schema') != 'LA_SHARDED_BANK_V1':
        raise ValueError('Unsupported sharded bank schema')
    manifest = index['manifest']
    validate_manifest(manifest)
    header_path = index_path.parent/_relative_id(index['header']['path'])
    if file_sha256(header_path) != index['header']['sha256']:
        raise ValueError('Header SHA256 mismatch')
    header = torch.load(header_path,map_location='cpu',weights_only=True)
    if header.get('schema') != 'LA_SHARDED_BANK_HEADER_V1' or header['manifest'] != manifest or header['metadata'] != index['metadata']:
        raise ValueError('Sharded header/index identity mismatch')
    c,d,a = len(manifest['classnames']),int(index['feature_dimension']),int(index['augmentations'])
    if d < 1 or a < 1:
        raise ValueError('Invalid feature/augmentation dimensions')
    text,pool = header['text_prototypes'],header['text_template_features']
    if (text.shape != (c,d) or pool.ndim != 3 or pool.shape[0] != c or pool.shape[2] != d
            or pool.shape[1] < 1 or len(header['text_templates']) != pool.shape[1]):
        raise ValueError('Invalid sharded text pool dimensions')
    for value in (text,pool):
        if value.dtype != torch.float32 or not torch.isfinite(value).all() or (value.norm(dim=-1)==0).any():
            raise ValueError('Invalid sharded text values')
    if not torch.allclose(text,pool.mean(1),rtol=1e-5,atol=1e-6):
        raise ValueError('Sharded text prototypes disagree with raw means')
    if not 0 < float(header['logit_scale']) < float('inf'):
        raise ValueError('Invalid sharded logit scale')
    seen = set()
    for partition in ('support','test','validation','calibration'):
        rows = manifest.get(partition,[])
        shards = index['partitions'].get(partition,[])
        total = 0
        for row in shards:
            relative = _relative_id(row['path'])
            if relative in seen or not isinstance(row['n_originals'],int) or row['n_originals'] < 1:
                raise ValueError('Repeated shard path or invalid row count')
            seen.add(relative)
            expected = [row['n_originals'],a,d] if partition=='support' else [row['n_originals'],d]
            if row['shape'] != expected:
                raise ValueError('Shard declared shape mismatch')
            path = index_path.parent/relative
            if not path.is_file() or path.stat().st_size != row['bytes']:
                raise ValueError('Shard missing or size mismatch')
            if verify_shard_hashes and file_sha256(path) != row['sha256']:
                raise ValueError('Shard SHA256 mismatch')
            total += row['n_originals']
        if total != len(rows):
            raise ValueError('Incomplete sharded partition: ' + partition)
    counts = [sum(r['label']==label for r in manifest['support']) for label in range(c)]
    shot = manifest.get('shot')
    if min(counts) < 1:
        raise ValueError('Missing support class')
    if manifest.get('training_regime') != 'full_ID':
        if manifest.get('sampling_policy') in (CALTECH_BA_AT_MOST_SHOT,'Flowers102_at_most_shot_original_split_v1'):
            _validate_support_sampling_policy(manifest)
        elif not isinstance(shot,int) or isinstance(shot,bool) or shot < 1 or counts != [shot]*c:
            raise ValueError('Sharded few-shot class counts disagree with shot')
    return {'N_support':len(manifest['support']),'N_aug_bank':len(manifest['support'])*a,
            'N_test':len(manifest['test']),'C':c,'d':d,'declared_shot':shot,
            'min_support_per_class':min(counts),'max_support_per_class':max(counts),
            'manifest_identity_hash':manifest['identity_hash'],'sharded':True,
            'tensor_runner_streaming_ready':False,**_validate_support_sampling_policy(manifest)}


def materialize_sharded_bank(index_path, *, max_feature_bytes):
    """Bound tensor feature bytes, not peak RAM; never implicit/streaming.

    Concatenation, labels, metadata and temporary shards add memory overhead.
    The caller must budget their process/GPU separately.
    """
    import torch
    index_path = Path(index_path)
    info = validate_sharded_index(index_path)
    index = json.loads(index_path.read_text(encoding='utf-8'))
    expected_bytes = sum(s['n_originals']*(index['augmentations'] if p=='support' else 1)*info['d']*4
                         for p,shards in index['partitions'].items() for s in shards)
    if isinstance(max_feature_bytes,bool) or not isinstance(max_feature_bytes,int) or max_feature_bytes < 1 or expected_bytes > max_feature_bytes:
        raise ValueError('Explicit feature materialization byte budget exceeded')
    header = torch.load(index_path.parent/_relative_id(index['header']['path']),map_location='cpu',weights_only=True)
    bank = {**header,'schema':'LA_SHARED_BANK_V1'}
    for partition in index['partitions']:
        if partition not in ('support','test','validation','calibration'):
            raise ValueError('Unknown sharded partition')
        chunks = list(iter_bank_partition(index_path,partition))
        if chunks:
            bank[partition+'_features'] = torch.cat([v['features'] for v in chunks])
            bank[partition+'_labels'] = torch.cat([v['labels'] for v in chunks])
        elif partition in ('validation','calibration'):
            bank[partition+'_features'] = torch.empty((0,info['d']),dtype=torch.float32)
            bank[partition+'_labels'] = torch.empty((0,),dtype=torch.int64)
        else:
            raise ValueError('Support and test partitions must be nonempty')
    validate_bank(bank)
    return bank
