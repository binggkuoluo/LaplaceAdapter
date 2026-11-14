"""Exact ImageNet original bytes/IDs with the user's sealed duplicate policy.

No sampling, label, probability, fitting, precision or posterior operator changes.
An incomplete/unsealed full227085 audit cannot authorize this input domain.
"""
from .portable_paths import records_root, asset_path
from pathlib import Path, PurePosixPath
from collections import defaultdict
import hashlib
import json

ROOT = records_root(Path(__file__).resolve().parents[1])
INPUT = ROOT/'execution_tracking/imagenet_original_duplicate_policy_v2'
INDEX = asset_path('LAPLACE_IMAGENET_INDEX', ROOT.parent/'assets/imagenet_source_index.json')
TRANSPORT = asset_path('LAPLACE_IMAGENET_TRANSPORT', ROOT.parent/'assets/transport_metadata_only_manifest.json')
INDEX_SHA = '30c3a2a8b158cf8c5e4d6c0ecf404bfeb6836bbb4a06c5dd9a17ea4dc4acd18a'
TRANSPORT_SHA = 'e5d1a2e965aa14c8ab72de72e05cf26354b28166f69d9968a8862f70868f5205'
USER_POLICY_SHA = 'c3d5a5802ec3e68ee95550ebb02c2a4a3fa747c6a362adb2b778461d92627837'
POLICY = 'IMAGENET_USER_KEEP_EXACT_ORIGINAL_SPLIT_DUPLICATES_V2'
STATUS = 'passed_preserved_user_authorized_exact_ImageNet_original_duplicates'
CELLS = ['shot%d_seed%d'%(s,z) for s in (1,2,4,8,16,32) for z in (1,2,3)]
_CACHE = {}


def _require(ok, message):
    if not ok: raise ValueError(message)


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*2**20),b''):h.update(b)
    return h.hexdigest()


def _canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _read(path, expected):
    raw=Path(path).read_bytes()
    _require(hashlib.sha256(raw).hexdigest()==expected,'ImageNet sealed asset SHA changed: '+str(path))
    return json.loads(raw)


def _safe_id(value):
    _require(isinstance(value,str) and value and '\\' not in value and ':' not in value,
             'Invalid ImageNet original ID')
    p=PurePosixPath(value)
    _require(not p.is_absolute() and '..' not in p.parts and str(p)==value,'Noncanonical ImageNet ID')
    return value


def _group_core(groups):
    """Exact source groups normalized only for dictionary/list presentation order."""
    result=[]
    for group in groups:
        members=[{k:r[k] for k in ['row_index','id','label','partition','support_cells']} for r in group['members']]
        result.append({'SHA256':group['SHA256'],'encoding':group['encoding'],
            'members':sorted(members,key=lambda x:x['id']),
            'cooccurring_cells':sorted([dict(x,IDs=sorted(x['IDs'])) for x in group['cooccurring_cells']],key=lambda x:x['cell_id']),
            'union_only_no_original_manifest_cooccurrence':group['union_only_no_original_manifest_cooccurrence'],
            'cross_label':group['cross_label'],'cross_partition':group['cross_partition']})
    return sorted(result,key=lambda x:x['SHA256'])


def groups_from_identity(rows):
    by_sha=defaultdict(list)
    for row in rows:by_sha[row['SHA256']].append(row)
    groups=[]
    for digest,members in by_sha.items():
        if len(members)<2:continue
        core=[{k:r[k] for k in ['row_index','id','label','partition','support_cells']} for r in members]
        cooccur=[]
        for cell in CELLS:
            present=[r for r in core if r['partition']=='test' or cell in r['support_cells']]
            if len(present)>1:cooccur.append({'cell_id':cell,'IDs':[r['id'] for r in present],
                'cross_label':len({r['label'] for r in present})>1,
                'cross_partition':len({r['partition'] for r in present})>1})
        groups.append({'SHA256':digest,'encoding':'original_encoded_image_bytes','members':core,
            'cooccurring_cells':cooccur,'union_only_no_original_manifest_cooccurrence':not cooccur,
            'cross_label':len({r['label'] for r in core})>1,
            'cross_partition':len({r['partition'] for r in core})>1})
    return groups


def sealed_policy():
    seal_path=INPUT/'duplicate_policy_seal.json'
    seal=json.loads(seal_path.read_bytes())
    _require(seal.get('schema')=='IMAGENET_EXACT_ORIGINAL_DUPLICATE_POLICY_SEAL_V2'
             and seal.get('status')=='sealed_complete_raw227085_user_keep_original',
             'ImageNet duplicate policy is pending the complete original227085 raw audit')
    _require(seal.get('user_policy_SHA256')==USER_POLICY_SHA
             and seal.get('source_index_SHA256')==INDEX_SHA
             and seal.get('transport_metadata_SHA256')==TRANSPORT_SHA
             and seal.get('completed_rows')==seal.get('passed_images')==227085
             and seal.get('failed_images')==0 and seal.get('raw_SHA_full_RGB_decode_status')=='passed',
             'Incomplete or wrong fixed-index ImageNet policy seal')
    user=_read(INPUT/'ImageNet_user_keep_original_duplicates_20261106.json',USER_POLICY_SHA)
    _require(user.get('schema')=='IMAGENET_ORIGINAL_INDEX_KEEP_DUPLICATES_USER_POLICY_V1'
             and user.get('source_index_SHA256')==INDEX_SHA and user.get('transport_metadata_SHA256')==TRANSPORT_SHA
             and user.get('same_support_test_IDs_labels_order_all_nine_methods_and_CLAP_BA_required') is True
             and user.get('no_drop_relabel_dedup_replacement_reencoding') is True,
             'Exact user same-CLAP/BA original-split instruction required')
    identity_path=INPUT/'original_identity_rows.jsonl'
    allow_path=INPUT/'duplicate_allowlist.json'
    _require(_sha(identity_path)==seal['identity_rows_SHA256'],'Original ImageNet identity rows changed')
    allow=_read(allow_path,seal['allowlist_SHA256'])
    completion=_read(INPUT/'raw_completion_snapshot.json',seal['original_completion_SHA256'])
    original_dup=_read(INPUT/'duplicate_groups_snapshot.json',seal['original_duplicate_audit_SHA256'])
    contract=_read(INPUT/'raw_input_contract.json',seal['input_contract_SHA256'])
    _require(completion.get('status')in['passed','failed_admission']
             and completion.get('status')==seal.get('original_completion_status')
             and completion.get('completed_rows')==completion.get('total_rows')==completion.get('passed_images')==227085
             and completion.get('failed_images')==0 and completion.get('raw_SHA_full_RGB_decode_status')=='passed'
             and completion.get('data_only_transport_bytes_certified') is True
             and completion.get('identity_manifest',{}).get('SHA256')==seal['original_identity_SHA256']
             and completion.get('duplicate_audit',{}).get('SHA256')==seal['original_duplicate_audit_SHA256']
             and completion.get('input_contract_SHA256')==seal['input_contract_SHA256'],
             'Original completion is not full227085 SHA/decode proof')
    _require(contract.get('source_index',{}).get('SHA256')==INDEX_SHA
             and contract.get('metadata',{}).get('SHA256')==TRANSPORT_SHA
             and contract.get('selected_rows')==227085 and contract.get('support_union')==177085
             and contract.get('full_test')==50000 and contract.get('original_calibration_rows')==0,
             'Original raw input contract scope changed')
    _require(allow.get('schema')=='IMAGENET_ORIGINAL_DUPLICATE_ALLOWLIST_V2'
             and allow.get('user_policy_SHA256')==USER_POLICY_SHA
             and allow.get('source_index_SHA256')==INDEX_SHA
             and allow.get('transport_metadata_SHA256')==TRANSPORT_SHA
             and allow.get('input_contract_SHA256')==seal['input_contract_SHA256']
             and allow.get('original_completion_SHA256')==seal['original_completion_SHA256']
             and allow.get('original_identity_SHA256')==seal['original_identity_SHA256']
             and allow.get('original_duplicate_audit_SHA256')==seal['original_duplicate_audit_SHA256']
             and allow.get('groups')==original_dup.get('groups')
             and allow.get('original_strict_audit_status_preserved')==completion['status']
             and len(allow.get('groups',[]))==seal.get('exact_original_duplicate_groups'),
             'Allowlist must preserve all exact groups from the original audit')
    cache_key=(_sha(seal_path),seal['identity_rows_SHA256'],seal['allowlist_SHA256'])
    if cache_key not in _CACHE:
        rows=[];table={}
        with identity_path.open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line);image_id=_safe_id(row['id'])
                _require(image_id not in table and row['partition'] in ['train','test']
                         and type(row['label']) is int and 0<=row['label']<1000
                         and len(row['SHA256'])==64 and type(row['bytes']) is int and row['bytes']>0
                         and row['status']=='passed' and row['RGB_mode']=='RGB'
                         and row['width']>0 and row['height']>0
                         and set(row['support_cells'])<=set(CELLS), 'Invalid original image identity row')
                _require((row['partition']=='test' and row['support_cells']==[])
                         or (row['partition']=='train' and bool(row['support_cells'])),
                         'Original support/test role changed')
                table[image_id]=row;rows.append(row)
        _require(len(rows)==227085 and sum(r['partition']=='test' for r in rows)==50000,
                 'Original identity table is not full227085')
        _require(_group_core(groups_from_identity(rows))==_group_core(allow['groups']),
                 'Original exact duplicate groups differ from all certified raw rows')
        _CACHE.clear();_CACHE[cache_key]=(table,allow,seal)
    return _CACHE[cache_key]


def _row_core(row):
    return {k:v for k,v in row.items() if k not in ['image_sha256','image_identity_encoding','image_identity_bytes']}


def validate_manifest_policy(manifest):
    from .data import create_manifest_from_index,canonical_hash
    shot,seed=manifest.get('shot'),manifest.get('support_seed')
    _require(manifest.get('dataset')=='imagenet' and type(shot) is int and shot in [1,2,4,8,16,32]
             and type(seed) is int and seed in [1,2,3] and manifest.get('training_regime')!='full_ID',
             'ImageNet exact18 few-shot domain only')
    _,_,seal=sealed_policy()
    _require(_sha(INDEX)==INDEX_SHA and _sha(TRANSPORT)==TRANSPORT_SHA,
             'Original full index/transport bytes changed')
    expected=create_manifest_from_index(INDEX,manifest.get('image_root'),'imagenet',shot,seed,
                                        include_validation=False,calibration_per_class=None,
                                        calibration_seed=20261030,sampling_policy='exact')
    _require(set(manifest)-{'identity_hash','original_byte_identity_audit'}==set(expected)-{'identity_hash'},
             'ImageNet manifest metadata keys changed')
    for key,value in expected.items():
        if key in ['identity_hash','image_root']:continue
        actual=manifest.get(key)
        if key in ['support','test']:
            _require(isinstance(actual,list) and [_row_core(r) for r in actual]==value,
                     'Original ImageNet ordered ID/label/storage rows changed: '+key)
        else:_require(actual==value and not(isinstance(actual,bool)and not isinstance(value,bool)),
                      'Original ImageNet manifest metadata differs: '+key)
    transport=json.loads(Path(TRANSPORT).read_bytes())
    cell=next(x for x in transport['cells'] if(x['shot'],x['seed'])==(shot,seed))
    _require(len(manifest['support'])==1000*shot and len(manifest['test'])==50000
             and len(manifest['classnames'])==1000
             and canonical_hash([r['id'] for r in manifest['support']])==cell['support_ID_order_SHA256']
             and canonical_hash([r['id'] for r in manifest['test']])==transport['full_test_ID_order_SHA256'],
             'ImageNet original support/test complete order identity')
    return {'policy':POLICY,'shot':shot,'seed':seed,'original_index_SHA256':INDEX_SHA,
            'transport_metadata_SHA256':TRANSPORT_SHA,'user_policy_SHA256':USER_POLICY_SHA,
            'same_manifest_for_all_nine_methods_and_CLAP_BA':True,
            'rows_dropped_replaced_relabelled':0,'raw_completion_SHA256':seal['original_completion_SHA256']}


def validate_observed_duplicates(rows,roles,duplicates):
    table,allow,seal=sealed_policy()
    observed={r['id']:r for r in rows}
    _require(len(observed)==len(rows) and set(observed)==set(roles),'Observed original IDs/roles not unique')
    for image_id,row in observed.items():
        cert=table.get(image_id)
        _require(cert is not None and row['label']==cert['label'] and row['image_sha256']==cert['SHA256']
                 and row['image_identity_encoding']=='original_encoded_image_bytes'
                 and row['image_identity_bytes']==cert['bytes']
                 and (row.get('storage') is None or row['storage']=={'kind':'image','path':image_id})
                 and roles[image_id]==(['test']if cert['partition']=='test'else['support']),
                 'Observed original ImageNet ID/label/SHA/size/role differs from raw certificate')
    expected=[]
    for group in allow['groups']:
        present=sorted(x['id'] for x in group['members'] if x['id'] in observed)
        if len(present)>1:expected.append({'encoding':group['encoding'],'sha256':group['SHA256'],
            'ids':present,'roles':{i:roles[i] for i in present}})
    def norm(groups):
        result=[]
        for group in groups:
            ids=group['ids']
            _require(len(ids)>=2 and len(ids)==len(set(ids)) and set(ids)<=set(observed),
                     'Invalid observed duplicate IDs')
            _require(group['roles']=={i:roles[i] for i in ids},'Observed duplicate roles changed')
            result.append(dict(encoding=group['encoding'],sha256=group['sha256'],ids=sorted(ids),roles=group['roles']))
        return sorted(result,key=lambda x:(x['sha256'],x['ids']))
    _require(norm(duplicates)==norm(expected),'Extra, missing, or changed-SHA duplicate group in this original support+test domain')
    return {'policy':POLICY,'user_policy_SHA256':USER_POLICY_SHA,'allowlist_sha256':seal['allowlist_SHA256'],
            'original_index_sha256':INDEX_SHA,'transport_metadata_sha256':TRANSPORT_SHA,
            'raw_completion_SHA256':seal['original_completion_SHA256'],
            'original_identity_SHA256':seal['original_identity_SHA256'],
            'original_duplicate_audit_SHA256':seal['original_duplicate_audit_SHA256'],
            'source_duplicate_groups':len(allow['groups']),'observed_duplicate_groups':len(duplicates),
            'observed_groups_exactly_equal_original_cell_projection':True,
            'original_source_rows_preserved':True,'all_nine_methods_share_bank_and_CLAP_BA_split':True,
            'rows_removed_replaced_relabelled':0,'semantic_duplicates_checked':False}


def validate_saved_identity_audit(manifest):
    from .data import canonical_hash
    validate_manifest_policy(manifest)
    table={};roles={}
    for role in ['support','test','validation','calibration','unused_validation']:
        for row in manifest.get(role,[]):table[row['id']]=row;roles.setdefault(row['id'],[]).append(role)
    rows=list(table.values());groups={}
    for row in rows:groups.setdefault((row.get('image_identity_encoding'),row['image_sha256']),[]).append(row['id'])
    duplicates=[dict(encoding=k[0],sha256=k[1],ids=ids,roles={i:roles[i]for i in ids}) for k,ids in groups.items()if len(ids)>1]
    policy=validate_observed_duplicates(rows,roles,duplicates)
    expected=dict(schema='LA_ORIGINAL_BYTE_IDENTITY_AUDIT_V1',unique_IDs=len(rows),
        duplicate_distinct_ID_groups=duplicates,status=STATUS,
        decoding_or_model_execution_performed=False,reencoded_or_semantic_duplicates_checked=False,
        original_identity_table_sha256=canonical_hash([{k:r[k]for k in ['id','image_sha256','image_identity_encoding','image_identity_bytes']}for r in rows]),
        exact_original_split_duplicate_policy=policy)
    _require(manifest.get('original_byte_identity_audit')==expected,'Saved ImageNet exact identity audit differs from original rows')
    return expected
