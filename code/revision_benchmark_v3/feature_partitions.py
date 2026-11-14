"""Standalone fixed-ID feature partitions for OOD, clean, calibration, corruption.

No weight loading or encoding occurs on import or during index/plan operations.
Real extraction is gated. Payloads with role='ood' are directly accepted by
evaluation.ood_banks; clean/corrupted payloads use session role='id_test'.
"""
import argparse
import copy
import json
import zipfile
from pathlib import Path
import numpy as np

from .data import canonical_hash,file_sha256,validate_manifest,_relative_id
from .ood_data import SourceImageReader,ood_binding,verify_source_storage
from .corruptions import corrupt_pixels,PANEL


ROLES = {'ood':'ood','clean':'id_test','test':'id_test','id_test':'id_test',
         'calibration':'calibration','corruption':'id_test'}


def create_ood_source_index(archive_path,dataset_id):
    """Central-directory-only canonical OOD index; do not decode or resample."""
    binding = ood_binding(dataset_id)
    path = Path(archive_path)
    if path.name != binding['archive_name']:
        raise ValueError('Use the explicit canonical OOD archive basename, not a legacy alias')
    prefix = binding['member_prefix'].rstrip('/')+'/'
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len({v.filename for v in infos}) != len(infos):
            raise ValueError('Duplicate ZIP member names')
        images = sorted((v for v in infos if not v.is_dir() and v.filename.startswith(prefix)
                         and v.filename.lower().endswith(('.jpg','.jpeg','.png','.bmp'))),key=lambda v:v.filename)
        if len(images) != binding['expected_image_count']:
            raise ValueError('Canonical OOD image count mismatch')
        for row in images:
            _relative_id(row.filename)
        rows = [{'id':dataset_id+'/'+v.filename[len(prefix):],'label':-1,
                 'storage':{'kind':'zip_image','archive':path.name,'member':v.filename,
                            'crc32':format(v.CRC,'08x'),'bytes':v.file_size}} for v in images]
        central = [(v.filename,v.CRC,v.file_size,v.compress_size) for v in infos]
    return {'schema':'LA_FEATURE_SOURCE_INDEX_V1','dataset_id':dataset_id,'source_role':'ood',
            'synthetic_fixture':False,'rows':rows,
            'provenance':{'archive_name':path.name,'archive_bytes':path.stat().st_size,
                          'central_directory_sha256':canonical_hash(central),
                          'identity_level':'explicit_user_preserved_package_variant',
                          'legacy_run_input_certified':False,'CRC_performed':False,
                          'image_pixels_read':False,'canonical_binding':binding}}


def _source(path,requested_role):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    schema = value.get('schema')
    if schema == 'LA_FEATURE_SOURCE_INDEX_V1':
        rows = value['rows']
        dataset = value['dataset_id']
    elif schema == 'LA_SOURCE_INDEX_V1':
        parts = ('train','val','test') if requested_role=='ood' else (('val',) if requested_role=='calibration' else ('test',))
        rows = [r for part in parts for r in value.get(part,[])]
        dataset = value['dataset']
    elif schema in ('LA_SHARED_MANIFEST_V1','LA_INDEXED_MANIFEST_V1','LA_FULL_ID_MANIFEST_V1'):
        validate_manifest(value)
        partition = 'calibration' if requested_role=='calibration' else 'test'
        if requested_role=='ood':
            raise ValueError('Do not repurpose ID manifests as an OOD data identity')
        rows,dataset = value.get(partition,[]),value['dataset']
    elif schema == 'OOD_EXPLICIT_ASSET_MANIFEST_V1':
        if requested_role != 'ood':
            raise ValueError('An OOD asset manifest cannot be calibration or ID test')
        dataset = value['dataset_id']
        archive = Path(value['archive_path']).name
        rows = [{'id':v['sample_id'],'label':-1,
                 'storage':{'kind':'zip_image','archive':archive,'member':v['archive_member'],
                            'crc32':v['crc32'],'bytes':v['bytes']}} for v in value['images']]
        value['provenance'] = {k:value[k] for k in ('archive_path','archive_sha256','content_manifest_sha256',
            'identity_level','all_member_crc32_verified','all_image_sha256_recorded') if k in value}
        value['provenance']['archive_SHA_reverified_here'] = False
    else:
        raise ValueError('Unsupported explicit feature-source schema')
    if (not rows or len({r['id'] for r in rows}) != len(rows)
            or any(not isinstance(r['id'],str) or not r['id'] or isinstance(r['label'],bool)
                   or not isinstance(r['label'],int) for r in rows)):
        raise ValueError('Feature source IDs must be unique and nonempty')
    return value,rows,dataset


def partition_plan(source_index,ids,*,kind,allow_subset=False):
    if kind not in ROLES:
        raise ValueError('Unknown partition kind')
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(v,str) or not v for v in ids):
        raise ValueError('Fixed ordered IDs must be unique nonempty strings')
    source,pool,dataset_id = _source(source_index,kind)
    by_id = {r['id']:r for r in pool}
    if not set(ids).issubset(by_id):
        raise ValueError('Requested IDs are absent from the explicit source/role')
    subset = set(ids) != set(by_id)
    if subset and not allow_subset:
        raise ValueError('Subset extraction requires explicit allow_subset=True')
    rows = [dict(by_id[v]) for v in ids]
    return {'schema':'LA_FEATURE_PARTITION_PLAN_V1','source_index':str(source_index),
            'source_sha256':file_sha256(source_index),'dataset_id':dataset_id,
            'kind':kind,'role':ROLES[kind],'ids':ids,'ids_sha256':canonical_hash(ids),
            'rows':rows,'source_pool_size':len(pool),'subset':subset,
            'source_synthetic_fixture':source.get('synthetic_fixture') is True,
            'source_provenance':source.get('provenance',source.get('source_provenance',{}))}


def _pixels(image,backend,backend_kind,corruption,severity,sample_id,seed):
    import torch
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode
    if corruption is None:
        if backend_kind=='siglip':
            return backend.preprocess_images([image])[0]
        geometry = T.Compose([T.Resize(backend.image_size,interpolation=InterpolationMode.BICUBIC),
                              T.CenterCrop(backend.image_size)])
        value = T.ToTensor()(geometry(image))
        return T.functional.normalize(value,backend.mean,backend.std)
    if backend_kind=='siglip':
        # Native resize/rescale, with normalization switched off at this boundary.
        raw = backend.processor.image_processor(images=[image],do_normalize=False,
                                                return_tensors='np')['pixel_values'][0]
        raw = np.asarray(raw)
        if raw.shape[0] != 3:
            raise ValueError('Pinned native processor must return CHW RGB before normalization')
        rgb = np.moveaxis(raw,0,-1).astype(np.float32)
    else:
        geometry = T.Compose([T.Resize(backend.image_size,interpolation=InterpolationMode.BICUBIC),
                              T.CenterCrop(backend.image_size)])
        rgb = np.asarray(geometry(image),dtype=np.float32)/255.
    corrupted = corrupt_pixels(rgb,corruption,severity,sample_id=sample_id,seed=seed)
    if backend_kind=='siglip':
        # Preserve continuous corrupted pixels: no uint8 rounding or second /255.
        return backend.processor.image_processor(images=[corrupted],do_resize=False,do_rescale=False,
                                                 return_tensors='pt')['pixel_values'][0]
    value = torch.from_numpy(corrupted).permute(2,0,1)
    return T.functional.normalize(value,backend.mean,backend.std)


def _metadata(encoder_metadata,backend,backend_kind):
    meta = copy.deepcopy(encoder_metadata)
    if meta.get('feature_dtype') != 'float32' or meta.get('stored_features') != 'raw_unnormalized' or meta.get('TF32') is not False:
        raise ValueError('Explicit raw float32 encoder metadata with TF32=false required')
    if list(meta.get('image_size',[])) != [backend.image_size,backend.image_size]:
        raise ValueError('Reference encoder image size mismatch')
    for field,actual in [('image_mean',backend.mean),('image_std',backend.std)]:
        if field not in meta or list(meta[field]) != list(actual):
            raise ValueError('Reference normalization differs from the actual backend: '+field)
    expected_test = ('siglip_native_processor_resize_224x224_normalize' if backend_kind=='siglip'
                     else 'resize_short_edge_{}_center_crop_{}'.format(backend.image_size,backend.image_size))
    if meta.get('test_transform') != expected_test:
        raise ValueError('Reference deterministic test preprocessing mismatch')
    if backend_kind=='siglip' and meta.get('processor_source') != 'pinned_model_native_processor':
        raise ValueError('SigLIP partition requires the same native processor as ID')
    return meta


def extract_partition(source_index,ids,*,kind,image_root,backend,backend_kind,
                      encoder_metadata,device='cpu',batch_size=128,allow_subset=False,
                      corruption=None,severity=None,corruption_seed=20261030,diagnostic=False):
    """Encode one fixed partition, preserving order; no fit, sampling or TS search."""
    import torch
    from .permissions import require_execution
    from .curvature import tensor_sha256
    if backend_kind not in ('clip','siglip'):
        raise ValueError('Unknown explicit backbone family')
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    require_execution('predict',diagnostic=diagnostic,metadata=encoder_metadata,device=device)
    if kind in ('ood','corruption'):
        require_execution('OOD',diagnostic=diagnostic,metadata=encoder_metadata,device=device)
    plan = partition_plan(source_index,ids,kind=kind,allow_subset=allow_subset)
    synthetic = encoder_metadata.get('synthetic_fixture') is True
    if synthetic != plan['source_synthetic_fixture']:
        raise ValueError('Synthetic encoder acceptance must use explicitly synthetic source data only')
    if kind=='ood' and not synthetic:
        ood_binding(plan['dataset_id'])  # rejects unknown legacy aliases
    if kind=='corruption':
        if corruption not in PANEL or severity not in PANEL[corruption]:
            raise ValueError('A fixed protocol corruption and severity 1/2/3 are required')
    elif corruption is not None or severity is not None:
        raise ValueError('Only corruption-kind partitions may alter pixels')
    meta = _metadata(encoder_metadata,backend,backend_kind)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if not synthetic:
        from .backbones import CLIPBackend,SigLIPBackend
        if not isinstance(backend,CLIPBackend if backend_kind=='clip' else SigLIPBackend):
            raise ValueError('Real extraction requires the verified offline backbone factory')
    source_check = verify_source_storage({'test':plan['rows']},image_root)
    original_identities=[]
    if not synthetic:
        from .source_identity import hash_rows
        plan['rows']=hash_rows(plan['rows'],image_root)
        original_identities=[{k:row[k] for k in ('id','image_sha256','image_identity_encoding','image_identity_bytes')}
                             for row in plan['rows']]
    reader = SourceImageReader(image_root)
    chunks = []
    try:
        with torch.no_grad():
            for start in range(0,len(plan['rows']),batch_size):
                rows = plan['rows'][start:start+batch_size]
                values = [_pixels(reader(row),backend,backend_kind,corruption,severity,row['id'],corruption_seed) for row in rows]
                chunks.append(backend.encode_image(torch.stack(values).to(device)).detach().float().cpu())
    finally:
        reader.close()
    features = torch.cat(chunks).contiguous()
    labels = torch.tensor([-1 if kind=='ood' else r['label'] for r in plan['rows']],dtype=torch.int64)
    condition = {'kind':kind,'corruption':corruption,'severity':severity,
                 'parameters':PANEL[corruption][severity] if corruption else None,
                 'corruption_seed':corruption_seed if corruption else None,
                 'pixel_position':'after_deterministic_geometry_before_normalization' if corruption else None}
    meta['partition_condition'] = condition
    value = {'schema':'LA_FEATURE_PARTITION_V1','dataset_id':plan['dataset_id'],
        'features':features,'ids':plan['ids'],'labels':labels,'role':plan['role'],
        'partition_kind':kind,'condition':condition,'feature_sha256':tensor_sha256(features),
        'ids_sha256':plan['ids_sha256'],'metadata':meta,
        'provenance':{'source_sha256':plan['source_sha256'],'source_index':plan['source_index'],
            'original_image_byte_identities':original_identities,
            'original_image_byte_identities_sha256':canonical_hash(original_identities) if original_identities else None,
            'selected_source_rows_sha256':canonical_hash(plan['rows']),
            'source_provenance':plan['source_provenance'],'source_pool_size':plan['source_pool_size'],
            'source_storage_preflight':source_check,'subset':plan['subset'],
            'legacy_run_input_certified':False,'encoder_metadata_sha256':canonical_hash(encoder_metadata)},
        'diagnostic_only':bool(diagnostic),'scientific_results':False}
    validate_partition(value)
    return value


def validate_partition(value):
    import torch
    from .curvature import tensor_sha256
    features,ids,labels = value['features'],value['ids'],value['labels']
    if value.get('schema') != 'LA_FEATURE_PARTITION_V1' or value['role'] not in ('ood','id_test','calibration'):
        raise ValueError('Invalid feature partition schema/role')
    if (features.ndim!=2 or not len(features) or features.dtype!=torch.float32
            or not torch.isfinite(features).all() or (features.norm(dim=-1)==0).any()):
        raise ValueError('Partition features must be nonzero finite raw float32 [N,d]')
    if len(ids)!=len(features) or len(set(ids))!=len(ids) or any(not isinstance(v,str) or not v for v in ids):
        raise ValueError('Invalid aligned partition IDs')
    if labels.dtype!=torch.int64 or labels.shape!=(len(ids),):
        raise ValueError('Partition labels must be aligned int64')
    if (value['role']=='ood' and not (labels==-1).all()) or (value['role']!='ood' and (labels<0).any()):
        raise ValueError('OOD labels must be -1 and ID labels nonnegative')
    if value['feature_sha256']!=tensor_sha256(features) or value['ids_sha256']!=canonical_hash(ids):
        raise ValueError('Feature/ID digest mismatch')
    if len(value.get('provenance',{}).get('source_sha256',''))!=64:
        raise ValueError('Source-file SHA provenance required')
    return {'N':len(ids),'d':features.shape[1],'role':value['role'],
            'feature_sha256':value['feature_sha256'],'ids_sha256':value['ids_sha256']}


def save_partition(value,directory):
    import torch
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    summary = validate_partition(value)
    directory.mkdir(parents=True,exist_ok=False)
    torch.save(value,directory/'features.pt')
    receipt = {k:v for k,v in value.items() if k not in ('features','labels')}
    receipt.update(labels=value['labels'].tolist(),validation=summary,
                   feature_package_sha256=file_sha256(directory/'features.pt'))
    (directory/'manifest.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    return receipt


def export_encoder_metadata(bank_path,output):
    """CPU mmap of an existing safe feature bank, never an encoder checkpoint."""
    import torch
    path,output = Path(bank_path),Path(output)
    if output.exists():
        raise FileExistsError(output)
    bank = torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    if bank.get('schema') not in ('LA_SHARED_BANK_V1','LA_SHARDED_BANK_HEADER_V1'):
        raise ValueError('Export metadata only from an explicit safe feature bank/header')
    value = {'schema':'LA_REFERENCE_ENCODER_METADATA_V1','metadata':bank['metadata'],
             'source_bank_path':str(path),'source_bank_sha256':file_sha256(path),
             'reference_feature_dimension':int(bank['text_prototypes'].shape[-1]),
             'feature_tensors_read_for_prediction':False,'encoder_weights_loaded':False}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation',required=True)
    index = sub.add_parser('index-ood')
    index.add_argument('--archive',required=True);index.add_argument('--dataset-id',required=True)
    index.add_argument('--output',required=True)
    metadata = sub.add_parser('encoder-metadata')
    metadata.add_argument('--bank',required=True);metadata.add_argument('--output',required=True)
    extract = sub.add_parser('extract')
    for name in ('source-index','ids-json','image-root','encoder-metadata','weights','output'):
        extract.add_argument('--'+name,required=True)
    extract.add_argument('--kind',required=True,choices=sorted(ROLES))
    extract.add_argument('--backbone',choices=['clip','siglip'],default='clip')
    extract.add_argument('--clip-source');extract.add_argument('--expected-weights-sha256')
    extract.add_argument('--model-assets-manifest');extract.add_argument('--device',default='cuda')
    extract.add_argument('--batch-size',type=int,default=128)
    extract.add_argument('--corruption',choices=sorted(PANEL));extract.add_argument('--severity',type=int)
    extract.add_argument('--corruption-seed',type=int,default=20261030)
    extract.add_argument('--allow-subset',action='store_true');extract.add_argument('--plan-only',action='store_true')
    args = parser.parse_args(argv)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    if args.operation=='encoder-metadata':
        export_encoder_metadata(args.bank,out)
        print(json.dumps({'status':'metadata_export_only','output':str(out)}));return
    if args.operation=='index-ood':
        value = create_ood_source_index(args.archive,args.dataset_id)
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'status':'metadata_index_only','images':len(value['rows']),'output':str(out)}));return
    ids = json.loads(Path(args.ids_json).read_text(encoding='utf-8'))
    if isinstance(ids,dict):
        ids = ids['ids']
    plan = partition_plan(args.source_index,ids,kind=args.kind,allow_subset=args.allow_subset)
    metadata_file = json.loads(Path(args.encoder_metadata).read_text(encoding='utf-8'))
    metadata = metadata_file.get('metadata',metadata_file)
    if args.plan_only:
        plan.update(image_pixels_read=False,weights_loaded=False,features_created=False,
                    source_storage_preflight=verify_source_storage({'test':plan['rows']},args.image_root))
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'status':'metadata_plan_only','output':str(out)}));return
    from .permissions import require_execution
    require_execution('predict',diagnostic=False,metadata={},device=args.device)
    if args.kind in ('ood','corruption'):
        require_execution('OOD',diagnostic=False,metadata={},device=args.device)
    from .build_bank import block_network
    from .backbones import load_backend
    block_network()
    if args.backbone=='clip' and metadata.get('backbone_weights_sha256')!=(args.expected_weights_sha256 or '').lower():
        raise ValueError('Reference ID encoder weight SHA and actual CLI differ')
    if args.backbone=='siglip' and metadata.get('backbone_weight_manifest_sha256')!=file_sha256(args.model_assets_manifest):
        raise ValueError('Reference ID encoder asset manifest SHA differs')
    backend = load_backend(args.backbone,weights=args.weights,device=args.device,clip_source=args.clip_source,
        expected_weights_sha256=args.expected_weights_sha256,model_assets_manifest=args.model_assets_manifest)
    import torch
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    value = extract_partition(args.source_index,ids,kind=args.kind,image_root=args.image_root,backend=backend,
        backend_kind=args.backbone,encoder_metadata=metadata,device=args.device,batch_size=args.batch_size,
        allow_subset=args.allow_subset,corruption=args.corruption,severity=args.severity,corruption_seed=args.corruption_seed)
    if ('reference_feature_dimension' in metadata_file
            and value['features'].shape[1]!=metadata_file['reference_feature_dimension']):
        raise ValueError('Extracted dimension differs from the actual reference bank')
    value['provenance'].update(reference_bank_sha256=metadata_file.get('source_bank_sha256'),
        reference_encoder_metadata_file_sha256=file_sha256(args.encoder_metadata),
        fixed_IDs_file_sha256=file_sha256(args.ids_json))
    receipt = save_partition(value,out)
    print(json.dumps({'status':'features_exported','validation':receipt['validation'],'output':str(out)}))


if __name__=='__main__':
    main()
