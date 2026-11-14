"""Offline frozen-VLM bank extraction: 11 datasets, full-ID and bounded shards.

Importing does not load models. Legacy CLIP CLI remains accepted. Shards are a
data interface, not a claim that the tensor training runner streams full-ID.
"""
import argparse
import ast
import json
import socket
from pathlib import Path
from .data import (canonical_hash,create_manifest,create_manifest_from_index,
                   create_full_id_manifest,file_sha256,validate_bank,validate_manifest)
from .ood_data import DATASET_NAMES,SourceImageReader,verify_source_storage


def block_network():
    def blocked(*args,**kwargs):
        raise RuntimeError('Network access disabled during offline extraction')
    socket.create_connection = blocked
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked


def view_seed(dataset,image_id,view,seed):
    return int(canonical_hash([dataset,image_id,int(view),int(seed)])[:15],16)


def _literal_assignment(path,name):
    for node in ast.parse(Path(path).read_text(encoding='utf-8')).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Pinned source lacks literal ' + name)


def dataset_templates(clip_source,dataset,cifar_template=None):
    path = Path(clip_source)/'trainers/adapters.py'
    table = _literal_assignment(path,'CUSTOM_TEMPLATES')
    provenance = {'source':str(path),'source_sha256':file_sha256(path)}
    if dataset == 'cifar10':
        if cifar_template is None:
            raise ValueError('CIFAR template is unknown in classification registry; supply explicit --cifar-template')
        templates = [str(cifar_template)]
        provenance.update(kind='explicit_new_CIFAR10_template',historic_template_identity_claim=False)
    else:
        templates = [table[DATASET_NAMES[dataset]]]
        provenance['kind'] = 'pinned_CLAP_CUSTOM_TEMPLATES'
    if dataset == 'imagenet':
        path = Path(clip_source)/'datasets/imagenet_templates.py'
        selected = _literal_assignment(path,'IMAGENET_TEMPLATES_SELECT')
        if len(selected) != 7:
            raise ValueError('Expected seven selected ImageNet templates')
        templates = list(selected) + templates  # no mutation of official global list
        provenance.update(selected_source=str(path),selected_source_sha256=file_sha256(path))
    if any(t.count('{}') != 1 for t in templates):
        raise ValueError('Templates need exactly one positional class slot')
    return templates,provenance


def resolve_input_map(path,dataset):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('schema') != 'LA_DATASET_INPUT_MAP_V1' or dataset not in value.get('datasets',{}):
        raise ValueError('Explicit dataset input map entry required')
    entry = value['datasets'][dataset]
    if entry.get('source_kind') not in ('zhou','index') or not entry.get('split') or not entry.get('image_root'):
        raise ValueError('Input entry lacks source_kind/split/image_root')
    return entry


def write_feature_shard(directory,partition,number,features,rows):
    import torch
    if (features.dtype != torch.float32 or features.ndim != (3 if partition=='support' else 2)
            or len(features) != len(rows) or not torch.isfinite(features).all()
            or (features.norm(dim=-1)==0).any()):
        raise ValueError('Refuse invalid/nonfinite/zero-norm feature shard')
    relative = partition + '/part_' + str(number).zfill(5) + '.pt'
    path = Path(directory)/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    torch.save({'features':features,'labels':torch.tensor([r['label'] for r in rows],dtype=torch.int64),
                'sample_ids':[r['id'] for r in rows]},path)
    return {'path':relative,'sha256':file_sha256(path),'n_originals':len(rows),
            'shape':list(features.shape),'bytes':path.stat().st_size}


def make_transforms(backend,kind):
    """Return train/test transforms; mockable without loading a real encoder."""
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode
    size,mean,std = backend.image_size,backend.mean,backend.std
    geometry = T.Compose([T.RandomResizedCrop(size,scale=(.08,1.),interpolation=InterpolationMode.BICUBIC),
                           T.RandomHorizontalFlip()])
    if kind == 'siglip':
        return (lambda image:backend.preprocess_images([geometry(image)])[0],
                lambda image:backend.preprocess_images([image])[0])
    if kind != 'clip':
        raise ValueError('Unknown explicit backbone transform')
    return (T.Compose([geometry,T.ToTensor(),T.Normalize(mean,std)]),
            T.Compose([T.Resize(size,interpolation=InterpolationMode.BICUBIC),T.CenterCrop(size),
                       T.ToTensor(),T.Normalize(mean,std)]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('split','image-root','input-map'):
        parser.add_argument('--'+name)
    parser.add_argument('--source-kind',choices=['zhou','index'],default='zhou')
    parser.add_argument('--dataset',required=True,choices=sorted(DATASET_NAMES))
    parser.add_argument('--shot',type=int,default=1)
    parser.add_argument('--sampling-policy',choices=['exact','BA_at_most_shot','Flowers102_at_most_shot_original_split_v1'],default='exact',
                        help='Explicit Caltech101-only BA at-most-shot alignment; exact remains the unchanged default')
    parser.add_argument('--support-seed',type=int,default=1)
    parser.add_argument('--training-regime',choices=['fewshot','full_ID'],default='fewshot')
    parser.add_argument('--training-seed',type=int)
    parser.add_argument('--split-seed',type=int,default=20261029)
    parser.add_argument('--validation-per-class',type=int,default=500)
    parser.add_argument('--include-validation',action='store_true')
    parser.add_argument('--calibration-per-class',type=int)
    parser.add_argument('--calibration-seed',type=int,default=20261030)
    parser.add_argument('--augmentation-seed',type=int,default=1001)
    parser.add_argument('--augmentations',type=int,default=20)
    parser.add_argument('--clip-source',required=True,help='Pinned CLAP source supplies shared prompts')
    parser.add_argument('--weights',required=True)
    parser.add_argument('--expected-weights-sha256')
    parser.add_argument('--backbone',choices=['clip','siglip'],default='clip')
    parser.add_argument('--model-assets-manifest')
    parser.add_argument('--cifar-template')
    parser.add_argument('--normalize-classname-underscores',action='store_true',
                        help='Explicit new text condition; default preserves legacy verbatim class names')
    parser.add_argument('--shard-originals',type=int,default=None)
    parser.add_argument('--allow-large-materialize',action='store_true')
    parser.add_argument('--output',required=True)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--plan-only',action='store_true',help='Write metadata plan without encoder/model execution')
    args = parser.parse_args(argv)
    if args.augmentations < 1 or args.batch_size < 1:
        raise ValueError('Augmentation/batch counts must be positive')
    if args.input_map:
        entry = resolve_input_map(args.input_map,args.dataset)
        args.split,args.image_root = args.split or entry['split'],args.image_root or entry['image_root']
        args.source_kind = entry['source_kind']
    if not args.split or not args.image_root:
        raise ValueError('Provide split/image-root or input-map')
    if args.sampling_policy == 'Flowers102_at_most_shot_original_split_v1':
        if args.dataset!='oxford_flowers' or args.training_regime!='fewshot' or args.source_kind!='index':
            raise ValueError('Flowers policy requires Flowers fewshot and its exact index')
    elif args.sampling_policy != 'exact' and (args.dataset!='caltech101' or args.training_regime!='fewshot'):
        raise ValueError('BA_at_most_shot is explicitly authorized only for Caltech101 few-shot manifests')
    if args.training_regime == 'full_ID':
        if args.dataset != 'cifar10' or args.source_kind != 'index' or args.training_seed is not None:
            raise ValueError('Full-ID needs CIFAR source index and training-seed=None; training streams belong to fit config')
        manifest = create_full_id_manifest(args.split,args.image_root,split_seed=args.split_seed,
            validation_per_class=args.validation_per_class,
            calibration_per_class=100 if args.calibration_per_class is None else args.calibration_per_class,
            calibration_seed=args.calibration_seed,training_seed=args.training_seed)
    else:
        creator = create_manifest if args.source_kind == 'zhou' else create_manifest_from_index
        manifest = creator(args.split,args.image_root,args.dataset,args.shot,args.support_seed,
            include_validation=args.include_validation,calibration_per_class=args.calibration_per_class,
            calibration_seed=args.calibration_seed,sampling_policy=args.sampling_policy)
    validate_manifest(manifest)
    source_preflight = verify_source_storage(manifest,args.image_root)
    templates,template_provenance = dataset_templates(args.clip_source,args.dataset,args.cifar_template)
    shard_size = args.shard_originals if args.shard_originals is not None else (256 if args.training_regime=='full_ID' else 0)
    if shard_size < 0 or (args.training_regime=='full_ID' and not shard_size and not args.allow_large_materialize):
        raise ValueError('Full-ID requires bounded shards or explicit allow-large-materialize')
    provenance = manifest.get('source_provenance',{})
    if provenance.get('kind') == 'official_cifar10_python':
        for name,expected in provenance['metadata_sha256'].items():
            if file_sha256(Path(args.image_root)/name) != expected:
                raise ValueError('CIFAR source bytes changed since index: ' + name)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    if not args.plan_only:
        from .permissions import require_execution
        require_execution('predict',diagnostic=False,metadata={},device=args.device)
    out.mkdir(parents=True,exist_ok=False)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.plan_only:
        plan = {'status':'plan_only','manifest_identity_hash':manifest['identity_hash'],
                'source_storage_preflight':source_preflight,'templates':templates,
                'template_provenance':template_provenance,'backbone':args.backbone,
                'weights_path':args.weights,'weights_loaded':False,'weights_verified':False,
                'shard_originals':shard_size,'research_training_started':False,
                'image_pixels_read':False,'new_bank_created':False}
        (out/'extraction_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(plan),flush=True)
        return
    from .source_identity import bind_manifest
    manifest,original_identity_audit=bind_manifest(manifest,args.image_root,audit_path=out/'original_identity_audit.json')
    validate_manifest(manifest)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    block_network()
    import torch
    from .backbones import load_backend
    from .profiling import PhaseRecorder
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    recorder = PhaseRecorder(args.device)
    with recorder.phase('load_frozen_backbone'):
        backend = load_backend(args.backbone,weights=args.weights,device=args.device,
            clip_source=args.clip_source,expected_weights_sha256=args.expected_weights_sha256,
            model_assets_manifest=args.model_assets_manifest)
    size,mean,std = backend.image_size,backend.mean,backend.std
    train_transform,test_transform = make_transforms(backend,args.backbone)
    reader = SourceImageReader(args.image_root)

    def tensor_for(row,view=None):
        image = reader(row)
        if view is None:
            return test_transform(image)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(view_seed(args.dataset,row['id'],view,args.augmentation_seed))
            return train_transform(image)

    def encode(rows,augmented):
        result,pending = [],[]
        with torch.no_grad():
            for row in rows:
                for view in range(args.augmentations if augmented else 1):
                    pending.append(tensor_for(row,view if augmented else None))
                    if len(pending) == args.batch_size:
                        result.append(backend.encode_image(torch.stack(pending).to(args.device)).float().cpu())
                        pending.clear()
            if pending:
                result.append(backend.encode_image(torch.stack(pending).to(args.device)).float().cpu())
        if not result:
            raise ValueError('Cannot encode empty partition')
        value = torch.cat(result)
        return value.reshape(len(rows),args.augmentations,-1) if augmented else value

    with recorder.phase('common_text_encode'):
        with torch.no_grad():
            names = [name.replace('_',' ') if args.normalize_classname_underscores else name for name in manifest['classnames']]
            prompts = [t.format(name) for name in names for t in templates]
            text_chunks = [backend.encode_text(prompts[start:start+args.batch_size],args.device).float().cpu()
                           for start in range(0,len(prompts),args.batch_size)]
            pool = torch.cat(text_chunks).reshape(len(manifest['classnames']),len(templates),-1)
            text = pool.mean(dim=1)
    metadata = {'backbone_weights_sha256':args.expected_weights_sha256,
        'model_assets_manifest_sha256':file_sha256(args.model_assets_manifest) if args.model_assets_manifest else None,
        'CLAP_source_sha256':file_sha256(Path(args.clip_source)/'trainers/adapters.py'),
        'clip_implementation':backend.metadata.get('implementation'),'backbone':backend.metadata,
        'augmentation_seed':args.augmentation_seed,
        'augmentation_seed_rule':'sha256(dataset,image_id,augmentation_id,seed); independent of backbone and model RNG',
        'template':templates[0] if len(templates)==1 else None,'templates':templates,'template_provenance':template_provenance,
        'classname_format':'underscore_to_space' if args.normalize_classname_underscores else 'verbatim_legacy_compatible',
        'text_aggregation':'raw_template_mean_no_pre_normalization','feature_dtype':'float32','stored_features':'raw_unnormalized',
        'image_mean':mean,'image_std':std,'image_size':[size,size],'interpolation':'bicubic',
        'random_resized_crop_scale':[.08,1.],'horizontal_flip_probability':.5,
        'test_transform':'resize_short_edge_{}_center_crop_{}'.format(size,size),
        'torch':str(torch.__version__),'torchvision':str(__import__('torchvision').__version__),
        'TF32':False,'source_images':'actual_local_split_with_stable_IDs','synthetic_fixture':False,'formal_results':False}
    metadata['source_storage_preflight'] = source_preflight
    if args.backbone == 'siglip':
        metadata.update(model_id='google/siglip-base-patch16-224',backbone_family='SigLIP',
            backbone_weight_manifest_sha256=file_sha256(args.model_assets_manifest),
            processor_source='pinned_model_native_processor',
            actual_test_transform='original_RGB_direct_to_native_processor_resize_224x224_normalize',
            test_transform='siglip_native_processor_resize_224x224_normalize',
            actual_train_transform='RRC_224_flip_PIL_then_native_processor_resize_224x224_normalize',
            prediction_head='categorical_softmax_prototype_not_native_sigmoid_probability')
    common = {'manifest':manifest,'text_prototypes':text,'text_template_features':pool,
        'text_templates':templates,'logit_scale':backend.scale(),'metadata':metadata}
    partitions = [p for p in ('support','test','validation','calibration') if manifest.get(p)]
    if shard_size:
        table = {}
        for partition in partitions:
            rows,records = manifest[partition],[]
            with recorder.phase('feature_extract_'+partition+'_including_decode_preprocess'):
                for start in range(0,len(rows),shard_size):
                    chunk = rows[start:start+shard_size]
                    records.append(write_feature_shard(out,partition,len(records),encode(chunk,partition=='support'),chunk))
            table[partition] = records
            print(json.dumps({'phase':partition+'_complete','originals':len(rows),'shards':len(records)}),flush=True)
        torch.save({'schema':'LA_SHARDED_BANK_HEADER_V1',**common},out/'header.pt')
        index = {'schema':'LA_SHARDED_BANK_V1','manifest':manifest,'metadata':metadata,
            'header':{'path':'header.pt','sha256':file_sha256(out/'header.pt')},'partitions':table,
            'feature_dimension':text.shape[1],'augmentations':args.augmentations,'tensor_runner_streaming_ready':False}
        (out/'index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
        bank_path = out/'index.json'
        validation = {'manifest':validate_manifest(manifest),'shard_counts':{k:len(v) for k,v in table.items()},
            'tensor_runner_streaming_ready':False}
    else:
        bank = {'schema':'LA_SHARED_BANK_V1',**common}
        for partition in partitions:
            with recorder.phase('feature_extract_'+partition+'_including_decode_preprocess'):
                bank[partition+'_features'] = encode(manifest[partition],partition=='support')
                bank[partition+'_labels'] = torch.tensor([r['label'] for r in manifest[partition]],dtype=torch.int64)
        validation,bank_path = validate_bank(bank),out/'bank.pt'
        with recorder.phase('bank_export'):
            torch.save(bank,bank_path)
    summary = {'status':'passed','scope':'frozen_feature_extraction_not_research_training',
        'bank_path':str(bank_path),'bank_sha256':file_sha256(bank_path),'bank_bytes':bank_path.stat().st_size,
        'validation':validation,'phases':recorder.records,'research_training_started':False,'sharded':bool(shard_size)}
    reader.close()
    (out/'extraction_report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
