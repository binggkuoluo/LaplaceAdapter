"""Read-only local asset inventory; never downloads, imports ML or loads weights."""
import argparse
import datetime
import importlib.metadata
import json
from pathlib import Path
from .backbones import inspect_siglip_assets
from .data import file_sha256
from .ood_data import OOD_BINDINGS


SPLITS = {'caltech101':'Caltech101','oxford_pets':'OxfordPets','stanford_cars':'StanfordCars',
          'oxford_flowers':'OxfordFlowers','food101':'Food101','sun397':'SUN397',
          'dtd':'DescribableTextures','eurosat':'EuroSAT','ucf101':'UCF101'}


def path_stat(path,hash_small=False):
    path = Path(path)
    value = {'path':str(path),'exists':path.exists(),'is_dir':path.is_dir()}
    if path.is_file():
        value['bytes'] = path.stat().st_size
        if hash_small and value['bytes'] <= 16*1024*1024:
            value['sha256'] = file_sha256(path)
    return value


def inventory(workspace,downloads=None,ood_root=None,siglip_dir=None):
    workspace = Path(workspace)
    downloads = Path(downloads or Path.home()/'Downloads')
    ood_root = Path(ood_root or Path.home()/'Documents'/'CVPR投稿'/'数据')
    historical_path = workspace/'execution_tracking/offline_download_upload_manifest_20261028.json'
    historical = json.loads(historical_path.read_text(encoding='utf-8'))
    main,inputs,missing = {},{},[]
    asset_keys = {'oxford_pets':'pets','stanford_cars':'cars','oxford_flowers':'flowers',
                  'food101':'food101','fgvc_aircraft':'aircraft','ucf101':'ucf','imagenet':'imagenet'}
    for dataset in sorted(set(SPLITS)|{'imagenet','fgvc_aircraft'}):
        entry = {'source_kind':'zhou' if dataset in SPLITS else 'index',
                 'split':str(downloads/('split_zhou_'+SPLITS[dataset]+'.json')) if dataset in SPLITS else None,
                 'image_root':None,'staged_image_root_unverified':True,
                 'source_reference':'offline_download_upload_manifest_20261028.json'}
        detail = {'ready_for_extraction':False,'staging_required':True}
        if dataset in SPLITS:
            detail['split'] = path_stat(entry['split'],hash_small=True)
            if not detail['split']['exists']:
                missing.append({'dataset':dataset,'missing':'source_split','path':entry['split']})
        if dataset in asset_keys:
            record = historical['local_main_assets'][asset_keys[dataset]]
            source_path = record.get('path',record.get('root'))
            detail['source_asset'] = path_stat(source_path)
            entry['source_archive_or_root'] = source_path
            if not detail['source_asset']['exists']:
                missing.append({'dataset':dataset,'missing':'local_source_asset','path':source_path})
        elif dataset in ('dtd','eurosat'):
            source_path = ood_root/('dtd-data.zip' if dataset=='dtd' else 'eurosat-data.zip')
            detail['source_asset'] = path_stat(source_path)
            entry['source_archive_or_root'] = str(source_path)
            if not source_path.is_file():
                missing.append({'dataset':dataset,'missing':'local_archive','path':str(source_path)})
        else:
            detail['source_asset'] = {'local_path_not_bound':True,
                'historical_remote_presence_only':'2026-10-28; not rechecked by this local inventory'}
        if dataset == 'imagenet':
            root = Path(entry['source_archive_or_root'])
            entry['image_root'] = str(root)
            entry['index_builder'] = {'function':'index_imagenet',
                'classnames':str(downloads/'classnames.txt'),
                'train_index':str(root/'ILSVRC/ImageSets/CLS-LOC/train_cls.txt'),
                'validation_csv':str(root/'LOC_val_solution.csv')}
            detail['metadata'] = {k:path_stat(v,hash_small=True) for k,v in entry['index_builder'].items() if k!='function'}
            detail['calibration_warning'] = 'Official 50k validation is evaluation test only, not calibration'
        if dataset == 'fgvc_aircraft':
            entry['index_builder'] = {'function':'index_aircraft','requires':'unpacked fgvc-aircraft-2013b/data metadata root'}
        main[dataset],inputs[dataset] = detail,entry
    ood = {}
    bindings_path = workspace/'revision_preparation_20261030/ood_identity_fix/dataset_bindings.json'
    verified = json.loads(bindings_path.read_text(encoding='utf-8'))['dataset_bindings'] if bindings_path.is_file() else {}
    for name,(archive,prefix,n) in OOD_BINDINGS.items():
        row = path_stat(ood_root/archive)
        row.update(dataset_id=name,member_prefix=prefix,expected_image_count=n,
                   CRC_rechecked_this_inventory=False,historic_run_input_certified=False)
        if name in verified:
            row['prior_full_asset_audit'] = {k:verified[name][k] for k in
                ('archive_sha256','manifest_path','manifest_sha256','all_member_crc32_verified','legacy_run_input_certified')}
        if not row['exists']:
            missing.append({'dataset':name,'missing':'OOD_archive','path':row['path']})
        ood[name] = row
    cifar = path_stat(ood_root/'cifar10-data.zip')
    cifar.update(index_status='not_generated_by_inventory',PNG_conversion_required=False,
                 preparation='Unpack original Python batches, run index_cifar10, freeze 45k/5k/10k manifest')
    if not cifar['exists']:
        missing.append({'dataset':'cifar10','missing':'source_archive','path':cifar['path']})
    weights = {'RN50':path_stat(Path.home()/'.cache/clip/RN50.pt'),
               'ViT-B-16':path_stat(downloads/'ViT-B-16.pt')}
    for key,row in weights.items():
        if not row['exists']:
            missing.append({'backbone':key,'missing':'weights','path':row['path']})
    siglip_dir = Path(siglip_dir or downloads/'siglip-base-patch16-224')
    siglip = inspect_siglip_assets(siglip_dir)
    for filename in siglip['missing_files']:
        missing.append({'backbone':'SigLIP','missing':filename,'directory':str(siglip_dir)})
    dependencies = {}
    for name in ('torch','torchvision','transformers','tokenizers','sentencepiece','safetensors'):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
        if dependencies[name] is None:
            missing.append({'backbone':'SigLIP' if name not in ('torch','torchvision') else 'all',
                            'missing_dependency':name,'scope':'current_inventory_Python_only; server_not_checked'})
    actual_map = workspace/'execution_tracking/v3_engineering_checks_20261030/data/actual_source_inputs_v3_ImageNet_CIFAR/dataset_input_map.json'
    if not actual_map.is_file():
        actual_map = workspace/'execution_tracking/v3_engineering_checks_20261030/data/actual_source_inputs/dataset_input_map.json'
    if actual_map.is_file():
        actual = json.loads(actual_map.read_text(encoding='utf-8'))
        for dataset,entry in actual['datasets'].items():
            inputs[dataset] = entry
            if dataset=='cifar10':
                cifar['actual_input_binding']=entry
                cifar['input_binding_ready']=bool(entry.get('split') and entry.get('image_root')
                    and Path(entry['split']).is_file() and Path(entry['image_root']).is_dir())
                continue
            main[dataset]['actual_input_binding'] = entry
            main[dataset]['input_binding_ready'] = bool(entry.get('split') and entry.get('image_root')
                and Path(entry['split']).is_file() and Path(entry['image_root']).is_dir())
            main[dataset]['ready_for_extraction'] = False  # real encoder execution remains on HOLD
        main['imagenet']['source_filenames_verified_receipt'] = str(actual_map.parent.parent/'actual_asset_metadata_audit.json')
    return {'schema':'LA_LOCAL_ASSET_PREFLIGHT_V3','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scope':'file_stat_and_small_config_only','main_datasets':main,'OOD_datasets':ood,'CIFAR10':cifar,
        'weights':weights,'siglip':siglip,'dependencies_metadata_only':dependencies,
        'missing_local_assets_or_dependencies':missing,
        'pending_organization_not_downloads':['unbound dataset image roots; use actual_input_binding before requesting downloads',
            'all new source/manifest/bank hashes after approved preparation',
            'consumer-machine staging/integrity is not established by local file presence'],
        'image_pixels_read':False,'large_weights_loaded':False,'network_used':False,
        'research_training_started':False}, {'schema':'LA_DATASET_INPUT_MAP_V1',
        'status':'preparation_map_unbound_roots_are_hard_errors','datasets':inputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--downloads')
    parser.add_argument('--ood-root')
    parser.add_argument('--siglip-dir')
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    report,input_map = inventory(args.workspace,args.downloads,args.ood_root,args.siglip_dir)
    out.mkdir(parents=True,exist_ok=False)
    for name,value in [('asset_inventory.json',report),('dataset_input_map.json',input_map)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'missing_count':len(report['missing_local_assets_or_dependencies']),
                      'weights_loaded':False,'network_used':False}))


if __name__ == '__main__':
    main()
