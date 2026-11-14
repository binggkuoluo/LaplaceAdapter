"""Small synthetic CPU engineering checks; no real image encoding or weights."""
import argparse
import copy
import importlib.util
import json
import pickle
import tempfile
import io
import zipfile
from pathlib import Path
import numpy as np
from .data import (canonical_hash,create_manifest,create_full_id_manifest,
                   create_manifest_from_index,validate_manifest,validate_bank,
                   iter_bank_partition,file_sha256,validate_sharded_index,materialize_sharded_bank)
from .ood_data import (index_cifar10,index_aircraft,index_imagenet,index_zhou,
                       SourceImageReader,ood_binding,write_index)
from .ood_data import verify_source_storage
from .corruptions import corrupt_pixels,stable_seed,panel_manifest,assert_protocol_spec
from .build_bank import dataset_templates,write_feature_shard,resolve_input_map,view_seed,make_transforms
from .backbones import inspect_siglip_assets,verify_local_asset_manifest,SigLIPBackend


def rejected(fn):
    try:
        fn()
    except (ValueError,FileNotFoundError,FileExistsError,KeyError,pickle.UnpicklingError):
        return
    raise AssertionError('Expected explicit rejection')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    args = parser.parse_args(argv)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    checks = {}
    workspace = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='v3_data_synthetic_') as temp:
        root = Path(temp)
        pinned_clap = root/'official_CLAP_metadata_only'
        source_zip = Path.home()/'Downloads/CLAP-dbdf4095b3d824546474c725539b9f4efff3ca0e.zip'
        with zipfile.ZipFile(source_zip) as archive:
            for relative in ('trainers/adapters.py','datasets/imagenet_templates.py'):
                target = pinned_clap/relative
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(archive.read('CLAP-dbdf4095b3d824546474c725539b9f4efff3ca0e/'+relative))
        source_zip_sha256 = file_sha256(source_zip)
        zhou = {'train':[],'val':[],'test':[]}
        for part,n in [('train',4),('val',2),('test',2)]:
            for c in range(2):
                for i in range(n):
                    name = '{}/{}/{}.fixture'.format(part,c,i)
                    (root/name).parent.mkdir(parents=True,exist_ok=True)
                    (root/name).write_bytes(b'synthetic_not_an_image')
                    zhou[part].append([name,c,'class_'+str(c)])
        split = root/'zhou.json'
        split.write_text(json.dumps(zhou),encoding='utf-8')
        old_spec = importlib.util.spec_from_file_location('legacy_data',workspace/'revision_benchmark/data.py')
        old = importlib.util.module_from_spec(old_spec)
        old_spec.loader.exec_module(old)
        legacy = old.create_manifest(split,root,'caltech101',1,1)
        current = create_manifest(split,root,'caltech101',1,1)
        assert current == legacy
        augmented = create_manifest(split,root,'caltech101',1,1,True,1,77)
        assert len(augmented['calibration']) == 2 and len(augmented['validation']) == 4
        assert augmented['identity_hash'] != current['identity_hash']
        checks['legacy_default_manifest_identity_exact'] = True
        # Synthetic CIFAR-format batches: fixed 20-row batches, no real pixels.
        cifar = root/'cifar';cifar.mkdir()
        (cifar/'batches.meta').write_bytes(pickle.dumps({b'label_names':[('class_'+str(i)).encode() for i in range(10)]},protocol=2))
        for number,name in enumerate(['data_batch_'+str(i) for i in range(1,6)]+['test_batch']):
            pixels = np.full((20,3072),number,dtype=np.uint8)
            (cifar/name).write_bytes(pickle.dumps({b'data':pixels,b'labels':list(range(10))*2},protocol=2))
        index = index_cifar10(cifar,expected_count_per_batch=20)
        source = root/'cifar_index.json';write_index(index,source)
        full = create_full_id_manifest(source,cifar,validation_per_class=2,calibration_per_class=1,
                                       expected_counts=None)
        assert validate_manifest(full) == {'support':80,'test':20,'validation':20,'calibration':10,'unused_validation':10}
        assert full['shot'] is None and full['training_seed'] is None
        assert create_full_id_manifest(source,cifar,validation_per_class=2,calibration_per_class=1,
                                       expected_counts=None) == full
        rejected(lambda:create_full_id_manifest(source,cifar,validation_per_class=2,calibration_per_class=1,
                                                expected_counts=None,training_seed=1))
        reordered = copy.deepcopy(index)
        reordered['train'] = list(reversed(reordered['train']))
        reorder_path = root/'reordered_cifar_index.json';write_index(reordered,reorder_path)
        reorder_manifest = create_full_id_manifest(reorder_path,cifar,validation_per_class=2,
                                                    calibration_per_class=1,expected_counts=None)
        for part in ('support','validation','calibration','unused_validation'):
            assert {r['id'] for r in full[part]}=={r['id'] for r in reorder_manifest[part]}
            wanted = {r['id'] for r in full[part]}
            assert [r['id'] for r in full[part]]==[r['id'] for r in index['train'] if r['id'] in wanted]
            assert [r['id'] for r in reorder_manifest[part]]==[r['id'] for r in reordered['train'] if r['id'] in wanted]
        assert reorder_manifest['test']==full['test']
        checks['full_ID_SHA256_split_source_order_invariance_and_shared_physical_bank'] = True
        rejected(lambda:create_full_id_manifest(source,cifar))
        bad = copy.deepcopy(full);bad['calibration'][0] = dict(bad['test'][0])
        bad['identity_hash'] = canonical_hash({k:v for k,v in bad.items() if k not in ('image_root','identity_hash')})
        rejected(lambda:validate_manifest(bad))
        reader = SourceImageReader(cifar)
        image = np.asarray(reader(index['test'][3]))
        assert image.shape == (32,32,3) and (image == 5).all()
        checks['full_ID_disjoint_split_and_calibration_subset'] = True
        checks['CIFAR_actual_batch_row_ids_and_synthetic_reader'] = True
        # Both old tensor contract and new multi-template/full-ID contract.
        generator = torch.Generator().manual_seed(67)
        def features(n,*shape):
            return torch.randn((n,)+shape,generator=generator,dtype=torch.float32)+.01
        bank = {'schema':'LA_SHARED_BANK_V1','manifest':full,
                'support_features':features(80,3,4),'support_labels':torch.tensor([r['label'] for r in full['support']]),
                'test_features':features(20,4),'test_labels':torch.tensor([r['label'] for r in full['test']]),
                'validation_features':features(20,4),'validation_labels':torch.tensor([r['label'] for r in full['validation']]),
                'text_template_features':features(10,8,4),'text_templates':['prompt'+str(i)+' {}' for i in range(8)],
                'logit_scale':10.,'metadata':{'synthetic_fixture':True}}
        bank['text_prototypes'] = bank['text_template_features'].mean(1)
        positions = {r['id']:i for i,r in enumerate(full['validation'])}
        bank['calibration_features'] = bank['validation_features'][[positions[r['id']] for r in full['calibration']]]
        bank['calibration_labels'] = torch.tensor([r['label'] for r in full['calibration']])
        assert validate_bank(bank)['N_support'] == 80
        badbank = dict(bank,text_prototypes=bank['text_prototypes']+.1)
        rejected(lambda:validate_bank(badbank))
        badbank = dict(bank,calibration_features=bank['calibration_features']+.1)
        rejected(lambda:validate_bank(badbank))
        oldbank = {'schema':'LA_SHARED_BANK_V1','manifest':legacy,'support_features':features(2,3,4),
                   'support_labels':torch.tensor([r['label'] for r in legacy['support']]),
                   'test_features':features(4,4),'test_labels':torch.tensor([r['label'] for r in legacy['test']]),
                   'text_prototypes':features(2,4),'logit_scale':10.,'metadata':{'synthetic_fixture':True}}
        assert validate_bank(oldbank) == old.validate_bank(oldbank)
        checks['legacy_bank_info_exact_and_new_text_pool_checks'] = True
        duplicate_display = copy.deepcopy(oldbank)
        duplicate_display['manifest']['classnames'] = ['same_display_name','same_display_name']
        duplicate_display['manifest']['class_ids'] = ['synset_1','synset_2']
        duplicate_display['manifest']['identity_hash'] = canonical_hash({k:v for k,v in duplicate_display['manifest'].items()
            if k not in ('image_root','identity_hash')})
        assert validate_bank(duplicate_display)['C']==2
        duplicate_display['manifest']['class_ids'] = ['synset_1','synset_1']
        duplicate_display['manifest']['identity_hash'] = canonical_hash({k:v for k,v in duplicate_display['manifest'].items()
            if k not in ('image_root','identity_hash')})
        rejected(lambda:validate_bank(duplicate_display))
        checks['duplicate_display_names_keep_distinct_label_and_synset_identity'] = True
        # Shards preserve all IDs/labels/order, including a retained tail.
        shard_dir = root/'shards';shard_dir.mkdir()
        records = []
        for start in range(0,80,13):
            records.append(write_feature_shard(shard_dir,'support',len(records),bank['support_features'][start:start+13],full['support'][start:start+13]))
        shard_index = shard_dir/'index.json'
        shard_index.write_text(json.dumps({'schema':'LA_SHARDED_BANK_V1','manifest':full,'partitions':{'support':records}}),encoding='utf-8')
        recovered = list(iter_bank_partition(shard_index,'support'))
        assert torch.equal(torch.cat([v['features'] for v in recovered]),bank['support_features'])
        assert sum(len(v['sample_ids']) for v in recovered) == 80
        records[0]['sha256'] = '0'*64
        shard_index.write_text(json.dumps({'schema':'LA_SHARDED_BANK_V1','manifest':full,'partitions':{'support':records}}),encoding='utf-8')
        rejected(lambda:list(iter_bank_partition(shard_index,'support')))
        table = {}
        for part in ('support','test','validation','calibration'):
            table[part] = []
            for start in range(0,len(full[part]),13):
                table[part].append(write_feature_shard(shard_dir,part,100+len(table[part]),
                    bank[part+'_features'][start:start+13],full[part][start:start+13]))
        common = {k:bank[k] for k in ('manifest','text_prototypes','text_template_features','text_templates','logit_scale','metadata')}
        torch.save({'schema':'LA_SHARDED_BANK_HEADER_V1',**common},shard_dir/'header.pt')
        shard_index.write_text(json.dumps({'schema':'LA_SHARDED_BANK_V1','manifest':full,'metadata':bank['metadata'],
            'header':{'path':'header.pt','sha256':file_sha256(shard_dir/'header.pt')},
            'feature_dimension':4,'augmentations':3,'partitions':table}),encoding='utf-8')
        assert validate_sharded_index(shard_index,True)['N_support']==80
        restored = materialize_sharded_bank(shard_index,max_feature_bytes=100000)
        assert torch.equal(restored['calibration_features'],bank['calibration_features'])
        rejected(lambda:materialize_sharded_bank(shard_index,max_feature_bytes=10))
        checks['bounded_shards_roundtrip_tail_and_SHA_rejection'] = True
        # Native metadata indexers, no traversal of ImageNet pixels.
        aircraft = root/'aircraft';aircraft.mkdir()
        (aircraft/'variants.txt').write_text('class A\nclass B\n',encoding='utf-8')
        for part in ('train','val','test'):
            (aircraft/('images_variant_'+part+'.txt')).write_text(part+'1 class A\n'+part+'2 class B\n',encoding='utf-8')
        aircraft_index = index_aircraft(aircraft)
        assert aircraft_index['test'][1]['label'] == 1
        native = root/'aircraft_index.json';write_index(aircraft_index,native)
        assert len(create_manifest_from_index(native,aircraft,'fgvc_aircraft',1,1)['support']) == 2
        names,train,val = root/'names.txt',root/'train.txt',root/'val.csv'
        names.write_text('n2 class B\nn1 class A\n',encoding='utf-8')
        train.write_text('n1/n1_1 1\nn2/n2_1 2\n',encoding='utf-8')
        val.write_text('ImageId,PredictionString\nval1,n2 0 0 5 5\nval2,n1 0 0 5 5\n',encoding='utf-8')
        im = index_imagenet(names,train,val)
        assert im['classnames'] == ['class A','class B'] and im['test'][0]['label']==1 and not im['val']
        assert im['class_ids']==['n1','n2']
        repeated_names = root/'repeated_names.txt'
        repeated_names.write_text('n2 identical display\nn1 identical display\n',encoding='utf-8')
        im_repeated = index_imagenet(repeated_names,train,val)
        assert len(im_repeated['classnames'])==2 and im_repeated['class_ids']==['n1','n2']
        assert im_repeated['train'][0]['label']!=im_repeated['train'][1]['label']
        assert index_zhou(split,'caltech101')['test'][0]['id'] == zhou['test'][0][0]
        templates,_ = dataset_templates(pinned_clap,'imagenet')
        assert len(templates)==8 and len(set(templates))==8
        assert dataset_templates(pinned_clap,'imagenet')[0]==templates
        rejected(lambda:dataset_templates(pinned_clap,'cifar10'))
        for alias in ('Isunood','iSUN','Lsunood','Sunood','LSUN'):
            rejected(lambda alias=alias:ood_binding(alias))
        assert ood_binding('LSUN_resize')['member_prefix']=='lsun-data/LSUN_resize'
        checks['native_indexers_templates_and_canonical_OOD_names'] = True
        # ZIP storage uses verified member headers and retains the split IDs.
        from PIL import Image
        tiny = io.BytesIO()
        Image.fromarray(np.full((3,4,3),120,dtype=np.uint8)).save(tiny,format='PNG')
        archive_path = root/'synthetic_images.zip'
        with zipfile.ZipFile(archive_path,'w') as archive:
            for rows in zhou.values():
                for image_id,_,_ in rows:
                    archive.writestr('prefix/'+image_id,tiny.getvalue())
        zipped = index_zhou(split,'caltech101',archive_path=archive_path,member_prefix='prefix/')
        zipped_path = root/'zipped_index.json';write_index(zipped,zipped_path)
        zipped_manifest = create_manifest_from_index(zipped_path,root,'caltech101',1,1)
        assert verify_source_storage(zipped_manifest,root)['storage_counts']['zip_image']==6
        zipped_reader = SourceImageReader(root)
        assert np.asarray(zipped_reader(zipped_manifest['test'][0])).shape==(3,4,3)
        zipped_reader.close()
        rejected(lambda:index_zhou(split,'caltech101',archive_path=archive_path,member_prefix='wrong/'))
        checks['ZIP_locators_header_validation_and_synthetic_image_reader'] = True
        # Pixel-space transformations: permutation independent, fixed seed, no mutation.
        pixels = np.full((16,17,3),.5,dtype=np.float32)
        original = pixels.copy()
        noise = corrupt_pixels(pixels,'gaussian_noise',1,sample_id='same-id')
        assert np.array_equal(noise,corrupt_pixels(pixels,'gaussian_noise',1,sample_id='same-id'))
        assert not np.array_equal(noise,corrupt_pixels(pixels,'gaussian_noise',1,sample_id='other-id'))
        np.testing.assert_allclose(corrupt_pixels(pixels,'gaussian_blur',2,sample_id='x'),pixels,atol=1e-7)
        np.testing.assert_allclose(corrupt_pixels(pixels,'brightness',1,sample_id='x'),pixels*.8,atol=1e-7)
        for condition in ('gaussian_noise','gaussian_blur','brightness'):
            assert corrupt_pixels(pixels,condition,3,sample_id='x').shape == pixels.shape
        assert assert_protocol_spec()['parameters_match']
        assert np.array_equal(pixels,original)
        assert np.array_equal(np.moveaxis(noise,-1,0),corrupt_pixels(np.moveaxis(pixels,-1,0),'gaussian_noise',1,sample_id='same-id',layout='CHW'))
        rejected(lambda:corrupt_pixels(pixels*3,'brightness',1,sample_id='x'))
        checks['pixel_corruptions_fixed_RGB_and_stable_ID_seeds'] = True
        # SigLIP inventory is config-only and refuses incomplete pinned assets.
        sig = root/'siglip';sig.mkdir()
        (sig/'config.json').write_text('{"model_type":"siglip"}',encoding='utf-8')
        assert inspect_siglip_assets(sig)['missing_files']
        manifest_path = root/'model_manifest.json'
        manifest_path.write_text(json.dumps({'schema':'LA_LOCAL_MODEL_ASSETS_V1','files':[{'path':'config.json','sha256':file_sha256(sig/'config.json')}]}),encoding='utf-8')
        rejected(lambda:verify_local_asset_manifest(sig,manifest_path))
        checks['SigLIP_config_only_preflight_rejects_missing_assets'] = True
        # Dummy native processor traces original test geometry and 224 train view.
        from types import SimpleNamespace
        from PIL import Image
        class DummyProcessor:
            def __init__(self):
                self.calls = []
                self.image_processor = SimpleNamespace(image_mean=[.5]*3,image_std=[.5]*3,
                    to_dict=lambda:{'do_resize':True,'size':{'height':224,'width':224},'do_normalize':True})
            def __call__(self,**kwargs):
                self.calls.append(kwargs)
                if 'images' in kwargs:
                    return {'pixel_values':torch.zeros(len(kwargs['images']),3,224,224)}
                assert kwargs['padding']=='max_length'
                return {'input_ids':torch.ones(len(kwargs['text']),64,dtype=torch.int64)}
        dummy_model = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(image_size=224)),
            logit_bias=torch.tensor(0.),logit_scale=torch.tensor(1.),
            get_image_features=lambda **kwargs:kwargs['pixel_values'].mean((-1,-2)),
            get_text_features=lambda **kwargs:kwargs['input_ids'].float()[:,:3])
        dummy_processor = DummyProcessor()
        dummy = SigLIPBackend(dummy_model,dummy_processor)
        train_t,test_t = make_transforms(dummy,'siglip')
        original_image = Image.fromarray(np.zeros((20,30,3),dtype=np.uint8))
        assert test_t(original_image).shape == (3,224,224)
        assert dummy_processor.calls[-1]['images'][0].size == (30,20)
        assert train_t(original_image).shape == (3,224,224)
        assert dummy_processor.calls[-1]['images'][0].size == (224,224)
        assert dummy.encode_text(['fixture'],'cpu').shape == (1,3)
        checks['SigLIP_dummy_native_test_processor_and_train_geometry'] = True
        from .build_bank import main as build_main
        plan = root/'metadata_plan'
        common_cli = ['--dataset','caltech101','--split',str(split),'--image-root',str(root),
            '--clip-source',str(pinned_clap),
            '--weights',str(root/'not_loaded.pt'),'--device','cpu']
        build_main(common_cli+['--output',str(plan),'--plan-only'])
        assert not json.loads((plan/'extraction_plan.json').read_text())['weights_loaded']
        gate = json.loads((workspace/'execution_tracking/revision_review_gate_20261030.json').read_text(encoding='utf-8'))
        if gate.get('new_model_prediction_or_temperature_reevaluation_allowed') is not True:
            try:
                build_main(common_cli+['--output',str(root/'blocked_real_encoding')])
            except PermissionError:
                assert not (root/'blocked_real_encoding').exists()
            else:
                raise AssertionError('Real feature extraction bypassed execution HOLD')
        checks['metadata_plan_only_and_real_extraction_HOLD'] = True
    assert not torch.cuda.is_initialized()
    report = {'status':'passed','scope':'synthetic_CPU_engineering_only','checks':checks,
              'synthetic_fixture':True,'torch':str(torch.__version__),'numpy':str(np.__version__),
              'official_CLAP_source_zip_sha256':source_zip_sha256,
              'cuda_initialized':False,'real_images_encoded':False,'real_weights_loaded':False,
              'network_used':False,'SSH_used':False,'research_training_started':False,
              'limitations':['No real frozen encoder execution or remote staging validation',
                 'Sharded data iteration does not certify a tensor runner streams full-ID',
                 'SigLIP assets/dependencies still require offline preparation and a later approved acceptance'],
              'corruption_panel':panel_manifest()}
    out.mkdir(parents=True,exist_ok=False)
    (out/'check_data.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':len(checks),'output':str(out),'research_training_started':False}))


if __name__ == '__main__':
    main()
