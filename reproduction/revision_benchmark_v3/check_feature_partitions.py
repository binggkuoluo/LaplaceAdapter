"""Dummy-encoder synthetic CPU acceptance of standalone feature partitions."""
import argparse
import ast
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image

from .feature_partitions import (extract_partition,partition_plan,save_partition,
                                 validate_partition,create_ood_source_index,_pixels)
from .feature_partitions import export_encoder_metadata
from .corruptions import corrupt_pixels
from .data import file_sha256


def rejects(fn,errors=(ValueError,PermissionError,FileExistsError)):
    try:
        fn()
    except errors:
        return
    raise AssertionError('Expected explicit rejection')


class DummyEncoder:
    def __init__(self,size=8):
        self.image_size,self.mean,self.std = size,(.5,.5,.5),(.5,.5,.5)
        self.seen = []

    def encode_image(self,pixels):
        self.seen.append(pixels.clone())
        # A synthetic reduction, not a learned or loaded model.
        return torch.cat([pixels.mean((-1,-2))+2.,pixels.square().mean((-1,-2))+1.],dim=1)


class DummyNativeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self,*,images,do_normalize=True,do_resize=True,do_rescale=True,return_tensors='pt'):
        self.calls.append({'sizes':[getattr(v,'size',None) if isinstance(v,Image.Image) else list(v.shape) for v in images],
                           'normalize':do_normalize,'resize':do_resize,'rescale':do_rescale})
        values = []
        for image in images:
            if do_resize:
                assert isinstance(image,Image.Image)
                image = image.resize((224,224),Image.Resampling.BICUBIC)
            value = np.asarray(image,dtype=np.float32)
            if do_rescale:
                value = value/255.
            if do_normalize:
                value = (value-.5)/.5
            values.append(np.moveaxis(value,-1,0))
        result = np.stack(values)
        return {'pixel_values':torch.from_numpy(result.copy()) if return_tensors=='pt' else result}


class DummySigLIP(DummyEncoder):
    def __init__(self):
        super().__init__(224)
        self.native = DummyNativeProcessor()
        self.processor = SimpleNamespace(image_processor=self.native)

    def preprocess_images(self,images):
        return self.native(images=images)['pixel_values']


def meta(backend,kind='clip'):
    result = {'synthetic_fixture':True,'feature_dtype':'float32','stored_features':'raw_unnormalized',
              'TF32':False,'image_size':[backend.image_size]*2,'image_mean':list(backend.mean),
              'image_std':list(backend.std),'interpolation':'bicubic',
              'test_transform':'resize_short_edge_{}_center_crop_{}'.format(backend.image_size,backend.image_size)}
    if kind=='siglip':
        result.update(test_transform='siglip_native_processor_resize_224x224_normalize',
                      processor_source='pinned_model_native_processor')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    args = parser.parse_args(argv)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    checks = {}
    with tempfile.TemporaryDirectory(prefix='v3_partition_fixture_') as temporary:
        root = Path(temporary)
        rows = []
        for i in range(3):
            image_id = 'synthetic/'+str(i)+'.png'
            (root/image_id).parent.mkdir(parents=True,exist_ok=True)
            array = np.full((19+i,31-i,3),128+i,dtype=np.uint8)
            Image.fromarray(array).save(root/image_id)
            rows.append({'id':image_id,'label':i%2})
        source = root/'source.json'
        source.write_text(json.dumps({'schema':'LA_FEATURE_SOURCE_INDEX_V1','dataset_id':'synthetic_fixture',
            'source_role':'id_test','synthetic_fixture':True,'rows':rows,'provenance':{'synthetic_fixture':True}}),encoding='utf-8')
        ids = [r['id'] for r in rows]
        backend = DummyEncoder()
        common = dict(source_index=source,ids=ids,image_root=root,backend=backend,
                      backend_kind='clip',encoder_metadata=meta(backend),device='cpu',diagnostic=True)
        clean = extract_partition(kind='clean',batch_size=2,**common)
        assert clean['role']=='id_test' and clean['ids']==ids and clean['labels'].tolist()==[0,1,0]
        assert validate_partition(clean)['N']==3
        reverse = extract_partition(kind='clean',**{**common,'ids':ids[::-1]})
        assert torch.equal(reverse['features'],clean['features'].flip(0))
        assert reverse['ids_sha256']!=clean['ids_sha256']
        rejects(lambda:partition_plan(source,ids[:1],kind='clean'))
        assert partition_plan(source,ids[:1],kind='clean',allow_subset=True)['subset']
        rejects(lambda:partition_plan(source,[ids[0],ids[0]],kind='clean'))
        checks['fixed_ID_order_subset_and_label_contract'] = True
        calibrated = extract_partition(kind='calibration',**common)
        assert calibrated['role']=='calibration' and calibrated['labels'].tolist()==clean['labels'].tolist()
        outside = extract_partition(kind='ood',**common)
        assert outside['role']=='ood' and (outside['labels']==-1).all()
        from .evaluation import _ood_inputs
        minimal_bank = {'text_prototypes':torch.ones(2,6),'metadata':{'synthetic_fixture':True}}
        accepted,receipt = _ood_inputs({'synthetic_fixture':outside},minimal_bank,diagnostic=True)
        assert len(accepted['ood::synthetic_fixture']['ids'])==3
        rejects(lambda:_ood_inputs({'wrong_role':clean},minimal_bank,diagnostic=True))
        checks['OOD_payload_direct_evaluation_bridge_and_calibration_role'] = True
        corrupted = extract_partition(kind='corruption',corruption='brightness',severity=1,**common)
        assert corrupted['role']=='id_test' and corrupted['partition_kind']=='corruption'
        expected = ((128/255.)*.8-.5)/.5
        np.testing.assert_allclose(backend.seen[-1][0].numpy(),expected,atol=1e-6)
        noise1 = extract_partition(kind='corruption',corruption='gaussian_noise',severity=3,batch_size=1,**common)
        noise3 = extract_partition(kind='corruption',corruption='gaussian_noise',severity=3,batch_size=3,**common)
        assert torch.equal(noise1['features'],noise3['features'])
        assert noise1['ids']==clean['ids'] and torch.equal(noise1['labels'],clean['labels'])
        rejects(lambda:extract_partition(kind='clean',corruption='brightness',severity=1,**common))
        checks['CLIP_corruption_after_geometry_before_normalization_no_uint8_roundtrip'] = True
        native = DummySigLIP()
        native_meta = meta(native,'siglip')
        native_clean = extract_partition(kind='clean',**{**common,'backend':native,'backend_kind':'siglip','encoder_metadata':native_meta})
        assert native.native.calls[0]['sizes'][0]==(31,19)
        before = len(native.native.calls)
        native_corrupt = extract_partition(kind='corruption',corruption='brightness',severity=3,
            **{**common,'backend':native,'backend_kind':'siglip','encoder_metadata':native_meta})
        first,second = native.native.calls[before:before+2]
        assert first['normalize'] is False and first['resize'] is True and first['rescale'] is True
        assert second['normalize'] is True and second['resize'] is False and second['rescale'] is False
        np.testing.assert_allclose(native.seen[-1][0].numpy(),((128/255.)*.4-.5)/.5,atol=1e-6)
        assert native_clean['metadata']['test_transform']==native_corrupt['metadata']['test_transform']
        checks['SigLIP_native_geometry_then_continuous_corruption_then_normalization'] = True
        path = root/'saved'
        saved = save_partition(outside,path)
        restored = torch.load(path/'features.pt',map_location='cpu',weights_only=True)
        assert validate_partition(restored)==validate_partition(outside)
        assert saved['feature_package_sha256']==file_sha256(path/'features.pt')
        tampered = copy.deepcopy(restored);tampered['features'][0,0] += .01
        rejects(lambda:validate_partition(tampered))
        rejects(lambda:save_partition(outside,path))
        bank_path = root/'safe_bank_header.pt'
        torch.save({'schema':'LA_SHARDED_BANK_HEADER_V1','metadata':meta(backend),'text_prototypes':torch.ones(2,6)},bank_path)
        encoder_json = root/'encoder_metadata.json'
        exported = export_encoder_metadata(bank_path,encoder_json)
        assert exported['metadata']==meta(backend) and exported['reference_feature_dimension']==6
        rejects(lambda:export_encoder_metadata(bank_path,encoder_json))
        checks['safe_package_roundtrip_hash_and_no_overwrite'] = True
        # Marking real metadata never grants a synthetic bypass or touches pixels.
        real_meta = dict(meta(backend),synthetic_fixture=False)
        before = len(backend.seen)
        rejects(lambda:extract_partition(kind='clean',**{**common,'diagnostic':False,'encoder_metadata':real_meta}))
        assert len(backend.seen)==before
        rejects(lambda:create_ood_source_index(root/'Isun-data.zip','Isunood'))
        checks['real_extraction_HOLD_and_unknown_OOD_alias_rejection'] = True
    assert not torch.cuda.is_initialized()
    files = [Path(__file__),Path(__file__).with_name('feature_partitions.py')]
    for path in files:
        ast.parse(path.read_text(encoding='utf-8'))
    result = {'schema':'LA_FEATURE_PARTITION_ENGINEERING_CHECK_V1','status':'passed',
        'scope':'dummy_encoder_and_synthetic_CPU_images_only','checks':checks,
        'source_SHA256':{p.name:file_sha256(p) for p in files},
        'real_weights_loaded':False,'real_image_pixels_read':False,'CUDA_initialized':False,
        'training_or_real_model_prediction_started':False,'SSH_used':False,'download_or_install':False,
        'limitations':['Native SigLIP processor behavior is path-tested with a dummy; real dependency/checkpoint acceptance remains HOLD',
                       'No actual OOD or corruption performance is measured']}
    out.mkdir(parents=True,exist_ok=False)
    (out/'check_feature_partitions.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':len(checks),'output':str(out)}))


if __name__=='__main__':
    main()
