"""Synthetic local image-byte audit tests; no encoder or scientific model."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from .source_identity import hash_rows,bind_manifest
from .ood_data import SourceImageReader
from .data import _refresh_identity


def check(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    for i,name in enumerate(['a.png','b.png','c.png','d.png']):
        Image.new('RGB',(4,4),(30*i+1,50*i+2,60*i+3)).save(out/name)
    rows=[{'id':name,'label':i%2} for i,name in enumerate(['a.png','b.png','c.png','d.png'])]
    manifest=_refresh_identity(dict(dataset='synthetic',support=rows[:2],test=rows[2:3],
        validation=rows[3:],calibration=rows[3:],unused_validation=[]))
    bound,audit=bind_manifest(manifest,out,audit_path=out/'audit.json')
    assert audit['unique_IDs']==4 and audit['status']=='passed'
    reader=SourceImageReader(out)
    assert np.asarray(reader(bound['support'][0])).shape==(4,4,3)
    assert bound['support'][0]['image_sha256']==hashlib.sha256((out/'a.png').read_bytes()).hexdigest()
    Image.new('RGB',(4,4),(0,0,0)).save(out/'a.png')
    try:reader(bound['support'][0])
    except ValueError:pass
    else:raise AssertionError('Changed original bytes accepted')
    reader.close()
    # ZIP member and native file share the same encoded-image-byte identity.
    with zipfile.ZipFile(out/'source.zip','w') as z:z.write(out/'b.png','b.png')
    with zipfile.ZipFile(out/'source.zip') as z:info=z.getinfo('b.png')
    zr=dict(id='zip/b.png',label=0,storage=dict(kind='zip_image',archive='source.zip',member='b.png',
                                              bytes=info.file_size,crc32=format(info.CRC,'08x')))
    zipped=hash_rows([zr],out)[0]
    assert zipped['image_sha256']==hash_rows([rows[1]],out)[0]['image_sha256']
    reader=SourceImageReader(out);assert reader(zipped).size==(4,4);reader.close()
    duplicate=dict(manifest,support=[rows[1]],test=[zr],validation=[],calibration=[])
    try:bind_manifest(duplicate,out,audit_path=out/'duplicate_audit.json')
    except ValueError:pass
    else:raise AssertionError('Distinct duplicate IDs accepted')
    assert json.loads((out/'duplicate_audit.json').read_text())['status']=='failed_exact_byte_duplicates'
    native=np.arange(6144,dtype=np.uint16).astype(np.uint8).reshape(2,3072)
    with open(out/'data_batch_1','wb') as f:pickle.dump({'data':native},f,protocol=2)
    cr=dict(id='cifar/batch1/row1',label=0,storage=dict(kind='cifar10_python',batch='data_batch_1',row=1))
    cifar=hash_rows([cr],out)[0]
    assert cifar['image_sha256']==hashlib.sha256(native[1].tobytes()).hexdigest()
    assert cifar['image_identity_encoding']=='native_CIFAR10_uint8_CHW_3072_bytes'
    reader=SourceImageReader(out);assert reader(cifar).size==(32,32);reader.close()
    report=dict(status='passed',scope='synthetic_image_byte_engineering_only',checks_count=6,
                real_images_encoder_weights_model_training_GPU_SSH_used=False,
                checks=['one_ID_once_in_val_and_cal','raw_file_SHA_and_reader','changed_original_rejected',
                        'ZIP_and_file_same_byte_identity','distinct_ID_duplicate_failure_saved','native_CIFAR_original_bytes'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);check(p.parse_args().output)
