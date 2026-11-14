"""Local source indexes and explicit CIFAR/OOD identities; never downloads.

Index builders read annotation metadata or CIFAR batch labels, without image
decoding/re-encoding. This module does not select models or calculate scores.
"""
import csv
import io
import json
import pickle
import zipfile
from pathlib import Path

from .data import _relative_id, canonical_hash, file_sha256


DATASET_NAMES = {
    'caltech101':'Caltech101','oxford_pets':'OxfordPets',
    'stanford_cars':'StanfordCars','oxford_flowers':'OxfordFlowers',
    'food101':'Food101','fgvc_aircraft':'FGVCAircraft','sun397':'SUN397',
    'dtd':'DescribableTextures','eurosat':'EuroSAT','ucf101':'UCF101',
    'imagenet':'ImageNet','cifar10':'CIFAR10',
}


def _finalize(dataset, classnames, partitions, provenance, class_ids=None):
    if dataset not in DATASET_NAMES or not classnames or any(not isinstance(v,str) or not v.strip() for v in classnames):
        raise ValueError('Unknown dataset or invalid display class names')
    if class_ids is not None and (len(class_ids)!=len(classnames) or len(set(class_ids))!=len(class_ids)
                                  or any(not isinstance(v,str) or not v for v in class_ids)):
        raise ValueError('Class identity IDs must be unique and align with integer labels')
    ids = set()
    for partition in ('train','val','test'):
        for row in partitions.get(partition,[]):
            image_id = _relative_id(row['id'])
            if image_id in ids or not 0 <= row['label'] < len(classnames):
                raise ValueError('Repeated source ID or invalid label: ' + image_id)
            ids.add(image_id)
    value = {'schema':'LA_SOURCE_INDEX_V1','dataset':dataset,
             'classnames':list(classnames),'provenance':provenance,
             **{k:partitions.get(k,[]) for k in ('train','val','test')}}
    if class_ids is not None:
        value['class_ids'] = list(class_ids)
    value['index_content_hash'] = canonical_hash(value)
    return value


def index_zhou(path, dataset, *, archive_path=None, member_prefix=None):
    source = json.loads(Path(path).read_text(encoding='utf-8'))
    names, partitions = {}, {}
    for partition in ('train','val','test'):
        rows = []
        for image_id,label,name in source.get(partition,[]):
            label = int(label)
            if label in names and names[label] != name:
                raise ValueError('Class mapping mismatch')
            names[label] = str(name)
            rows.append({'id':_relative_id(image_id),'label':label})
        partitions[partition] = rows
    if sorted(names) != list(range(len(names))):
        raise ValueError('Labels must be contiguous from zero')
    provenance = {'kind':'zhou_json','metadata_path':str(path),'sha256':file_sha256(path)}
    if archive_path is not None:
        if not member_prefix:
            raise ValueError('An explicitly audited ZIP member_prefix is required')
        prefix = _relative_id(member_prefix).rstrip('/')+'/'
        archive_path = Path(archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            non_dirs = [row for row in archive.infolist() if not row.is_dir()]
            infos = {row.filename:row for row in non_dirs}
            if len(infos) != len(non_dirs):
                raise ValueError('Duplicate ZIP member names are forbidden')
            for rows in partitions.values():
                for row in rows:
                    member = prefix+row['id']
                    if member not in infos:
                        raise ValueError('Split image missing from explicit ZIP prefix: '+member)
                    info = infos[member]
                    row['storage'] = {'kind':'zip_image','archive':archive_path.name,'member':member,
                                      'crc32':format(info.CRC,'08x'),'bytes':info.file_size}
            central = [(r.filename,r.CRC,r.file_size,r.compress_size) for r in archive.infolist()]
        provenance.update(storage='zip_image',archive_path=str(archive_path),
                          archive_bytes=archive_path.stat().st_size,
                          central_directory_sha256=canonical_hash(central),
                          CRC_performed=False,member_prefix=prefix)
    return _finalize(dataset,[names[i] for i in range(len(names))],partitions,provenance)


def index_aircraft(data_root):
    root = Path(data_root)
    variants = (root/'variants.txt').read_text(encoding='utf-8').splitlines()
    variants = [s.strip() for s in variants if s.strip()]
    mapping, partitions, sources = {v:i for i,v in enumerate(variants)}, {}, {}
    for part in ('train','val','test'):
        path = root/('images_variant_' + part + '.txt')
        rows = []
        for line in path.read_text(encoding='utf-8').splitlines():
            image_id,name = line.strip().split(' ',1)
            rows.append({'id':'images/' + image_id + '.jpg','label':mapping[name]})
        partitions[part], sources[path.name] = rows,file_sha256(path)
    sources['variants.txt'] = file_sha256(root/'variants.txt')
    return _finalize('fgvc_aircraft',variants,partitions,
                     {'kind':'official_aircraft_variant_metadata','root':str(root),'metadata_sha256':sources})


def index_imagenet(classnames_path, train_index, validation_csv,
                   train_prefix='ILSVRC/Data/CLS-LOC/train',
                   test_prefix='ILSVRC/Data/CLS-LOC/val'):
    """Use actual Kaggle CLS-LOC lists; flat validation needs no file moves.

    Official validation is *test only*. It is never aliased as a calibration
    partition. A separate approved train holdout is needed for ImageNet TS.
    """
    names = {}
    for line in Path(classnames_path).read_text(encoding='utf-8').splitlines():
        synset,name = line.strip().split(' ',1)
        if synset in names:
            raise ValueError('Repeated ImageNet synset')
        names[synset] = name
    synsets = sorted(names)
    mapping = {synset:i for i,synset in enumerate(synsets)}
    train,test = [],[]
    for line in Path(train_index).read_text(encoding='utf-8').splitlines():
        relative = line.split()[0]
        synset = relative.split('/')[0]
        train.append({'id':_relative_id(train_prefix + '/' + relative + '.JPEG'),
                      'label':mapping[synset]})
    with open(validation_csv,encoding='utf-8',newline='') as handle:
        for row in csv.DictReader(handle):
            tokens = row['PredictionString'].split()
            if len(tokens) % 5 or len(set(tokens[::5])) != 1:
                raise ValueError('ImageNet classification validation needs one unique synset per image')
            test.append({'id':_relative_id(test_prefix + '/' + row['ImageId'] + '.JPEG'),
                         'label':mapping[tokens[0]]})
    return _finalize('imagenet',[names[s] for s in synsets],{'train':train,'test':test},
                     {'kind':'CLS_LOC_metadata_flat_validation','label_order':'lexicographic_synset',
                      'metadata_sha256':{str(p):file_sha256(p) for p in (classnames_path,train_index,validation_csv)},
                      'calibration_partition_available':False,
                      'class_identity':'unique_sorted_synset_not_display_name',
                      'display_names_may_repeat':True},class_ids=synsets)


class _CifarUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','_reconstruct'),
                   ('numpy','ndarray'),('numpy','dtype'),('_codecs','encode')}
        if (module,name) not in allowed:
            raise pickle.UnpicklingError('Unsupported CIFAR pickle global: ' + module + '.' + name)
        return super().find_class(module,name)


def read_cifar_pickle(raw):
    return _CifarUnpickler(io.BytesIO(raw),encoding='bytes').load()


def _get(value,key):
    return value[key] if key in value else value[key.encode('ascii')]


def index_cifar10(batch_root, expected_count_per_batch=10000):
    """Read official Python batches (directory), retaining original batch+row IDs."""
    root = Path(batch_root)
    meta = read_cifar_pickle((root/'batches.meta').read_bytes())
    names = [v.decode('utf-8') if isinstance(v,bytes) else str(v) for v in _get(meta,'label_names')]
    if len(names) != 10:
        raise ValueError('CIFAR10 must have 10 classes')
    parts, hashes = {'train':[],'test':[]}, {}
    for name in ['data_batch_'+str(i) for i in range(1,6)] + ['test_batch']:
        path = root/name
        value = read_cifar_pickle(path.read_bytes())
        data,labels = _get(value,'data'),_get(value,'labels')
        if data.shape != (expected_count_per_batch,3072) or len(labels) != expected_count_per_batch:
            raise ValueError('CIFAR batch shape/count mismatch')
        if str(data.dtype) != 'uint8':
            raise ValueError('CIFAR pixels must be uint8')
        partition = 'test' if name == 'test_batch' else 'train'
        for row,label in enumerate(labels):
            parts[partition].append({'id':name + '/row_' + str(row).zfill(5),
                                     'label':int(label),
                                     'storage':{'kind':'cifar10_python','batch':name,'row':row}})
        hashes[name] = file_sha256(path)
    hashes['batches.meta'] = file_sha256(root/'batches.meta')
    return _finalize('cifar10',names,parts,
                     {'kind':'official_cifar10_python','batch_root':str(root),
                      'metadata_sha256':hashes,'images_decoded_or_written':False})


class SourceImageReader:
    """Explicit image/CIFAR locator reader; at most one decoded CIFAR batch cached."""
    def __init__(self,image_root):
        self.root,self._batch_name,self._batch = Path(image_root),None,None
        self._zip_name,self._zip = None,None

    def __call__(self,row):
        from PIL import Image
        if row.get('image_sha256'):
            import hashlib
            from .source_identity import SourceBytes
            if not hasattr(self,'_identity_reader'):
                self._identity_reader=SourceBytes(self.root)
            raw,encoding=self._identity_reader.read(row)
            if hashlib.sha256(raw).hexdigest()!=row['image_sha256'] or encoding!=row.get('image_identity_encoding'):
                raise ValueError('Original image changed after manifest hashing: '+row['id'])
            if encoding=='native_CIFAR10_uint8_CHW_3072_bytes':
                import numpy as np
                return Image.fromarray(np.frombuffer(raw,dtype=np.uint8).reshape(3,32,32).transpose(1,2,0),'RGB')
            with Image.open(io.BytesIO(raw)) as image:
                return image.convert('RGB')
        storage = row.get('storage',{'kind':'image','path':row['id']})
        if storage['kind'] == 'image':
            with Image.open(self.root/_relative_id(storage['path'])) as image:
                return image.convert('RGB')
        if storage['kind'] == 'cifar10_python':
            name = _relative_id(storage['batch'])
            if name != self._batch_name:
                value = read_cifar_pickle((self.root/name).read_bytes())
                self._batch,self._batch_name = _get(value,'data'),name
            index = int(storage['row'])
            if index < 0 or index >= len(self._batch):
                raise ValueError('CIFAR row out of bounds')
            return Image.fromarray(self._batch[index].reshape(3,32,32).transpose(1,2,0),'RGB')
        if storage['kind'] == 'zip_image':
            name = _relative_id(storage['archive'])
            member = _relative_id(storage['member'])
            if name != self._zip_name:
                if self._zip is not None:
                    self._zip.close()
                self._zip,self._zip_name = zipfile.ZipFile(self.root/name),name
            info = self._zip.getinfo(member)
            if format(info.CRC,'08x') != storage['crc32'] or info.file_size != storage['bytes']:
                raise ValueError('ZIP source member changed since indexing')
            with Image.open(io.BytesIO(self._zip.read(member))) as image:
                return image.convert('RGB')
        raise ValueError('Unknown image storage kind; implicit aliases are forbidden')

    def close(self):
        if hasattr(self,'_identity_reader'):
            self._identity_reader.close()
        if self._zip is not None:
            self._zip.close()
            self._zip,self._zip_name = None,None


def verify_source_storage(manifest,image_root):
    """Check all referenced files/member headers before loading model weights."""
    root,zips,seen = Path(image_root),{},set()
    kinds = {}
    try:
        for partition in ('support','test','validation','calibration'):
            for row in manifest.get(partition,[]):
                if row['id'] in seen:
                    continue
                seen.add(row['id'])
                storage = row.get('storage',{'kind':'image','path':row['id']})
                kind = storage['kind']
                kinds[kind] = kinds.get(kind,0)+1
                if kind == 'image':
                    path = root/_relative_id(storage['path'])
                    if not path.is_file():
                        raise FileNotFoundError(path)
                elif kind == 'cifar10_python':
                    path = root/_relative_id(storage['batch'])
                    if not path.is_file() or int(storage['row']) < 0:
                        raise ValueError('Missing CIFAR batch or invalid row')
                elif kind == 'zip_image':
                    name = _relative_id(storage['archive'])
                    if name not in zips:
                        zips[name] = zipfile.ZipFile(root/name)
                    info = zips[name].getinfo(_relative_id(storage['member']))
                    if info.is_dir() or format(info.CRC,'08x') != storage['crc32'] or info.file_size != storage['bytes']:
                        raise ValueError('ZIP member header disagrees with source index')
                else:
                    raise ValueError('Unknown image storage kind')
    finally:
        for archive in zips.values():
            archive.close()
    return {'unique_referenced_IDs':len(seen),'storage_counts':kinds,
            'image_pixels_read':False,'ZIP_member_CRC_checked_on_future_read':True}


OOD_BINDINGS = {
    'TinyImageNet_resize':('imagenet-data.zip','imagenet-data/Imagenet_resize',10000),
    'LSUN_resize':('lsun-data.zip','lsun-data/LSUN_resize',10000),
    'SUN_historical_subset':('SUN-data.zip','SUN-data/SUN',10000),
    'iNaturalist_historical_subset':('iNaturalist-data.zip','iNaturalist-data/iNaturalist',10000),
    'DTD':('dtd-data.zip','dtd-data',5640),
    'OxfordFlowers102':('oxford_flowers-data.zip','oxford_flowers-data/flowers',8189),
}


def ood_binding(dataset_id):
    if dataset_id not in OOD_BINDINGS:
        raise ValueError('Unknown canonical OOD dataset_id (legacy aliases rejected): ' + str(dataset_id))
    archive,prefix,n = OOD_BINDINGS[dataset_id]
    return {'dataset_id':dataset_id,'archive_name':archive,'member_prefix':prefix,
            'expected_image_count':n,'historic_run_input_identity_certified':False}


def write_index(index,path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind',required=True,choices=['zhou','aircraft','imagenet','cifar10'])
    parser.add_argument('--dataset',choices=sorted(DATASET_NAMES))
    parser.add_argument('--source',required=True)
    parser.add_argument('--train-index')
    parser.add_argument('--validation-csv')
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    if args.kind == 'zhou':
        value = index_zhou(args.source,args.dataset)
    elif args.kind == 'aircraft':
        value = index_aircraft(args.source)
    elif args.kind == 'imagenet':
        value = index_imagenet(args.source,args.train_index,args.validation_csv)
    else:
        value = index_cifar10(args.source)
    write_index(value,args.output)
    print(json.dumps({'output':args.output,'dataset':value['dataset'],
                      'counts':{k:len(value[k]) for k in ('train','val','test')},
                      'sha256':file_sha256(args.output),'model_loaded':False}))
