"""Raw original-image byte identities, never compressed-file-name identities."""
import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import zipfile

from .data import _relative_id,_refresh_identity,canonical_hash


class SourceBytes:
    """One ZIP and one native CIFAR batch resident; no image decoding."""
    def __init__(self,root):
        self.root=Path(root);self.zip=None;self.zip_name=None;self.batch=None;self.batch_name=None

    def read(self,row):
        storage=row.get('storage',{'kind':'image','path':row['id']});kind=storage['kind']
        if kind=='image':
            return (self.root/_relative_id(storage['path'])).read_bytes(),'original_encoded_image_bytes'
        if kind=='zip_image':
            name=_relative_id(storage['archive'])
            if self.zip_name!=name:
                if self.zip is not None:self.zip.close()
                self.zip=zipfile.ZipFile(self.root/name);self.zip_name=name
            member=_relative_id(storage['member']);info=self.zip.getinfo(member)
            if info.file_size!=storage['bytes'] or format(info.CRC,'08x')!=storage['crc32']:
                raise ValueError('Source archive header changed: '+row['id'])
            return self.zip.read(member),'original_encoded_image_bytes'
        if kind=='cifar10_python':
            from .ood_data import read_cifar_pickle,_get
            name=_relative_id(storage['batch'])
            if self.batch_name!=name:
                self.batch=_get(read_cifar_pickle((self.root/name).read_bytes()),'data');self.batch_name=name
            index=int(storage['row'])
            if not 0<=index<len(self.batch):raise ValueError('CIFAR original row outside source batch')
            return self.batch[index].tobytes(),'native_CIFAR10_uint8_CHW_3072_bytes'
        raise ValueError('Unknown original storage kind')

    def close(self):
        if self.zip is not None:self.zip.close()


def hash_rows(rows,image_root):
    result=[];reader=SourceBytes(image_root)
    try:
        for row in rows:
            raw,encoding=reader.read(row);digest=hashlib.sha256(raw).hexdigest()
            if row.get('image_sha256') not in (None,digest) or row.get('image_identity_encoding') not in (None,encoding):
                raise ValueError('Original image bytes differ from their prior identity: '+row['id'])
            result.append(dict(row,image_sha256=digest,image_identity_encoding=encoding,image_identity_bytes=len(raw)))
    finally:reader.close()
    return result


def bind_manifest(manifest,image_root,*,audit_path=None):
    """Hash each unique original once; exact-byte duplicates stop before fitting.

    Calibration is a declared subset of validation, so the same ID in those
    fields is expected. Distinct IDs with identical bytes are retained in the
    failure audit; no image is silently removed. Reencoded semantic duplicates
    are not detected by this byte-level audit.
    """
    value=copy.deepcopy(manifest);by_id={};roles={}
    for role in ('support','test','validation','calibration','unused_validation'):
        for row in value.get(role,[]):
            prior=by_id.get(row['id'])
            if prior is not None and prior.get('label')!=row.get('label'):
                raise ValueError('One source ID has incompatible labels')
            by_id[row['id']]=row;roles.setdefault(row['id'],[]).append(role)
    flowers_policy=value.get('sampling_policy')=='Flowers102_at_most_shot_original_split_v1'
    if flowers_policy:
        from .flowers_exact_input import validate_manifest_policy,verify_archive,validate_observed_duplicates
        validate_manifest_policy(value);verify_archive(image_root)
    imagenet_policy=value.get('dataset')=='imagenet'
    if imagenet_policy:
        from .imagenet_exact_input import validate_manifest_policy,validate_observed_duplicates
        validate_manifest_policy(value)
    rows=hash_rows(list(by_id.values()),image_root);table={r['id']:r for r in rows};groups={}
    for row in rows:
        groups.setdefault((row['image_identity_encoding'],row['image_sha256']),[]).append(row['id'])
    duplicates=[dict(encoding=k[0],sha256=k[1],ids=ids,roles={i:roles[i] for i in ids})
                for k,ids in groups.items() if len(ids)>1]
    audit=dict(schema='LA_ORIGINAL_BYTE_IDENTITY_AUDIT_V1',unique_IDs=len(rows),
        duplicate_distinct_ID_groups=duplicates,status='failed_exact_byte_duplicates' if duplicates else 'passed',
        decoding_or_model_execution_performed=False,reencoded_or_semantic_duplicates_checked=False,
        original_identity_table_sha256=canonical_hash([{k:r[k] for k in ('id','image_sha256','image_identity_encoding','image_identity_bytes')} for r in rows]))
    if flowers_policy:
        audit['exact_original_split_duplicate_policy']=validate_observed_duplicates(rows,roles,duplicates)
        audit['status']='passed_preserved_user_authorized_exact_original_split_duplicates'
    if imagenet_policy:
        audit['exact_original_split_duplicate_policy']=validate_observed_duplicates(rows,roles,duplicates)
        audit['status']='passed_preserved_user_authorized_exact_ImageNet_original_duplicates'
    if audit_path:
        Path(audit_path).write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if duplicates and not flowers_policy and not imagenet_policy:
        raise ValueError('Distinct source IDs have identical original bytes; resolve the saved audit before encoding')
    for role in ('support','test','validation','calibration','unused_validation'):
        if role in value:value[role]=[dict(table[r['id']]) for r in value[role]]
    value['original_byte_identity_audit']=audit
    return _refresh_identity(value),audit


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True)
    p.add_argument('--image-root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    value,audit=bind_manifest(json.loads(Path(a.manifest).read_text(encoding='utf-8')),a.image_root,
                              audit_path=out/'original_identity_audit.json')
    (out/'manifest.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':audit['status'],'unique_IDs':audit['unique_IDs'],'manifest_hash':value['identity_hash']}))


if __name__=='__main__':main()
