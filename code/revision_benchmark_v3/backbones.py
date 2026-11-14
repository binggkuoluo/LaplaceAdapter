"""Offline-only frozen encoder interfaces. Importing this file loads no weights.

SigLIP API source: https://huggingface.co/docs/transformers/model_doc/siglip
Candidate checkpoint: google/siglip-base-patch16-224. Its categorical softmax
adapter extension is an explicitly different readout from native pairwise sigmoid.
"""
import json
import math
import os
import re
from pathlib import Path

from .data import _relative_id, file_sha256


def inspect_siglip_assets(directory):
    """Stat/config inspection only: no ML import, download, or weight load."""
    root = Path(directory)
    required = ['config.json','preprocessor_config.json','tokenizer_config.json','special_tokens_map.json']
    missing = [name for name in required if not (root/name).is_file()]
    tokenizer = [name for name in ('tokenizer.json','spiece.model') if (root/name).is_file()]
    weight_names = [name for name in ('model.safetensors','pytorch_model.bin',
                                     'model.safetensors.index.json','pytorch_model.bin.index.json') if (root/name).is_file()]
    if not (root/'spiece.model').is_file():
        missing.append('spiece.model (pinned slow tokenizer)')
    if not weight_names:
        missing.append('model.safetensors OR pytorch_model.bin OR complete indexed shards')
    shards = []
    for name in weight_names:
        if name.endswith('.index.json'):
            index = json.loads((root/name).read_text(encoding='utf-8'))
            shards.extend(sorted(set(index['weight_map'].values())))
    for shard in shards:
        if not (root/_relative_id(shard)).is_file():
            missing.append(shard)
    config = json.loads((root/'config.json').read_text(encoding='utf-8')) if (root/'config.json').is_file() else {}
    if config and config.get('model_type') != 'siglip':
        raise ValueError('This backend accepts SigLIP, not an implicit SigLIP2/CLIP alias')
    return {'backend':'hf_siglip','path':str(root),'exists':root.is_dir(),
            'missing_files':missing,'config_model_type':config.get('model_type'),
            'weight_files':weight_names+shards,'tokenizer_files':tokenizer,
            'ready_by_file_presence_only':not missing,'weights_loaded':False,
            'source':'https://huggingface.co/docs/transformers/model_doc/siglip'}


def verify_local_asset_manifest(directory,manifest_path):
    root = Path(directory)
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('schema') != 'LA_LOCAL_MODEL_ASSETS_V1' or not manifest.get('files'):
        raise ValueError('Explicit pinned local model asset manifest required')
    if manifest.get('model_id') != 'google/siglip-base-patch16-224' or not re.fullmatch('[0-9a-f]{40}',str(manifest.get('revision',''))):
        raise ValueError('Pin the exact SigLIP model_id and 40-character source revision')
    names = set()
    for row in manifest['files']:
        name = _relative_id(row['path'])
        if name in names or file_sha256(root/name) != row['sha256']:
            raise ValueError('Duplicate file or local model SHA mismatch: ' + name)
        names.add(name)
    inspection = inspect_siglip_assets(root)
    required = {'config.json','preprocessor_config.json','tokenizer_config.json','special_tokens_map.json'}
    required.update(inspection['weight_files']+inspection['tokenizer_files'])
    if inspection['missing_files'] or not required.issubset(names):
        raise ValueError('Asset manifest does not cover all required local model files')
    return manifest


class CLIPBackend:
    def __init__(self,model,tokenize,module_path):
        self.model,self.tokenize = model,tokenize
        self.mean = (.48145466,.4578275,.40821073)
        self.std = (.26862954,.26130258,.27577711)
        self.image_size = 224
        self.metadata = {'backend':'openai_clip','implementation':module_path,
                         'native_readout':'contrastive_logits', 'shared_scalar_logit_bias':0.0}

    def encode_image(self,pixels):
        return self.model.encode_image(pixels)

    def encode_text(self,texts,device):
        return self.model.encode_text(self.tokenize(texts).to(device))

    def scale(self):
        return float(self.model.logit_scale.exp().detach().cpu())


class SigLIPBackend:
    def __init__(self,model,processor):
        self.model,self.processor = model,processor
        self.image_size = int(model.config.vision_config.image_size)
        self.mean = tuple(processor.image_processor.image_mean)
        self.std = tuple(processor.image_processor.image_std)
        self.metadata = {'backend':'hf_siglip', 'native_readout':'independent_pairwise_sigmoid',
                         'adapter_readout':'categorical_softmax_extension',
                         'shared_scalar_logit_bias':float(model.logit_bias.detach().cpu().reshape(-1)[0]),
                         'scalar_bias_softmax_effect':'cancels_across_classes; retained for raw-logit energy provenance',
                         'text_padding':'max_length','template_policy':'shared_dataset_templates_extension',
                         'image_geometry':'train_RRC_flip_then_native_processor;test_native_processor_on_original_RGB',
                         'processor_config':processor.image_processor.to_dict(),
                         'source':'https://huggingface.co/docs/transformers/model_doc/siglip'}

    def encode_image(self,pixels):
        value = self.model.get_image_features(pixel_values=pixels)
        if not hasattr(value,'shape'):
            raise RuntimeError('Pinned SigLIP API must return raw tensor get_image_features; inspect installed version')
        return value

    def preprocess_images(self,images):
        """Native processor geometry/normalization; no implicit CLIP center crop."""
        return self.processor(images=images,return_tensors='pt')['pixel_values']

    def encode_text(self,texts,device):
        tokens = self.processor(text=texts,padding='max_length',truncation=True,return_tensors='pt')
        tokens = {k:v.to(device) for k,v in tokens.items() if k in ('input_ids','attention_mask','position_ids')}
        value = self.model.get_text_features(**tokens)
        if not hasattr(value,'shape'):
            raise RuntimeError('Pinned SigLIP API must return raw tensor get_text_features')
        return value

    def scale(self):
        return float(self.model.logit_scale.exp().detach().cpu())


def load_backend(kind, *, weights, device='cpu', clip_source=None,
                 expected_weights_sha256=None, model_assets_manifest=None):
    """Explicit execution entry point. Never called by inventory/engineering checks."""
    import sys
    from .permissions import require_execution
    require_execution('predict',diagnostic=False,metadata={},device=device)
    if kind == 'clip':
        if not clip_source or not expected_weights_sha256 or file_sha256(weights) != expected_weights_sha256.lower():
            raise ValueError('Pinned CLIP source and verified weight SHA required')
        sys.path.insert(0,str(clip_source))
        import clip
        model,_ = clip.load(str(Path(weights)),device='cpu',jit=False)
        backend = CLIPBackend(model,clip.tokenize,str(clip.__file__))
    elif kind == 'siglip':
        if not model_assets_manifest:
            raise ValueError('SigLIP requires complete local file SHA manifest; model IDs/URLs are not accepted')
        verify_local_asset_manifest(weights,model_assets_manifest)
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        from importlib.metadata import version
        if version('transformers') != '4.45.2':
            raise RuntimeError('SigLIP backend is pinned to transformers==4.45.2; prepare offline dependencies explicitly')
        from transformers import AutoProcessor, SiglipModel
        processor = AutoProcessor.from_pretrained(str(Path(weights).resolve()),local_files_only=True,trust_remote_code=False,use_fast=False)
        model = SiglipModel.from_pretrained(str(Path(weights).resolve()),local_files_only=True,trust_remote_code=False)
        backend = SigLIPBackend(model,processor)
        backend.metadata.update(transformers_version=version('transformers'),tokenizer_backend='pinned_slow_SiglipTokenizer')
    else:
        raise ValueError('Unknown explicit backbone backend')
    backend.model = backend.model.float().to(device).eval()
    for parameter in backend.model.parameters():
        parameter.requires_grad_(False)
    if not math.isfinite(backend.scale()) or backend.scale() <= 0:
        raise ValueError('Backbone logit scale is invalid')
    return backend
