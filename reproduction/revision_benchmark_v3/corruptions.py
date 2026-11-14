"""Fixed RGB pixel-space diagnostic corruptions, before VLM normalization.

Not adversarial attacks. Geometry must already be applied. A stable image ID
seeds each condition independently of method/backbone and batch order.
"""
import hashlib
import json
import math
from .portable_paths import records_root
from pathlib import Path
import numpy as np


PANEL = {
    'gaussian_noise':{i+1:{'std':s} for i,s in enumerate([.02,.05,.10])},
    'gaussian_blur':{i+1:{'sigma':s,'kernel_size':2*int(math.ceil(3*s))+1}
                     for i,s in enumerate([.5,1.,2.])},
    'brightness':{i+1:{'factor':s} for i,s in enumerate([.8,.6,.4])},
}


def assert_protocol_spec(protocol_path=None):
    """Engineering drift check against the root-owned common candidate JSON."""
    path = Path(protocol_path or records_root(Path(__file__).resolve().parents[1])/
                'execution_tracking/共同实验协议_候选V0.1_20261030.json')
    spec = json.loads(path.read_text(encoding='utf-8'))['panels']['image_corruption']
    mapping = {'gaussian_noise':('gaussian_noise_sigma','std'),
               'gaussian_blur':('gaussian_blur_sigma','sigma'),
               'brightness':('brightness_factor','factor')}
    for name,(source_key,param) in mapping.items():
        if [PANEL[name][i][param] for i in (1,2,3)] != spec[source_key]:
            raise ValueError('Corruption module drifted from common protocol: '+name)
    if any(v['kernel_size'] != 2*int(math.ceil(3*v['sigma']))+1 for v in PANEL['gaussian_blur'].values()):
        raise ValueError('Gaussian blur kernel support rule changed')
    return {'source':str(path),'status':'passed','parameters_match':True}


def stable_seed(sample_id, corruption, severity, seed=20261030):
    if not isinstance(sample_id,str) or not sample_id:
        raise ValueError('Nonempty stable sample_id required')
    value = 'LA_PIXEL_CORRUPTION_V1\0{}\0{}\0{}\0{}'.format(sample_id,corruption,int(severity),int(seed))
    return int.from_bytes(hashlib.sha256(value.encode('utf-8')).digest()[:8],'big')


def _blur(array,sigma,kernel_size):
    radius = kernel_size//2
    grid = np.arange(-radius,radius+1,dtype=np.float64)
    kernel = np.exp(-0.5*(grid/sigma)**2)
    kernel /= kernel.sum()
    value = array.astype(np.float64)
    # Reflection padding, explicitly fixed rather than library-version defaults.
    for axis in (0,1):
        pad = [(0,0)]*3
        pad[axis] = (radius,radius)
        padded = np.pad(value,pad,mode='reflect')
        result = np.zeros_like(value)
        for offset,weight in enumerate(kernel):
            slices = [slice(None)]*3
            slices[axis] = slice(offset,offset+value.shape[axis])
            result += weight*padded[tuple(slices)]
        value = result
    return value


def corrupt_pixels(rgb, corruption, severity, *, sample_id, seed=20261030, layout='HWC'):
    """Return a new float32 RGB array in [0,1]; never modify the input."""
    value = np.asarray(rgb)
    if layout not in ('HWC','CHW'):
        raise ValueError('layout must be explicit HWC or CHW')
    if layout == 'CHW':
        value = np.moveaxis(value,0,-1)
    if value.ndim != 3 or value.shape[-1] != 3 or min(value.shape[:2]) < 2:
        raise ValueError('Expected RGB image [H,W,3] with H,W >=2')
    if not np.issubdtype(value.dtype,np.floating) or not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError('Input must be finite floating RGB pixels in [0,1], before normalization')
    if isinstance(severity,bool) or int(severity) != severity or severity not in (1,2,3):
        raise ValueError('severity must be 1, 2 or 3')
    if corruption not in PANEL:
        raise ValueError('Unknown fixed corruption')
    args = PANEL[corruption][severity]
    if corruption == 'gaussian_noise':
        rng = np.random.Generator(np.random.PCG64(stable_seed(sample_id,corruption,severity,seed)))
        result = value.astype(np.float64) + rng.normal(0,args['std'],value.shape)
    elif corruption == 'gaussian_blur':
        result = _blur(value,**args)
    else:
        result = value.astype(np.float64)*args['factor']
    result = np.clip(result,0,1).astype(np.float32)
    return np.moveaxis(result,-1,0) if layout == 'CHW' else result


def panel_manifest(seed=20261030):
    return {'schema':'LA_PIXEL_CORRUPTION_PANEL_V1','seed':int(seed),'parameters':PANEL,
            'space':'RGB_float_0_1_after_geometry_before_backbone_normalization',
            'noise_rng':'NumPy_Generator_PCG64_normal',
            'seed_rule':'sha256_LA_PIXEL_CORRUPTION_V1_sample_id_condition_severity_seed_first8bytes_big',
            'blur_padding':'reflect_numpy_separable_float64_accumulate',
            'output_dtype':'float32','training_corruption':False,'adversarial_attack':False}
