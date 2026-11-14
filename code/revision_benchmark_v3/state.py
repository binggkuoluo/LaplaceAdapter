"""Actual trainable counts and minimal feature-level inference state packages."""
from pathlib import Path
import torch


def parameter_inventory(adapter, optimizer):
    managed = {id(p): p for group in (optimizer.param_groups if optimizer is not None else [])
               for p in group['params'] if p.requires_grad}
    return {'optimizer_trainable_parameters': sum(p.numel() for p in managed.values()),
            'requires_grad_parameters': sum(p.numel() for p in adapter.parameters() if p.requires_grad),
            'manually_updated_parameters_outside_optimizer': sum(
                p.numel() for p in adapter.parameters() if p.requires_grad and id(p) not in managed),
            'components': {name: {'shape': list(p.shape), 'numel': p.numel(), 'dtype': str(p.dtype)}
                           for name, p in adapter.named_parameters() if p.requires_grad},
            'frozen_CLIP_included': False, 'computed_posterior_buffers_are_trainable': False}


def _cpu(tensor):
    return tensor.detach().cpu().clone()


def minimal_payload(adapter):
    method = adapter.method_id
    payload = {'schema': 'LA_FEATURE_INFERENCE_STATE_V1', 'method': method,
               'logit_scale': _cpu(adapter.clip_logit_scale_metadata_only if method == 'LP++'
                                   else adapter.logit_scale)}
    if method == 'BA':
        payload['center'] = _cpu(adapter.text_features_unnorm_mean)
        payload['logstd_per_class'] = _cpu(adapter.text_features_unnorm_logstd)
    elif method in ('LP', 'CrossModal', 'TaskRes_regular'):
        payload['center'] = _cpu(adapter.prototypes)
    elif method in ('TipA', 'TipA-f'):
        payload.update(text=_cpu(adapter.base_text_features),
                       keys=_cpu(adapter.cache_keys if method == 'TipA' else adapter.cache_weights),
                       support_labels=_cpu(adapter.cache_values.argmax(dim=1)),
                       alpha=_cpu(adapter.alpha), beta=_cpu(adapter.beta))
    elif method == 'LP++':
        # Keep the native FP32 operation order: algebraic folding can exceed
        # the 2e-6 probability replay bound on actual high-dimensional banks.
        payload.update(classifier_weight=_cpu(adapter.classifier.weight),
                       classifier_bias=_cpu(adapter.classifier.bias),
                       text_weights=_cpu(adapter.text_weights),alpha_vec=_cpu(adapter.alpha_vec))
        payload['linear_text_term_folded'] = False
        payload['native_LPplusplus_operation_order_preserved'] = True
    else:
        payload['center'] = _cpu(adapter.prototypes)
        if method == 'LA':
            if adapter.ggn_cov is None:
                raise RuntimeError('LA posterior must be built before minimal-state export')
            payload['covariance_diag'] = _cpu(adapter.ggn_cov)
            payload['origin_LA_configuration'] = {
                name:getattr(adapter,name,None) for name in ('prior_precision','jitter','training_l2_weight',
                                                             'initialization','initialization_seed','topk','clip_quantile')}
        elif method != 'CLAP':
            raise ValueError('Unsupported adapter')
    return payload


def load_minimal(path, device='cpu'):
    from revision_benchmark_v3.adapters.ba import BAAdapter
    from revision_benchmark_v3.adapters.clap import CLAPAdapter
    from revision_benchmark_v3.adapters.la import LAAdapter
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get('schema') != 'LA_FEATURE_INFERENCE_STATE_V1':
        raise ValueError('Unknown inference state')
    if payload['method'] not in ('BA', 'CLAP', 'LA'):
        return _MinimalDeterministic(payload).to(device)
    cls = {'BA': BAAdapter, 'CLAP': CLAPAdapter, 'LA': LAAdapter}[payload['method']]
    options = {'dtype':payload['center'].dtype} if payload['method']=='CLAP' else {}
    if payload['method']=='LA':
        origin=payload.get('origin_LA_configuration',{})
        options.update({k:origin[k] for k in ('prior_precision','jitter','training_l2_weight') if origin.get(k) is not None})
    adapter = cls(payload['center'], payload['logit_scale'],**options).to(device)
    if payload['method']=='LA':
        adapter.origin_training_configuration=payload.get('origin_LA_configuration',{})
        adapter.inference_package_is_training_resume=False
    with torch.no_grad():
        if payload['method'] == 'BA':
            adapter.text_features_unnorm_mean.copy_(payload['center'])
            adapter.text_features_unnorm_logstd.copy_(payload['logstd_per_class'])
        elif payload['method'] == 'LA':
            adapter.ggn_cov = payload['covariance_diag'].clone()
            adapter.prototypes_map = payload['center'].clone()
    # This package is for prediction, not resuming fitting or rebuilding a posterior.
    return adapter


class _MinimalDeterministic(torch.nn.Module):
    """Folded deterministic heads: prediction without support or training state."""
    def __init__(self, payload):
        super().__init__()
        self.method_id = payload['method']
        for name, value in payload.items():
            if isinstance(value, torch.Tensor):
                self.register_buffer(name, value.detach().clone())

    def forward(self, features):
        from torch.nn import functional as F
        x = features.to(self.logit_scale)
        x = x / x.norm(dim=-1, keepdim=True)
        if self.method_id in ('TipA', 'TipA-f'):
            w = (self.text / self.text.norm(dim=-1, keepdim=True)).t()
            affinity = x @ self.keys if self.method_id == 'TipA' else F.linear(x, self.keys)
            values = (F.one_hot(self.support_labels, num_classes=self.text.shape[0]).to(self.text.dtype)
                      if hasattr(self, 'support_labels') else self.values)
            logits = self.logit_scale * x @ w + ((-1)*(self.beta-self.beta*affinity)).exp() @ values * self.alpha
        elif self.method_id == 'CrossModal':
            logits = F.linear(F.normalize(features.to(self.logit_scale), dim=1), self.center) * self.logit_scale
        elif self.method_id == 'LP++':
            if hasattr(self,'classifier_weight'):
                vision_logits=F.linear(x,self.classifier_weight,self.classifier_bias)
                text_logits=x @ self.text_weights
                ones=torch.ones(len(x),1,device=x.device,dtype=x.dtype)
                logits=vision_logits + ones @ self.alpha_vec * text_logits
            else:
                # Read historical compact packages without rewriting them.
                logits = F.linear(x, self.weight, self.bias)
        elif self.method_id == 'TaskRes_regular':
            logits = self.logit_scale * x @ (self.center / self.center.norm(dim=-1, keepdim=True)).t()
        elif self.method_id == 'LP':
            logits = x @ (self.center / self.center.norm(dim=-1, keepdim=True)).t() * self.logit_scale
        else:
            raise ValueError('Unsupported minimal deterministic head')
        return logits

    def deterministic_proba(self, features):
        return self(features).softmax(-1)

    def predict_proba(self, features, *, mc_samples=1000, generator=None, noise=None):
        return self.deterministic_proba(features)


def export_minimal(adapter, path, *, provenance=None):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    payload = minimal_payload(adapter)
    if provenance is not None:
        payload['provenance'] = provenance
    torch.save(payload, path)
    fields = {key: int(value.numel()*value.element_size())
              for key, value in payload.items() if isinstance(value, torch.Tensor)}
    extra_key = 'logstd_per_class' if adapter.method_id == 'BA' else 'covariance_diag'
    return {'minimal_inference_tensor_bytes': sum(fields.values()),
            'additional_uncertainty_tensor_bytes_above_center_and_scale': fields.get(extra_key, 0),
            'minimal_inference_package_file_bytes': path.stat().st_size,
            'tensor_bytes_by_component': fields, 'package_path': str(path),
            'shared_CLIP_and_debug_GGN_excluded': True,
            'LPplusplus_native_order_preserved':payload.get('native_LPplusplus_operation_order_preserved',False),
            'scope': 'feature_level_prediction_state_not_training_resume_state'}
