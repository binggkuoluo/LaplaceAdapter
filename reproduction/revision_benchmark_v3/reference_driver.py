"""Explicit zero-shot and saved three-member ensemble references; never a queue."""
import argparse
import json
from pathlib import Path

import torch

from .data import canonical_hash, file_sha256
from .evaluation import _metrics, _ood_inputs
from .permissions import require_execution
from .sessions import predict_session, zero_shot_logits, ensemble_sessions, evaluate_ood_session


class ZeroShot(torch.nn.Module):
    method_id = 'zero_shot'

    def __init__(self, text, scale):
        super().__init__()
        self.register_buffer('text', text.detach().clone())
        self.register_buffer('logit_scale', torch.as_tensor(scale).to(text).clone())

    def forward(self, features):
        return zero_shot_logits(features, self.text, self.logit_scale)


def _save(output, session, report):
    target = Path(output).resolve()
    target.mkdir(parents=True, exist_ok=False)
    test = session['partitions']['test']
    report['metrics'] = _metrics(test['probabilities'], test['labels'], test['ids'])
    if any(p['role'] == 'ood' for p in session['partitions'].values()):
        report['OOD_metrics'] = evaluate_ood_session(session, id_partition='test')
    torch.save({'session':session}, target/'probabilities.pt')
    report.update(status='reference_complete', probabilities_sha256=file_sha256(target/'probabilities.pt'))
    (target/'reference_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                          allow_nan=False)+'\n', encoding='utf-8')
    return report


def zero_shot(bank_path, output, *, device='cuda', diagnostic=False, ood_banks=None,
              materialize_max_bytes=None):
    from .run_formal import _bank, _device, _research_bank
    bank, info, bank_sha = _bank(bank_path, materialize_max_bytes=materialize_max_bytes)
    dev = _device(device)
    require_execution('predict', diagnostic=diagnostic, metadata=bank['metadata'], device=dev)
    if not diagnostic:
        _research_bank(bank, info)
    parts = {'test':{'features':bank['test_features'], 'labels':bank['test_labels'],
                     'ids':[r['id'] for r in bank['manifest']['test']], 'role':'id_test'}}
    provenance = {}
    if ood_banks:
        require_execution('OOD', diagnostic=diagnostic, metadata=bank['metadata'], device=dev)
        extra, provenance = _ood_inputs(ood_banks, bank, diagnostic=diagnostic)
        parts.update(extra)
    adapter = ZeroShot(bank['text_prototypes'].to(dev), bank['logit_scale']).eval()
    session = predict_session(adapter, parts, generator=torch.Generator().manual_seed(0), mc_samples=1)
    return _save(output, session, dict(schema='LA_V3_ZERO_SHOT_REFERENCE', diagnostic_only=diagnostic,
        formal_results=not diagnostic, bank_sha256=bank_sha,
        manifest_identity_hash=bank['manifest']['identity_hash'], bank_metadata=bank['metadata'],
        no_fitting=True, no_independent_seed_repetitions=True, OOD_feature_provenance=provenance))


def saved_ensemble(evaluation_dirs, output, *, outer_repeat_id):
    """Only the three predeclared CLAP training streams; no member selection."""
    paths = [Path(p).resolve() for p in evaluation_dirs]
    if len(paths) != 3 or len(set(paths)) != 3:
        raise ValueError('Exactly three distinct completed member evaluations are required')
    sessions, members, identities, costs, streams = [], [], [], [], []
    for path in paths:
        report = json.loads((path/'evaluation_report.json').read_text(encoding='utf-8'))
        cfg = json.loads((path.parent/'config.json').read_text(encoding='utf-8'))
        require_execution('OOD', diagnostic=report['diagnostic_only'],
                          metadata=report['bank_metadata'], device='cpu')
        if (report.get('status') != 'evaluation_complete' or cfg['method'] != 'CLAP'
                or report['config_sha256'] != canonical_hash(cfg)
                or report['probabilities_sha256'] != file_sha256(path/'probabilities.pt')
                or report['fit_checkpoint_sha256'] != file_sha256(path.parent/'final_fit.pt')
                or cfg['bank_sha256'] != file_sha256(cfg['bank_path'])
                or report['temperature'] != 1.):
            raise ValueError('A source member is incomplete, modified or outside the T1 CLAP condition')
        fit = json.loads((path.parent/'fit_report.json').read_text(encoding='utf-8'))
        payload = torch.load(path/'probabilities.pt', map_location='cpu', weights_only=True)
        if not any(p['role'] == 'ood' for p in payload['session']['partitions'].values()):
            raise ValueError('The OOD ensemble requires each member to include the same OOD session')
        sessions.append(payload['session'])
        members.append(str(path.parent))
        identities.append((report['bank_sha256'], report['manifest_identity_hash'],
                           tuple(payload['class_names']), report['diagnostic_only']))
        streams.append((cfg['batch_seed'], cfg['augmentation_seed']))
        costs.append(dict(fit_phases=fit['phases'], prediction_phases=report['phases'],
                          storage=report['storage'], training_stream=list(streams[-1]),
                          source_probabilities_sha256=report['probabilities_sha256']))
    if len(set(identities)) != 1 or len(set(streams)) != 3:
        raise ValueError('Ensemble needs one bank/class identity and three distinct training streams')
    session = ensemble_sessions(sessions, member_ids=members, outer_repeat_id=outer_repeat_id,
                                member_costs=costs)
    return _save(output, session, dict(schema='LA_V3_SAVED_ENSEMBLE_REFERENCE',
        diagnostic_only=identities[0][-1], formal_results=not identities[0][-1],
        source_evaluations=members, member_costs=costs, member_count=3,
        outer_repeat_id=outer_repeat_id, members_are_not_outer_repetitions=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operation', choices=['zero_shot','ensemble'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--bank')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--ood-feature-map', help='JSON object mapping OOD names to feature partition .pt files')
    parser.add_argument('--members', nargs=3)
    parser.add_argument('--outer-repeat-id', type=int, choices=[1,2,3])
    args = parser.parse_args()
    if args.operation == 'zero_shot':
        if not args.bank:
            parser.error('--bank required for zero_shot')
        ood = None
        if args.ood_feature_map:
            mapping = json.loads(Path(args.ood_feature_map).read_text(encoding='utf-8'))
            ood = {k:torch.load(v, map_location='cpu', weights_only=True) for k,v in mapping.items()}
        result = zero_shot(args.bank, args.output, device=args.device, diagnostic=args.diagnostic,
                           ood_banks=ood)
    else:
        if not args.members or args.outer_repeat_id is None:
            parser.error('--members and --outer-repeat-id required for ensemble')
        result = saved_ensemble(args.members, args.output, outer_repeat_id=args.outer_repeat_id)
    print(json.dumps({k:result[k] for k in ('status','diagnostic_only','formal_results')}))


if __name__ == '__main__':
    main()
