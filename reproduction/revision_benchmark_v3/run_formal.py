"""Full-epoch, final-checkpoint shared-bank benchmark entry.

Fitting, posterior construction and evaluation can run separately. Evaluation
additions never require repeating fitting. Short/subset acceptance runs require
--diagnostic and are permanently marked as engineering diagnostics.
"""
import argparse
import json
from pathlib import Path
import traceback

import torch

from revision_benchmark_v3.data import canonical_hash, epoch_plan, file_sha256, validate_bank
from revision_benchmark_v3.metrics import evaluate
from revision_benchmark_v3.profiling import PhaseRecorder
from revision_benchmark_v3.registry import METHODS, initialize_adapter, make_adapter, method_profile
from revision_benchmark_v3.state import export_minimal, load_minimal, parameter_inventory
from revision_benchmark_v3.permissions import require_execution


SCHEMA = "LA_MATCHED_FORMAL_RUN_V3"
PROTOCOL = "LA-FAIR-V3-IMPLEMENTATION-20261030"


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_cpu(item) for item in value]
    return value


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _sources():
    package = Path(__file__).resolve().parent
    return {str(p.relative_to(package)).replace("\\", "/"): file_sha256(p)
            for p in sorted(package.rglob("*.py")) if "__pycache__" not in p.parts}


def _rng(seed, method, role):
    derived = int(canonical_hash(["formal_private_stream_V1", int(seed), method, role])[:15], 16)
    return torch.Generator(device="cpu").manual_seed(derived), derived


def _device(device):
    value = torch.device(device)
    if value.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return value


def _bank(path, *, materialize_max_bytes=None):
    if Path(path).suffix.lower()=='.json':
        if materialize_max_bytes is None:
            raise ValueError('A sharded bank requires an explicit materialize_max_bytes budget; tensor fitting is not streaming')
        from .data import materialize_sharded_bank
        bank=materialize_sharded_bank(path,max_feature_bytes=materialize_max_bytes)
    else:
        bank = torch.load(path, map_location="cpu", weights_only=True)
    info = validate_bank(bank)
    if bank["support_features"].shape[1] != 20:
        raise ValueError("This fixed protocol requires all 20 augmentation views")
    return bank, info, file_sha256(path)


def _research_bank(bank, info):
    """Reject engineering fixtures and a changed frozen-encoder recipe."""
    weights = {"afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762": 1024,
               "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f": 512}
    meta, manifest = bank["metadata"], bank["manifest"]
    siglip = (meta.get('model_id') == 'google/siglip-base-patch16-224'
              and meta.get('backbone_family') == 'SigLIP' and info['d'] == 768
              and len(meta.get('backbone_weight_manifest_sha256','')) == 64)
    if meta.get("synthetic_fixture") or not (siglip or weights.get(meta.get("backbone_weights_sha256")) == info["d"]):
        raise ValueError("Research runs require an identified official RN50/ViT-B16 bank, never a synthetic fixture")
    if manifest.get('training_regime') == 'full_ID':
        if (manifest.get('dataset') != 'cifar10' or info['N_support'] != 45000 or info['C'] != 10
                or info['N_test'] != 10000 or manifest.get('training_seed') is not None
                or manifest.get('split_seed') != 20261029 or len(manifest.get('validation',[]))!=5000
                or len(manifest.get('calibration',[]))!=1000
                or manifest.get('sampling')!='classwise_SHA256_reserve_fixed_calibration_source_order_preserved'):
            raise ValueError('Full-ID research bank must match the frozen 45k/5k/10k CIFAR protocol')
    elif (manifest.get("shot") not in (1, 2, 4, 8, 16, 32) or manifest.get("support_seed") not in (1, 2, 3)
            or manifest.get("dataset") not in ("imagenet", "caltech101", "oxford_pets", "stanford_cars",
                                                "oxford_flowers", "food101", "fgvc_aircraft", "sun397", "dtd", "eurosat", "ucf101")):
        raise ValueError("Dataset/shot/support-seed is outside the prespecified research matrix")
    expected = {"feature_dtype": "float32", "stored_features": "raw_unnormalized", "TF32": False,
                "image_size": [224, 224], "interpolation": "bicubic",
                "random_resized_crop_scale": [0.08, 1.0], "horizontal_flip_probability": 0.5,
                "test_transform": "resize_short_edge_224_center_crop_224"}
    if siglip:
        expected = {'feature_dtype':'float32','stored_features':'raw_unnormalized','TF32':False,
                    'image_size':[224,224],'processor_source':'pinned_model_native_processor',
                    'prediction_head':'categorical_softmax_prototype_not_native_sigmoid_probability'}
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError("Bank preprocessing metadata differs from the fixed extraction recipe")
    if manifest.get('sampling_policy')=='Flowers102_at_most_shot_original_split_v1':
        from .flowers_exact_input import validate_saved_identity_audit
        validate_saved_identity_audit(manifest)
    elif manifest.get('dataset')=='imagenet':
        from .imagenet_exact_input import validate_saved_identity_audit
        validate_saved_identity_audit(manifest)
    elif manifest.get('original_byte_identity_audit',{}).get('status')!='passed':
        raise ValueError('New research banks require the complete original-image byte identity audit')
    for partition in ('support','test','validation','calibration'):
        if any(len(row.get('image_sha256',''))!=64 for row in manifest.get(partition,[])):
            raise ValueError('Missing original-image SHA256 in '+partition)


def fit(*args, **kwargs):
    from revision_benchmark_v3.training import fit as driver
    return driver(*args, **kwargs)


def _restore(run_dir, device, *, checkpoint_name='final_fit.pt', operation='predict'):
    out = Path(run_dir).resolve()
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    if config["schema"] != SCHEMA:
        raise ValueError("Unknown run schema")
    receipt = json.loads((out / "fit_report.json").read_text(encoding="utf-8"))
    if receipt["status"] != "fit_complete" or receipt["checkpoint_sha256"] != file_sha256(out / "final_fit.pt"):
        raise ValueError("A successful, unchanged final-fit receipt is required")
    current_sources = _sources()
    from revision_benchmark_v3.registry import _CLASSES
    locked = ("registry.py", "data.py", "training.py", "adapters/" + _CLASSES[config["method"]][0] + ".py")
    if any(current_sources.get(name) != config["source_hashes"].get(name) for name in locked):
        raise ValueError("Fitting-critical adapter/registry/data code changed; use the fitted source snapshot")
    if checkpoint_name not in ('final_fit.pt','fit_epoch_0100.pt','fit_epoch_0200.pt','fit_epoch_0300.pt'):
        raise ValueError('Select a prespecified training checkpoint')
    if checkpoint_name!='final_fit.pt' and receipt.get('snapshot_sha256',{}).get(checkpoint_name)!=file_sha256(out/checkpoint_name):
        raise ValueError('Intermediate checkpoint is not bound to the completed fit receipt')
    checkpoint = torch.load(out / checkpoint_name, map_location="cpu", weights_only=True)
    if checkpoint["config_sha256"] != canonical_hash(config):
        raise ValueError("Configuration differs from the fitted checkpoint")
    bank, info, sha = _bank(config["bank_path"],materialize_max_bytes=config.get('materialize_max_bytes'))
    if sha != config["bank_sha256"] or info != config["bank_validation"]:
        raise ValueError("Shared bank changed after fitting")
    dev = _device(device)
    require_execution(operation,diagnostic=config['diagnostic_only'],metadata=bank['metadata'],device=dev)
    adapter = make_adapter(config["profile"], bank["text_prototypes"], bank["logit_scale"], dev)
    x, y = initialize_adapter(adapter, bank, dev, profile=config["profile"])
    adapter.load_state_dict(checkpoint["model"], strict=True)
    if checkpoint["native_solver"] is not None:
        adapter.load_solver_state(checkpoint["native_solver"])
    adapter.eval()
    return out, config, checkpoint, bank, adapter, x, y, dev


def _posterior(out, config, bank, adapter, x, y, recorder, *, posterior_limit=None, batch_size=8):
    if posterior_limit is not None and (isinstance(posterior_limit, bool)
                                        or not isinstance(posterior_limit, int) or posterior_limit < 1):
        raise ValueError("posterior_limit must be a positive integer")
    flat, labels = x.flatten(0, 1), y.repeat_interleave(x.shape[1])
    count = len(flat) if posterior_limit is None else min(posterior_limit, len(flat))
    if count != len(flat) and not config["diagnostic_only"]:
        raise ValueError("Research posterior must use the complete augmented support bank")
    path = out / ("posterior_full.pt" if count == len(flat) else "posterior_diagnostic_%d.pt" % count)
    checkpoint_sha = file_sha256(out / "final_fit.pt")
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["checkpoint_sha256"] != checkpoint_sha or saved["bank_sha256"] != config["bank_sha256"]
                or saved["rows"] != count):
            raise ValueError("Posterior cache identity mismatch")
        adapter.load_state_dict(saved["model"], strict=True)
        recorder.status("posterior_construction", "reused", "Exact checkpoint/bank matched posterior cache")
    else:
        with recorder.phase("posterior_construction"):
            adapter.build_posterior(flat[:count], labels[:count], batch_size=batch_size)
        with recorder.phase("posterior_export_excluded_from_construction_time"):
            torch.save({"schema": SCHEMA, "model": _cpu(adapter.state_dict()), "rows": count,
                        "bank_sha256": config["bank_sha256"], "checkpoint_sha256": checkpoint_sha,
                        "construction_phases": recorder.records.copy()}, path)
    return {"path": str(path), "sha256": file_sha256(path), "observations": count,
            "complete_augmented_support": count == len(flat),
            "fitted_center_preserved": bool(torch.equal(adapter.prototypes, adapter.prototypes_map))}


def construct_posterior(run_dir, *, device="cuda", posterior_limit=None, posterior_batch_size=8):
    if isinstance(posterior_batch_size, bool) or not isinstance(posterior_batch_size, int) or posterior_batch_size < 1:
        raise ValueError("posterior_batch_size must be a positive integer")
    out, config, checkpoint, bank, adapter, x, y, dev = _restore(run_dir, device,operation='posterior')
    require_execution('posterior',diagnostic=config['diagnostic_only'],metadata=bank['metadata'],device=dev)
    if config["method"] != "LA":
        raise ValueError("Only LA has a separate posterior construction stage")
    recorder = PhaseRecorder(dev)
    result = _posterior(out, config, bank, adapter, x, y, recorder,
                        posterior_limit=posterior_limit, batch_size=posterior_batch_size)
    result.update(phases=recorder.records, diagnostic_only=config["diagnostic_only"])
    _write(out / "posterior_report.json", result)
    return result


def evaluate_run(*args, **kwargs):
    from revision_benchmark_v3.evaluation import evaluate_run as driver
    return driver(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("fit", "posterior", "evaluate", "all", "output_TS", "support_temperature_select"), default="all")
    parser.add_argument("--bank")
    parser.add_argument("--output", required=True, help="New run directory for fit; fitted run directory for evaluation")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--variant", default="main", choices=("main","native_optimizer","fixed_view0","class_mean_text","flatbank_proxy","ablation"))
    parser.add_argument("--train-view-count", type=int, default=20)
    parser.add_argument("--adapter-options", help="JSON LA ablation options")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--materialize-max-bytes", type=int)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--batch-seed", type=int, default=21001)
    parser.add_argument("--augmentation-seed", type=int, default=21002)
    parser.add_argument("--mc-seed", type=int, default=21003)
    parser.add_argument("--initialization-seed", type=int, default=21004)
    parser.add_argument("--text-seed", type=int, default=21005)
    parser.add_argument("--mc-samples", type=int, default=1000)
    parser.add_argument("--prediction-batch-size", type=int, default=8)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--posterior-limit", type=int)
    parser.add_argument("--posterior-batch-size", type=int, default=8)
    parser.add_argument("--evaluation-name")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--temperature-condition", choices=("main_T1","historical_shared","explicit_RN50_transfer","train_support_selected"))
    parser.add_argument("--temperature-selection-receipt", help="Verified completed original-support ECE selection receipt; required by train_support_selected")
    parser.add_argument("--center-temperature-selection-receipt", help="LA center's separately selected original-support ECE receipt")
    parser.add_argument("--support-addon", help="Original-support deterministic feature addon for explicit support_temperature_select phase")
    parser.add_argument("--selection-predictor", choices=("primary","deterministic_same_LA_center"), default="primary")
    parser.add_argument("--ood-feature-map",help="JSON mapping six canonical OOD names to fixed feature partition .pt paths")
    parser.add_argument("--TS-aggregations",nargs='+',help="Saved-T1 aggregations to calibrate; primary, BA probability_mean or deterministic_same_LA_center")
    parser.add_argument("--include-calibration", action="store_true")
    parser.add_argument("--logical-batch", type=int, default=256)
    args = parser.parse_args()
    if args.phase=='support_temperature_select':
        if not args.support_addon:
            parser.error('support_temperature_select requires --support-addon')
        from .support_temperature import select_run
        select_run(args.output,args.support_addon,device=args.device,
            output_name=args.evaluation_name or 'train_support_ece10_v2',
            mc_samples=args.mc_samples,predictor=args.selection_predictor)
        return
    if args.temperature_condition=='train_support_selected':
        if args.temperature is not None:
            parser.error('train_support_selected derives T only from its verified receipt; do not supply --temperature')
        if not args.temperature_selection_receipt:
            parser.error('train_support_selected requires --temperature-selection-receipt')
    elif args.temperature_selection_receipt is not None or args.center_temperature_selection_receipt is not None:
        parser.error('Temperature selection receipts require --temperature-condition train_support_selected')
    if args.phase == 'output_TS':
        from .evaluation import export_output_temperature_phase
        export_output_temperature_phase(args.output,output_name=args.evaluation_name or 'output_TS',
                                        aggregations=args.TS_aggregations)
        return
    if args.phase in ("fit", "all"):
        if args.bank is None or args.method is None:
            parser.error("fit/all require --bank and --method")
        fit(args.bank, args.output, args.method, device=args.device, epochs=args.epochs,
            diagnostic=args.diagnostic, batch_seed=args.batch_seed, augmentation_seed=args.augmentation_seed,
            mc_seed=args.mc_seed, initialization_seed=args.initialization_seed, text_seed=args.text_seed,
            variant=args.variant, train_view_count=args.train_view_count, resume=args.resume,
            materialize_max_bytes=args.materialize_max_bytes,
            adapter_options=json.loads(args.adapter_options) if args.adapter_options else None)
    if args.phase == "posterior":
        construct_posterior(args.output, device=args.device, posterior_limit=args.posterior_limit,
                            posterior_batch_size=args.posterior_batch_size)
    if args.phase in ("evaluate", "all"):
        ood=None
        if args.ood_feature_map:
            mapping=json.loads(Path(args.ood_feature_map).read_text(encoding='utf-8'))
            ood={k:torch.load(v,map_location='cpu',weights_only=True) for k,v in mapping.items()}
        evaluate_run(args.output, device=args.device, mc_samples=args.mc_samples,
                     prediction_batch_size=args.prediction_batch_size, test_limit=args.test_limit,
                     posterior_limit=args.posterior_limit, posterior_batch_size=args.posterior_batch_size,
                     evaluation_name=args.evaluation_name, temperature=args.temperature,
                     include_calibration=args.include_calibration, logical_batch=args.logical_batch,ood_banks=ood,
                     temperature_condition=args.temperature_condition,
                     train_support_temperature_receipt=args.temperature_selection_receipt,
                     center_temperature_selection_receipt=args.center_temperature_selection_receipt)


if __name__ == "__main__":
    main()
