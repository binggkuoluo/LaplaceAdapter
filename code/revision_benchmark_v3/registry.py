"""Prespecified shared-input variants; method exceptions are explicit data."""
import importlib
import json
from pathlib import Path


METHODS = ("LP", "TipA", "TipA-f", "CrossModal", "TaskRes_regular", "LP++", "CLAP", "BA", "LA")
_CLASSES = {
    "LP": ("linear_methods", "LPAdapter"),
    "TipA": ("tip", "TipAAdapter"), "TipA-f": ("tip", "TipAFAdapter"),
    "CrossModal": ("linear_methods", "CrossModalAdapter"),
    "TaskRes_regular": ("linear_methods", "TaskResAdapter"),
    "LP++": ("lpplusplus", "LPPlusPlusAdapter"),
    "CLAP": ("clap", "CLAPAdapter"), "BA": ("ba", "BAAdapter"), "LA": ("la", "LAAdapter")}


def method_profile(method, dataset, *, initialization_seed, text_seed,
                   variant="main", adapter_options=None):
    if method not in METHODS:
        raise ValueError("Unknown method: " + method)
    options = {}
    profile = {"method": method, "variant": method + "_shared_input_common_SGD",
               "dataset": dataset, "constructor_options": options,
               "optimizer": {"name": "SGD", "lr": 0.1, "momentum": 0.9, "weight_decay": 0.0},
               "scheduler": "cosine_per_epoch_no_warmup", "default_epochs": 300,
               "image_stream": "one_shared_view_per_original_per_epoch_keep_tail",
               "checkpoint_selection": "last_prespecified_epoch", "exceptions": []}
    profile['profile_version'] = 'V3_IMPLEMENTATION_20261030'
    profile['requested_variant'] = variant
    profile['input_views'] = 'all20'
    profile['train_view_count'] = 20
    profile['sampling'] = 'one_view_per_original'
    profile['checkpoint_epochs'] = [100, 200, 300]
    if method == "LP":
        options["initialization_seed"] = int(initialization_seed)
        profile["variant"] = "LP_cosine_random_common_SGD"
    elif method in ("TipA", "TipA-f"):
        options["dataset"] = dataset
        if dataset == 'cifar10':
            options.update(alpha=1.17, beta=1.0)
            profile['CIFAR_hyperparameter_source'] = 'prespecified_ImageNet_fixed_value_transfer_not_CIFAR_tuned'
        profile["exceptions"].append("raw_mean_over_20_views_then_L2_support_cache")
        profile["hyperparameters"] = "official_per_dataset_init_alpha_and_beta_no_search"
        if method == "TipA":
            profile.update(variant="TipA_fixed_official_init", optimizer=None, scheduler=None,
                           image_stream="all_originals_all_views_cache_only")
            profile["exceptions"].append("training_free_no_epochs_or_optimizer")
        else:
            profile["variant"] = "TipA-f_matched_SGD"
            profile["exceptions"].append("matched_SGD_differs_from_native_AdamW_recipe")
    elif method == "LP++":
        options["initialization_seed"] = int(initialization_seed)
        profile.update(variant="LP++_native_solver_full_augmented_bank", optimizer={"name": "native_data_derived"},
                       scheduler=None, image_stream="all_20N_rows_each_native_step")
        profile["exceptions"] += ["native_fullbatch_data_derived_learning_rates",
                                   "classifier_momentum_SGD_and_every10_alpha_step",
                                   "official_cumulative_alpha_gradient_preserved",
                                   "raw_class_sum_centroid_initialization_after_per_view_L2"]
    elif method == "CrossModal":
        options["text_seed"] = int(text_seed)
        options['text_pool_mode'] = 'individual_templates'
        profile["variant"] = "CrossModal_individual_templates_equal_modal_common_SGD"
        profile["exceptions"] += ["each_B_shared_images_plus_B_privately_sampled_class_template_rows",
                                   "equal_image_text_CE_weights_linear_head_no_weight_renormalization",
                                   "raw_class_mean_for_initialization_individual_templates_for_text_training"]
    elif method == "TaskRes_regular":
        options['residual_scale'] = 1.0 if dataset == 'oxford_flowers' else 0.5
        profile["exceptions"].append("fixed_raw_text_base_plus_source_bound_zero_initialized_residual")
    elif method == "BA":
        profile["training_MC"] = 3
        profile["inference"] = {"released_code": "softmax_mean_logits", "paper_control": "mean_softmax",
                                 "comparison_uses_same_actual_draws": True}
    elif method in ("CLAP", "LA"):
        profile["exceptions"].append("alpha_fixed_from_complete_augmented_support_before_fitting")
        if method == "LA":
            profile["posterior"] = {"rows": "all_20N", "GGN": "top3_diagonal_sum_global95percent_clip",
                                    "independent_precision": 10000.0, "jitter": 1e-6,
                                    "center": "same_fitted_center_no_shift"}
    detail_file = {"TipA": "profiles_tip.json", "TipA-f": "profiles_tip.json",
                   "LP++": "profiles_lpplusplus.json", "LP": "profiles_linear_methods.json",
                   "CrossModal": "profiles_linear_methods.json", "TaskRes_regular": "profiles_linear_methods.json"}.get(method)
    if detail_file:
        path = Path(__file__).parent / detail_file
        if not path.is_file():
            raise FileNotFoundError("Audited method profile missing: " + str(path))
        profile["audited_source_profile"] = json.loads(path.read_text(encoding="utf-8"))
        profile['audited_source_profile_scope'] = 'historical_V2_source_audit_effective_V3_overrides_above'
    if variant == 'native_optimizer':
        if method == 'TipA-f':
            profile.update(default_epochs=100 if dataset == 'eurosat' else 20,
                           optimizer=dict(name='AdamW',lr=.001,betas=[.9,.999],eps=1e-4,weight_decay=.01),
                           scheduler='cosine_per_step_no_warmup',
                           variant='TipA-f_author_solver_budget_shared_input')
        elif method == 'TaskRes_regular':
            profile.update(default_epochs=100, optimizer=dict(name='Adam',lr=.002,betas=[.9,.999],eps=1e-8,weight_decay=5e-4),
                           scheduler='one_epoch_constant_warmup_then_cosine',
                           variant='TaskRes_source_based_Adam_shared_input',
                           unspecified_source_defaults='wd_betas_eps_are_explicit_candidate_values_not_certified_author_defaults')
        else:
            raise ValueError('native_optimizer is defined only for TipA-f/TaskRes')
    elif variant == 'fixed_view0':
        if method != 'LP++':
            raise ValueError('fixed_view0 applies only to LP++ native input control')
        profile.update(input_views='view0',variant='LP++_native_solver_fixed_view0')
    elif variant == 'class_mean_text':
        if method != 'CrossModal':
            raise ValueError('class_mean_text applies only to CrossModal')
        options['text_pool_mode'] = 'class_mean'
        profile['variant'] = 'CrossModal_class_mean_text_control'
    elif variant == 'flatbank_proxy':
        if method not in ('CLAP','LA'):
            raise ValueError('flatbank_proxy applies only to CLAP/LA')
        profile.update(sampling='flatbank_Kceil_proxy',variant=method+'_flatbank_Kceil_proxy_not_historical_reproduction')
    elif variant not in ('main','ablation'):
        raise ValueError('Unknown prespecified variant')
    if variant == 'ablation':
        if method!='LA': raise ValueError('Training ablations are LA-specific')
        profile['variant']='LA_explicit_ablation'
    if adapter_options:
        if (method == 'LP++' and dataset == 'caltech101' and variant == 'main'
                and adapter_options == {'input_count_policy': 'Caltech101_at_most32_exact_original_counts_v1'}):
            options.update(adapter_options)
            profile['input_count_policy'] = 'Caltech101_at_most32_exact_original_counts_v1'
            profile['exceptions'].append('explicit_Caltech101_exact_at_most32_original_count_domain_extension')
        elif (method == 'LP++' and dataset == 'oxford_flowers' and variant == 'main'
                and adapter_options == {'input_count_policy':'Flowers102_at_most32_exact_original_counts_v1'}):
            options.update(adapter_options)
            profile['input_count_policy']='Flowers102_at_most32_exact_original_counts_v1'
            profile['exceptions'].append('explicit_Flowers102_exact_at_most32_original_count_domain_extension')
        else:
            if method != 'LA' or variant != 'ablation':
                raise ValueError('Adapter option overrides require the explicit LA ablation variant')
            allowed = {'training_l2_weight','initialization','initialization_seed','prior_precision','jitter'}
            if set(adapter_options) - allowed:
                raise ValueError('Unknown LA ablation options')
            options.update(adapter_options)
            profile['variant'] = 'LA_explicit_ablation'
    return profile


def make_adapter(profile, text_prototypes, logit_scale, device):
    module, class_name = _CLASSES[profile["method"]]
    cls = getattr(importlib.import_module("revision_benchmark_v3.adapters." + module), class_name)
    return cls(text_prototypes, logit_scale, **profile["constructor_options"]).to(device)


def initialize_adapter(adapter, bank, device, *, profile=None):
    x, y = bank["support_features"].to(device), bank["support_labels"].to(device)
    if profile and profile.get('input_views') == 'view0':
        x = x[:, :1]
    if adapter.method_id == 'CrossModal':
        templates = bank.get('text_template_features')
        dataset = bank.get('manifest',{}).get('dataset')
        if templates is None:
            if dataset == 'imagenet' and adapter.text_pool_mode == 'individual_templates':
                raise ValueError('ImageNet CrossModal requires the actual individual 8-template bank')
            templates = bank['text_prototypes'].unsqueeze(1)
        adapter.configure_text_pool(templates)
    if hasattr(adapter, "initialize_bank"):
        adapter.initialize_bank(x, y)
    else:
        adapter.initialize_support(x.flatten(0, 1), y.repeat_interleave(x.shape[1]))
    return x, y
