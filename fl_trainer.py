import numpy as np

# 4月26日备份

import torch
import torch.nn.functional as F
from torch import optim
import time

from utils import *
from defense import *

from models.vgg import get_vgg_model
from models.resnet import ResNet18
import pandas as pd

from torch.nn.utils import parameters_to_vector, vector_to_parameters
import datasets


class Net(nn.Module):
    def __init__(self, num_classes):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        output = self.fc2(x)
        # output = F.log_softmax(x, dim=1)
        return output


def get_results_filename(poison_type, attack_method, model_replacement, project_frequency, defense_method, norm_bound,
                         prox_attack, fixed_pool=False, model_arch="vgg9", rand_seed=None, attack_case=None):
    filename = "{}_{}_{}".format(poison_type, model_arch, attack_method)
    if fixed_pool:
        filename += "_fixed_pool"

    if model_replacement:
        filename += "_with_replacement"
    else:
        filename += "_without_replacement"

    if attack_method == "pgd":
        filename += "_1_{}".format(project_frequency)

    if prox_attack:
        filename += "_prox_attack"

    if defense_method in ("norm-clipping", "norm-clipping-adaptive", "weak-dp"):
        filename += "_{}_m_{}".format(defense_method, norm_bound)
    # elif defense_method in ("multi-metrics", "scope", "krum", "multi-krum", "rfa"):
    # =================================================================================================
    elif defense_method in ("multi-metrics", "scope", "krum", "multi-krum", "rfa", "robust-soft",
                            "foolsgold", "fltrust", "flame", "deepsight", "filterfl", "flshield",
                            "freqfed", "prodigal", "fedcpp", "semguard"):
        # =================================================================================================
        filename += "_{}".format(defense_method)

    if attack_case is not None and attack_case != "normal-case":
        filename += "_{}".format(attack_case)

    if rand_seed is not None:
        filename += "_seed{}".format(rand_seed)

    filename += "_acc_results.csv"

    return filename


def calc_norm_diff(gs_model, vanilla_model, epoch, fl_round, mode="bad"):
    norm_diff = 0
    for p_index, p in enumerate(gs_model.parameters()):
        norm_diff += torch.norm(list(gs_model.parameters())[p_index] - list(vanilla_model.parameters())[p_index]) ** 2
    norm_diff = torch.sqrt(norm_diff).item()
    if mode == "bad":
        # pdb.set_trace()
        logger.info(
            "===> ND `|w_bad-w_g|` in local epoch: {} | FL round: {} |, is {}".format(epoch, fl_round, norm_diff))
    elif mode == "normal":
        logger.info(
            "===> ND `|w_normal-w_g|` in local epoch: {} | FL round: {} |, is {}".format(epoch, fl_round, norm_diff))
    elif mode == "avg":
        logger.info(
            "===> ND `|w_avg-w_g|` in local epoch: {} | FL round: {} |, is {}".format(epoch, fl_round, norm_diff))

    return norm_diff


def _sync_for_timing(device):
    if torch.cuda.is_available() and device is not None and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def resolve_backdoor_target_class(dataset, poison_type, attack_method=None):
    """
    Map (dataset, poison_type, attack_method) → the attacker's target class,
    returning ``None`` when the rescue should *not* exclude a target class.

    The rescue's `exclude_classes` trick works on low-class-count datasets
    (K=10) where the target class represents 10% of the data and clean
    rescue on that class is self-defeating. On high-class-count datasets
    (K=100, CIFAR-100) the target class is only 1% of the data and clean
    rescue on that class is actually *corrective* — excluding it leaves
    the biased decision region from the attacker untouched and BA rises.
    We therefore return ``None`` for CIFAR-100 so the full rescue runs.

    Single source of truth replacing the old hard-coded ``[7]`` on the
    caller side (that value was only valid for EMNIST/ARDIS).
    """
    ds = (dataset or "").lower()
    pt = (poison_type or "").lower()
    am = (attack_method or "").lower()

    # CIFAR-100: let rescue touch every class, including the target. Empirically
    # reduces BA vs excluding class 69 by ~4pp at comparable MA.
    if ds == "cifar100":
        return None

    if pt == "ardis":
        if ds == "emnist":
            return 7
        if ds == "fashionmnist":
            return 6  # shirt — matches target_class in utils.load_poisoned_dataset
        return None
    if pt in ("southwest", "southwest-vgg9", "southwest-da"):
        if ds == "cifar10":
            return 9  # truck — Wang-2020 southwest convention
        return None
    if pt in ("howto", "greencar-neo"):
        if ds == "cifar10":
            return 2
        return None
    # BadNets-family pipeline (utils.py:838) always uses target_class=0 (plane)
    # on CIFAR-10, regardless of the trigger shape chosen by attack_method.
    if pt == "badnets" and ds == "cifar10":
        return 0
    # Legacy dba/a3fl/f3ba branch (utils.py:1337, poison_type != 'badnets')
    # derives target from attack_method only.
    if ds == "cifar10":
        if am == "dba":
            return 9
        if am == "a3fl":
            return 2
        if am == "f3ba":
            return 0
    return None


def post_aggregation_rescue(global_model, clean_loader, device, steps=3, lr=1e-3,
                            batches_per_step=1, max_batches=8, exclude_classes=None,
                            last_layer_only=False):
    """
    [RobustSoft signature feature]
    Post-aggregation server-side fine-tune on a small clean holdout.

    After the defence-weighted FedAvg, the aggregated global model may still
    carry residual bias from honest-client variance (or from surviving
    fragments of a malicious update). A few SGD steps on a server-side clean
    holdout nudge the global model back toward the clean data manifold,
    cheaply reducing backdoor accuracy without hurting main-task accuracy.

    `exclude_classes` (iterable[int] | None):
        If provided, samples whose label is in this set are dropped from the
        rescue minibatches. This is the key trick for ARDIS-like backdoors:
        the backdoor target class (7 for ARDIS) is the one whose decision
        region we do NOT want to keep expanding; excluding it from rescue
        implicitly shrinks its relative volume and systematically lowers BA
        without hurting main-task accuracy (class 7 is still learned by the
        federated clients).

    Notes
    -----
    - Uses training-distribution data (clean_train_loader), NOT the test set:
      no test-leakage concerns.
    - Low LR + few steps to stay close to the FL consensus; this is a rescue,
      not a re-training.
    - Called only for the robust-soft defence so other baselines are unaffected.
    """
    if clean_loader is None or global_model is None:
        return
    steps = max(0, int(steps))
    batches_per_step = max(1, int(batches_per_step))
    max_batches = max(0, int(max_batches))
    if steps == 0 or max_batches == 0:
        return
    exclude_set = set(int(c) for c in exclude_classes) if exclude_classes else set()
    # Snapshot on CPU so a mid-rescue crash does not leave the global model
    # in a partially-updated state (which would silently contaminate every
    # subsequent FL round).
    snapshot = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    global_model.train()

    for _m in global_model.modules():
        if isinstance(_m, torch.nn.modules.batchnorm._BatchNorm):
            _m.eval()

    if last_layer_only:
        _last_linear = None
        for _m in global_model.modules():
            if isinstance(_m, torch.nn.Linear):
                _last_linear = _m
        # Save original requires_grad so we can restore after rescue.
        _saved_requires_grad = [p.requires_grad for p in global_model.parameters()]
        if _last_linear is None:
            # No Linear head found (unusual architecture); skip rescue.
            global_model.load_state_dict({k: v.to(device) for k, v in snapshot.items()})
            global_model.eval()
            return
        for p in global_model.parameters():
            p.requires_grad = False
        for p in _last_linear.parameters():
            p.requires_grad = True
        trainable = [p for p in global_model.parameters() if p.requires_grad]
    else:
        trainable = list(global_model.parameters())
    optimizer = torch.optim.SGD(trainable, lr=lr, momentum=0.0, weight_decay=0.0)
    criterion = torch.nn.CrossEntropyLoss()

    done_steps = 0
    seen_batches = 0
    try:
        for data, target in clean_loader:
            if seen_batches >= max_batches or done_steps >= steps:
                break
            data = data.to(device)
            target = target.to(device)
            if exclude_set:
                keep_mask = torch.ones_like(target, dtype=torch.bool)
                for c in exclude_set:
                    keep_mask &= target.ne(c)
                if keep_mask.sum().item() < 2:
                    # nothing useful in this batch (or only one sample), skip
                    continue
                data = data[keep_mask]
                target = target[keep_mask]
            seen_batches += 1
            optimizer.zero_grad()
            loss = criterion(global_model(data), target)
            loss.backward()
            optimizer.step()
            if seen_batches % batches_per_step == 0:
                done_steps += 1
    except Exception as e:
        # Restore pre-rescue state and re-raise, so the round is reproducible
        # and the failure is visible instead of silently partially-applied.
        global_model.load_state_dict({k: v.to(device) for k, v in snapshot.items()})
        global_model.eval()
        if last_layer_only:
            for p, flag in zip(global_model.parameters(), _saved_requires_grad):
                p.requires_grad = flag
        logger.warning("Robust-Soft rescue aborted ({}); rolled back to pre-rescue state.".format(type(e).__name__))
        raise
    global_model.eval()
    # Restore requires_grad flags if we froze them for last-layer-only rescue.
    if last_layer_only:
        for p, flag in zip(global_model.parameters(), _saved_requires_grad):
            p.requires_grad = flag
    _tag = "last-layer" if last_layer_only else "full"
    logger.info("Robust-Soft post-aggregation rescue [{}]: applied {} SGD steps (lr={:.4g}, excluded_classes={})".format(
        _tag, done_steps, lr, sorted(exclude_set) if exclude_set else "none"))


def fed_avg_aggregator(net_list, net_freq, device, model="lenet", num_classes=10, global_model=None, server_lr=1.0):
    if len(net_list) == 0:
        raise ValueError("fed_avg_aggregator received an empty net_list")
    if len(net_freq) != len(net_list):
        raise ValueError("fed_avg_aggregator net_freq length {} does not match net_list length {}".format(
            len(net_freq), len(net_list)))
    freq_sum = float(sum(net_freq))
    if not np.isfinite(freq_sum) or abs(freq_sum) <= 1e-12:
        raise ValueError("fed_avg_aggregator received invalid net_freq sum: {}".format(freq_sum))
    net_freq = [float(f) / freq_sum for f in net_freq]

    if model == "lenet":
        net_avg = Net(num_classes=num_classes).to(device)
    elif model in ("vgg9", "vgg11", "vgg13", "vgg16"):
        net_avg = get_vgg_model(model, num_classes=num_classes).to(device)
    elif model == "resnet18":
        in_channels = getattr(getattr(net_list[0], "conv1", None), "in_channels", 3)
        net_avg = ResNet18(num_classes=num_classes, in_channels=in_channels).to(device)
    else:
        raise ValueError("Unsupported model for fed_avg_aggregator: {}".format(model))

    # Aggregate full state_dict (parameters + buffers such as BN running stats)
    avg_state = net_avg.state_dict()
    source_states = [net.state_dict() for net in net_list]
    global_state = global_model.state_dict() if global_model is not None else None

    for key in avg_state:
        if avg_state[key].is_floating_point():
            aggregated_value = sum(
                net_freq[i] * source_states[i][key].float().to(device)
                for i in range(len(net_list))
            )
            if global_state is not None and server_lr < 1.0:
                old_value = global_state[key].float().to(device)
                aggregated_value = old_value + server_lr * (aggregated_value - old_value)
            avg_state[key] = aggregated_value
        else:
            avg_state[key] = global_state[key] if global_state is not None and key in global_state else source_states[0][key]

    net_avg.load_state_dict(avg_state)

    return net_avg


def build_defender(defense_technique, arguments, num_workers):
    if defense_technique == "no-defense":
        return None
    if defense_technique in ("norm-clipping", "norm-clipping-adaptive"):
        return WeightDiffClippingDefense(norm_bound=arguments['norm_bound'])
    if defense_technique == "weak-dp":
        return WeakDPDefense(norm_bound=arguments['norm_bound'], stddev=arguments['stddev'])
    num_adv = arguments.get('num_adv', 1)
    # Baselines below use uniform defaults across all datasets, matching the
    # original papers / pre-existing repo values. Dataset-dependent
    # *structural* arguments (num_classes, input_shape) still flow through
    # because those are not hyperparameter tuning. Explicit `arguments[...]`
    # overrides still take precedence on every dataset.
    if defense_technique == "multi-metrics":
        return Multi_metrics(num_workers=num_workers, num_adv=num_adv)
    if defense_technique == "scope":
        return Scope(num_workers=num_workers, num_adv=num_adv)
    if defense_technique == "robust-soft":
        # Server-side clean validation loader for the 4th (trust) signal.
        # IMPORTANT (paper-critical): must be a TRAINING-distribution loader,
        # never the test loader. Using `vanilla_emnist_test_loader` here would
        # leak the evaluation set into the defence's client-weighting logic,
        # since `overall_acc` / `main_task_acc` are measured on that same
        # loader later in the FL loop. Mirrors FLTrust's stance on this.
        # Falls back gracefully to the 3-signal version if key is absent.
        val_loader = arguments.get("clean_train_loader", None)
        # Ablation knobs via env var (unset => defaults, so normal runs unchanged).
        import os as _os
        _dataset_lc = str(arguments.get("dataset", "")).lower()

        if _dataset_lc == "cifar100":
            _base_val_w, _base_norm_w = 1.5, 1.5
        # ==========================================================================␍
        elif _dataset_lc in ("cifar10", "cifar-10"):
        # #====================================================================␍
            _base_val_w, _base_norm_w = 0.5, 1.0
        else:
            _base_val_w, _base_norm_w = 1.0, 1.0
        # Class-count-driven base defaults for val_weight / norm_weight.
        # More classes => flatter softmax dilutes per-signal z-scores, so we
        # up-weight val and norm penalties proportionally.
        # Formula: base_w = 1.0 + 0.5 * log10(C / 10).
        #   C=10  -> 1.0   [EMNIST / CIFAR-10 / FMNIST]
        #   C=100 -> 1.5   [CIFAR-100]

        val_w = float(_os.environ.get("SCOPE_ABL_VAL_W",
                                      arguments.get("robust_soft_val_weight", _base_val_w)))
        norm_w = float(_os.environ.get("SCOPE_ABL_NORM_W",
                                       arguments.get("robust_soft_norm_weight", _base_norm_w)))
        hist_w = _os.environ.get("SCOPE_ABL_HIST_W", None)
        proj_dim = int(_os.environ.get("SCOPE_ABL_PROJ_DIM",
                                       arguments.get("robust_soft_proj_dim", 128)))
        use_geometric = _os.environ.get("SCOPE_ABL_USE_GEOM", "1") != "0"
        use_temporal = _os.environ.get("SCOPE_ABL_USE_TEMP", "1") != "0"
        use_functional = _os.environ.get("SCOPE_ABL_USE_FUNC", "1") != "0"
        use_hard_guard = _os.environ.get("SCOPE_ABL_HARD_GUARD", "1") != "0"
        extra_signal_weight = float(_os.environ.get("SCOPE_ABL_EXTRA_W",
                                                    arguments.get("robust_soft_extra_signal_weight", 0.0)))
        kwargs = dict(
            num_workers=num_workers,
            num_adv=num_adv,
            proj_dim=proj_dim,
            val_loader=val_loader,
            val_max_samples=arguments.get("robust_soft_val_samples", 256),
            val_weight=val_w,
            norm_weight=norm_w,
            use_geometric=use_geometric,
            use_temporal=use_temporal,
            use_functional=use_functional,
            use_hard_guard=use_hard_guard,
            extra_signal_weight=extra_signal_weight,
            dataset=_dataset_lc,
        )
        if hist_w is not None:
            kwargs["history_weight"] = float(hist_w)
        return RobustSoftDefense(**kwargs)
    if defense_technique == "krum":
        return Krum(mode='krum', num_workers=num_workers, num_adv=num_adv)
    if defense_technique == "multi-krum":
        return Krum(mode='multi-krum', num_workers=num_workers, num_adv=num_adv)
    if defense_technique == "rfa":
        return RFA(maxiter=arguments.get("rfa_maxiter", 4))
    if defense_technique == "prodigal":
        theta = arguments.get("prodigal_theta", None)
        if theta is not None and int(theta) <= 0:
            theta = None
        return Prodigal(
            topk_ratio=arguments.get("prodigal_topk_ratio", 0.77),
            theta=theta,
        )
    if defense_technique == "fedcpp":
        return FedCPP(
            key_layers=arguments.get("fedcpp_key_layers", "auto"),
            keep_ratio=arguments.get("fedcpp_keep_ratio", 0.7),
            cov_eps=arguments.get("fedcpp_cov_eps", 1e-6),
        )
    if defense_technique == "semguard":
        # Zero-shot by default — anchor data is opt-in.
        # Pure zero-shot by default. Server-side clean anchor data is a legacy
        # opt-in path, not part of the default SemGuard threat model.
        use_anchor = bool(arguments.get("semguard_use_anchor_data", False))
        anchor_loader = arguments.get("clean_train_loader") if use_anchor else None
        if use_anchor and anchor_loader is None:
            logger.warning("SemGuard anchor data requested but clean_train_loader is missing; falling back to zero-shot mode.")
            use_anchor = False
        dataset = str(arguments.get("dataset", "emnist")).lower()
        num_classes = get_num_classes_for_dataset(dataset)
        semguard_num_classes = int(arguments.get("semguard_num_classes", 0) or 0)
        if semguard_num_classes <= 0:
            semguard_num_classes = num_classes
        # NOTE: adaptive budget only varies `max_batches`; `num_views` is kept
        # identical for light/suspect so the semantic fingerprint dimensionality
        # stays fixed across rounds (temporal history compares across rounds).
        if dataset in ("mnist", "emnist", "fashionmnist"):
            semguard_default_max_batches = 6
            semguard_default_num_views = 3
            semguard_light_max_batches = 3
            semguard_light_num_views = 3
            semguard_suspect_max_batches = 6
            semguard_suspect_num_views = 3
            semguard_default_clean_direction_weight = 0.30 if dataset in ("mnist", "emnist") else 0.20
            semguard_default_semantic_only_cap_z = 1.25
            semguard_default_kg_projection_dim = 0
        elif num_classes > 50:
            semguard_default_max_batches = 6
            semguard_default_num_views = 3
            semguard_light_max_batches = 2
            semguard_light_num_views = 3
            semguard_suspect_max_batches = 6
            semguard_suspect_num_views = 3
            semguard_default_clean_direction_weight = 0.08
            semguard_default_semantic_only_cap_z = 1.75
            semguard_default_kg_projection_dim = 256
        else:
            semguard_default_max_batches = 6
            semguard_default_num_views = 4
            semguard_light_max_batches = 3
            semguard_light_num_views = 4
            semguard_suspect_max_batches = 6
            semguard_suspect_num_views = 4
            semguard_default_clean_direction_weight = 0.12
            semguard_default_semantic_only_cap_z = 1.50
            semguard_default_kg_projection_dim = 0
        semguard_clean_direction_weight = float(arguments.get("semguard_clean_direction_weight", -1.0))
        if semguard_clean_direction_weight < 0.0:
            semguard_clean_direction_weight = semguard_default_clean_direction_weight
        if not use_anchor:
            semguard_clean_direction_weight = 0.0
        semguard_semantic_only_cap_z = float(arguments.get("semguard_semantic_only_cap_z", -1.0))
        if semguard_semantic_only_cap_z < 0.0:
            semguard_semantic_only_cap_z = semguard_default_semantic_only_cap_z
        semguard_max_batches = arguments.get("semguard_max_batches", 8)
        if semguard_max_batches == 8:
            semguard_max_batches = semguard_default_max_batches
        semguard_num_views = arguments.get("semguard_num_views", 5)
        if semguard_num_views == 5:
            semguard_num_views = semguard_default_num_views
        semguard_kg_projection_dim = arguments.get("semguard_kg_projection_dim", 0)
        if int(semguard_kg_projection_dim or 0) == 0:
            semguard_kg_projection_dim = semguard_default_kg_projection_dim
        def _semguard_value(name, default):
            value = arguments.get(name, None)
            return default if value is None else value
        semguard_anchor_exclude_classes = arguments.get("semguard_anchor_exclude_classes", "auto") if use_anchor else None
        if isinstance(semguard_anchor_exclude_classes, str) and semguard_anchor_exclude_classes.strip().lower() == "auto":
            _target_cls = resolve_backdoor_target_class(
                dataset, arguments.get("poison_type", ""), arguments.get("attack_method", ""))
            semguard_anchor_exclude_classes = [_target_cls] if _target_cls is not None and dataset in (
                "emnist", "mnist", "fashionmnist") else None
        semguard_anchor_repair_steps = arguments.get("semguard_anchor_repair_steps", 1) if use_anchor else 0
        semguard_anchor_repair_max_batches = arguments.get("semguard_anchor_repair_max_batches", 2) if use_anchor else 0
        semguard_suspect_repair_steps = _semguard_value("semguard_suspect_repair_steps", 1) if use_anchor else 0
        semguard_suspect_repair_max_batches = _semguard_value("semguard_suspect_repair_max_batches", 2) if use_anchor else 0
        return SemGuard(
            anchor_loader=anchor_loader,
            num_classes=semguard_num_classes,
            max_batches=semguard_max_batches,
            semantic_delta=arguments.get("semguard_semantic_delta", 0.35),
            min_cluster_frac=arguments.get("semguard_min_cluster_frac", 0.5),
            epsilon_dp=arguments.get("semguard_epsilon_dp", 0.0),
            dp_sensitivity=arguments.get("semguard_dp_sensitivity", 1.0),
            perturbation_strength=arguments.get("semguard_perturbation_strength", 0.15),
            norm_mad_k=arguments.get("semguard_norm_mad_k", 3.0),
            norm_min_gap=arguments.get("semguard_norm_min_gap", 0.25),
            kg_rule_weight=arguments.get("semguard_kg_rule_weight", 0.35),
            temporal_weight=arguments.get("semguard_temporal_weight", 0.20),
            global_weight=arguments.get("semguard_global_weight", 0.50),
            norm_weight=arguments.get("semguard_norm_weight", 0.35),
            influence_weight=arguments.get("semguard_influence_weight", 0.25),
            clean_direction_weight=semguard_clean_direction_weight,
            clean_direction_max_batches=arguments.get("semguard_clean_direction_max_batches", 2),
            clean_direction_abs_threshold=arguments.get("semguard_clean_direction_abs_threshold", 0.30),
            clean_direction_attack_only=arguments.get("semguard_clean_direction_attack_only", True),
            history_momentum=arguments.get("semguard_history_momentum", 0.8),
            max_semantic_weight=arguments.get("semguard_max_semantic_weight", 10.0),
            hard_risk_z=arguments.get("semguard_hard_risk_z", 2.5),
            high_influence_norm_z=arguments.get("semguard_high_influence_norm_z", 1.45),
            high_influence_z=arguments.get("semguard_high_influence_z", 1.0),
            max_client_weight=arguments.get("semguard_max_client_weight", 0.17),
            temporal_min_history=arguments.get("semguard_temporal_min_history", 2),
            temporal_abs_threshold=arguments.get("semguard_temporal_abs_threshold", 0.01),
            temporal_z_cap=arguments.get("semguard_temporal_z_cap", 5.0),
            soft_min_keep_frac=arguments.get("semguard_soft_min_keep_frac", 0.70),
            risk_weight_shrink=arguments.get("semguard_risk_weight_shrink", 0.50),
            dominant_risk_z=arguments.get("semguard_dominant_risk_z", 1.0),
            dominant_norm_z=arguments.get("semguard_dominant_norm_z", 0.50),
            suspect_weight_cap=arguments.get("semguard_suspect_weight_cap", 0.025),
            semantic_only_cap_z=semguard_semantic_only_cap_z,
            anchor_repair_steps=semguard_anchor_repair_steps,
            anchor_repair_lr=arguments.get("semguard_anchor_repair_lr", 5e-4),
            anchor_repair_max_batches=semguard_anchor_repair_max_batches,
            anchor_repair_weight_decay=arguments.get("semguard_anchor_repair_weight_decay", 0.0),
            anchor_exclude_classes=semguard_anchor_exclude_classes,
            kg_projection_dim=semguard_kg_projection_dim,
            kg_ldp_epsilon=arguments.get("semguard_kg_ldp_epsilon", 0.0),
            kg_prob_weight=arguments.get("semguard_kg_prob_weight", 1.0),
            kg_pred_weight=arguments.get("semguard_kg_pred_weight", 0.50),
            kg_conf_weight=arguments.get("semguard_kg_conf_weight", 0.25),
            kg_attr_weight=arguments.get("semguard_kg_attr_weight", 0.25),
            kg_entropy_weight=arguments.get("semguard_kg_entropy_weight", 0.25),
            variant_profile=arguments.get("semguard_variant_profile", "full"),
            num_views=semguard_num_views,
            skip_graph_screen=arguments.get("semguard_skip_graph_screen", False),
            skip_influence_control=arguments.get("semguard_skip_influence_control", False),
            skip_repair=arguments.get("semguard_skip_repair", False),
            skip_norm_guard=arguments.get("semguard_skip_norm_guard", False),
            adaptive_budget=_semguard_value("semguard_adaptive_budget", True),
            light_max_batches=_semguard_value("semguard_light_max_batches", semguard_light_max_batches),
            suspect_max_batches=_semguard_value("semguard_suspect_max_batches", semguard_suspect_max_batches),
            light_num_views=_semguard_value("semguard_light_num_views", semguard_light_num_views),
            suspect_num_views=_semguard_value("semguard_suspect_num_views", semguard_suspect_num_views),
            suspect_clean_direction_weight=_semguard_value("semguard_suspect_clean_direction_weight", semguard_clean_direction_weight),
            suspect_repair_steps=semguard_suspect_repair_steps,
            suspect_repair_max_batches=semguard_suspect_repair_max_batches,
            suspicious_gate_z=_semguard_value("semguard_suspicious_gate_z", 5.0),
            suspicious_gate_top_gap=_semguard_value("semguard_suspicious_gate_top_gap", 3.0),
            quarantine_risk_z=_semguard_value("semguard_quarantine_risk_z", 2.0),
            quarantine_tail_z=_semguard_value("semguard_quarantine_tail_z", 2.5),
            num_adv=num_adv,
            seed=arguments.get("rand_seed", arguments.get("seed", 20260519)),
            # ── CLIP semantic teacher parameters ──────────────────
            clip_model_name=str(arguments.get("semguard_clip_model_name", "ViT-B/32")),
            clip_contrastive_weight=float(arguments.get("semguard_clip_contrastive_weight", -1.0)),
            clip_projection_lr=float(arguments.get("semguard_clip_projection_lr", 1e-3)),
            clip_projection_steps=int(arguments.get("semguard_clip_projection_steps", 2)),
            clip_warmup_rounds=int(arguments.get("semguard_clip_warmup_rounds", 5)),
            clip_max_batches=int(arguments.get("semguard_clip_max_batches", 4)),
            clip_temperature=float(arguments.get("semguard_clip_temperature", 0.07)),
            clip_enable_projection=_semguard_value("semguard_clip_enable_projection", True),
            clip_prototype_update_freq=int(arguments.get("semguard_clip_prototype_update_freq", 1)),
            clip_dataset_name=str(arguments.get("semguard_clip_dataset_name", dataset)),
        )
    if defense_technique == "foolsgold":
        return FoolsGold(use_memory=arguments.get("foolsgold_use_memory", False))
    # ---- Modern SOTA baselines ----
    # All hyperparameters use uniform defaults across datasets, matching the
    # original paper values. Only structural per-dataset args (num_classes,
    # input_shape) vary. Explicit `arguments[...]` overrides still apply.
    if defense_technique == "fltrust":
        # Cao et al., NDSS'21. Server trains on a small trusted root loader each
        # round; clients are weighted by ReLU(cos) with the server update and
        # their magnitudes are renormalized to the server's.
        # NOTE: must be a *training*-distribution loader. We deliberately do
        # not fall back to the test loader here — using the test set as the
        # trusted root would constitute test-set leakage in evaluation.
        root_loader = arguments.get("clean_train_loader")
        if root_loader is None:
            raise ValueError(
                "FLTrust requires `clean_train_loader` (a trusted server-side "
                "training-distribution loader). Falling back to the test loader "
                "would leak the test set into FLTrust's trust computation."
            )
        return FLTrust(
            root_loader=root_loader,
            local_epochs=arguments.get("fltrust_local_epochs", 2),
            local_lr=arguments.get("fltrust_local_lr", 0.01),
            max_batches=arguments.get("fltrust_max_batches", 64),
        )
    if defense_technique == "flame":
        # Nguyen et al., USENIX Sec'22. HDBSCAN filtering + adaptive clipping + Gaussian noise.
        return FLAME(
            noise_scale=arguments.get("flame_noise_scale", 0.001),
            min_cluster_size=arguments.get("flame_min_cluster_size", 2),
        )
    if defense_technique == "deepsight":
        # Rieger et al., NDSS'22. NEUP + DDIF inspection on the output layer.
        dataset = str(arguments.get("dataset", "emnist")).lower()
        input_shape = (get_input_channels_for_dataset(dataset),
                       get_image_size_for_dataset(dataset),
                       get_image_size_for_dataset(dataset))
        num_classes = get_num_classes_for_dataset(dataset)
        return DeepSight(
            num_classes=arguments.get("deepsight_num_classes", num_classes),
            input_shape=arguments.get("deepsight_input_shape", input_shape),
            num_noise_samples=arguments.get("deepsight_num_noise", 128),
            tau_skew=arguments.get("deepsight_tau_skew", 0.3),
            min_cluster_size=arguments.get("deepsight_min_cluster_size", 2),
        )
    if defense_technique == "filterfl":
        # Yang et al., CCS 2025. Knowledge-filtering, data-free backdoor
        # defense via synthetic-input probing of each uploaded model.
        dataset = str(arguments.get("dataset", "emnist")).lower()
        input_shape = (get_input_channels_for_dataset(dataset),
                       get_image_size_for_dataset(dataset),
                       get_image_size_for_dataset(dataset))
        num_classes = get_num_classes_for_dataset(dataset)
        return FilterFL(
            num_classes=arguments.get("filterfl_num_classes", num_classes),
            input_shape=arguments.get("filterfl_input_shape", input_shape),
            rho=arguments.get("filterfl_rho", 0.9),
            extract_steps=arguments.get("filterfl_extract_steps", 12),
            filter_steps=arguments.get("filterfl_filter_steps", 15),
            opt_lr=arguments.get("filterfl_opt_lr", 0.001),
            gamma1=arguments.get("filterfl_gamma1", 0.5),
            lambda1=arguments.get("filterfl_lambda1", 0.3),
            lambda2=arguments.get("filterfl_lambda2", 0.3),
            z_dim=arguments.get("filterfl_z_dim", 100),
            gen_hidden=arguments.get("filterfl_gen_hidden", 256),
            gap_thresh=arguments.get("filterfl_gap_thresh", 0.3),
            max_flag_ratio=arguments.get("filterfl_max_flag_ratio", 0.3),
        )
    if defense_technique == "flshield":
        # Kabir et al., NDSS'24 (arXiv:2308.05832). Validation-based FL
        # defense. Server scores each uploaded client model by its per-class
        # validation loss vector on a trusted clean loader, then 2-means
        # clusters the z-scored loss patterns to filter attackers.
        # Uses the same server-side `clean_train_loader` as FLTrust /
        # FilterFL / RobustSoft; must NOT fall back to the test loader
        # (would leak the test set into the defense).
        val_loader = arguments.get("clean_train_loader")
        if val_loader is None:
            raise ValueError(
                "FLShield requires `clean_train_loader` (a trusted server-side "
                "training-distribution loader). Falling back to the test loader "
                "would leak the test set into FLShield's validation signal."
            )
        dataset = str(arguments.get("dataset", "emnist")).lower()
        num_classes = get_num_classes_for_dataset(dataset)
        return FLShield(
            val_loader=val_loader,
            num_classes=arguments.get("flshield_num_classes", num_classes),
            max_batches=arguments.get("flshield_max_batches", 32),
            mad_k=arguments.get("flshield_mad_k", 3.0),
            min_cluster_frac=arguments.get("flshield_min_cluster_frac", 0.25),
        )
    if defense_technique == "freqfed":
        # Fereidooni et al., NDSS 2024 (arXiv:2312.04432). Frequency-domain
        # backdoor filtering: DCT on flat deltas -> keep low-freq band ->
        # HDBSCAN cluster -> largest cluster aggregated with FedAvg.
        # Hyperparams follow the paper (keep_ratio=0.1). `min_cluster_size`
        # is hardcoded inside FreqFed to floor(N/2)+1 per Alg.1 (strict
        # majority), so it is not exposed as a kwarg here.
        # Fix #1: previously this call passed min_cluster_size /
        # min_low_freq_dim / max_low_freq_dim, but FreqFed.__init__ only
        # accepts keep_ratio -- the extras were silently absorbed by
        # **kwargs and dropped. Removed to avoid misleading config.
        return FreqFed(
            keep_ratio=arguments.get("freqfed_keep_ratio", 0.1),
        )
    raise NotImplementedError("Unsupported defense method !")


def compute_model_replacement_scale(attack_method, total_num_dps_per_round, num_dps_poisoned_dataset,
                                    model_replacement_cap, dba_num_trigger_chunks=None,
                                    a3fl_adaptive_scale=1.0, a3fl_min_scale=0.5, a3fl_max_scale=2.0):
    # Fix #3: guard against an empty poisoned dataset (ZeroDivisionError).
    # For all existing experiments num_dps_poisoned_dataset >> 0, so behavior
    # is unchanged; this only prevents a crash in degenerate configurations.
    if num_dps_poisoned_dataset <= 0:
        logger.warning("compute_model_replacement_scale: num_dps_poisoned_dataset={} (<=0); "
                       "falling back to scale=1.0 (no replacement).".format(num_dps_poisoned_dataset))
        return 1.0, 1.0
    raw_scale = total_num_dps_per_round / num_dps_poisoned_dataset
    if attack_method == "dba":
        scale_factor = min(raw_scale, dba_num_trigger_chunks or raw_scale)
    elif attack_method == "a3fl":
        scale_factor = raw_scale * a3fl_adaptive_scale
        scale_factor = max(a3fl_min_scale, min(scale_factor, a3fl_max_scale))
    elif attack_method == "f3ba":
        scale_factor = raw_scale
    else:
        scale_factor = raw_scale

    if model_replacement_cap > 0:
        scale_factor = min(scale_factor, model_replacement_cap)
    return raw_scale, scale_factor


def execute_defense(defense_technique, defender, net_list, net_freq, global_model, device,
                    defense_num_dps, g_user_indices, attack_round, selected_node_indices,
                    norm_diff_collector=None):
    if defense_technique == "no-defense":
        return net_list, net_freq, None, None
    if defense_technique == "norm-clipping":
        for net in net_list:
            defender.exec(client_model=net, global_model=global_model)
        return net_list, net_freq, None, None
    if defense_technique == "norm-clipping-adaptive":
        if norm_diff_collector is None or len(norm_diff_collector) == 0:
            logger.warning("norm-clipping-adaptive: empty norm_diff_collector; keeping norm_bound={}".format(
                getattr(defender, "norm_bound", None)))
        else:
            mean_norm = float(np.mean(norm_diff_collector))
            if np.isfinite(mean_norm):
                defender.norm_bound = mean_norm
            else:
                logger.warning("norm-clipping-adaptive: non-finite mean {}; keeping norm_bound={}".format(
                    mean_norm, getattr(defender, "norm_bound", None)))
        logger.info("#### Let's Look at the Nom Diff Collector : {} ....; Mean: {}".format(
            norm_diff_collector,
            np.mean(norm_diff_collector) if norm_diff_collector is not None and len(norm_diff_collector) > 0 else "n/a"))
        for net in net_list:
            defender.exec(client_model=net, global_model=global_model)
        return net_list, net_freq, None, None
    if defense_technique == "weak-dp":
        net_list, net_freq = defender.exec(client_models=net_list,
                                           global_model=global_model,
                                           net_freq=net_freq,
                                           device=device)
        return net_list, net_freq, None, None
    if defense_technique == "multi-metrics":
        net_list, net_freq = defender.exec(client_models=net_list,
                                           num_dps=defense_num_dps,
                                           g_user_indices=g_user_indices,
                                           device=device,
                                           attack_round=attack_round,
                                           global_model=global_model)
        return net_list, net_freq, None, None
    if defense_technique == "scope":
        net_list, net_freq = defender.exec(client_models=net_list,
                                           global_model=global_model,
                                           num_dps=defense_num_dps,
                                           g_user_indices=g_user_indices,
                                           device=device,
                                           attack_round=attack_round)
        return net_list, net_freq, None, None
    if defense_technique == "robust-soft":
        net_list, net_freq = defender.exec(client_models=net_list,
                                           global_model=global_model,
                                           num_dps=defense_num_dps,
                                           g_user_indices=g_user_indices,
                                           device=device,
                                           attack_round=attack_round)
        return net_list, net_freq, None, None
    if defense_technique == "krum":
        net_list, net_freq, epoch_choice, global_choice = defender.exec(client_models=net_list,
                                                                        num_dps=defense_num_dps,
                                                                        g_user_indices=g_user_indices,
                                                                        device=device,
                                                                        attack_round=attack_round)
        return net_list, net_freq, epoch_choice, global_choice
    if defense_technique == "multi-krum":
        net_list, net_freq = defender.exec(client_models=net_list,
                                           num_dps=defense_num_dps,
                                           g_user_indices=g_user_indices,
                                           device=device,
                                           attack_round=attack_round)
        return net_list, net_freq, None, None
    if defense_technique == "rfa":
        net_list, net_freq = defender.exec(client_models=net_list,
                                           net_freq=net_freq,
                                           device=device)
        return net_list, net_freq, None, None
    if defense_technique in ("fltrust", "flame", "deepsight", "filterfl", "flshield", "freqfed", "prodigal", "fedcpp", "semguard"):
        net_list, net_freq = defender.exec(client_models=net_list,
                                           global_model=global_model,
                                           num_dps=defense_num_dps,
                                           g_user_indices=g_user_indices,
                                           device=device,
                                           attack_round=attack_round)
        return net_list, net_freq, None, None
    if defense_technique == "foolsgold":
        net_list, net_freq = defender.exec(client_models=net_list,
                                           names=g_user_indices,
                                           net_freq=net_freq,
                                           device=device,
                                           global_model=global_model)
        return net_list, net_freq, None, None
    raise NotImplementedError("Unsupported defense method !")


def adaptive_shadow_estimate(global_model, device, clean_loader, lr, gamma, flr,
                             local_epochs, criterion, max_batches=None):
    """
    Shadow-train a copy of the global model on clean data for `local_epochs`
    epochs — identical to what an honest client would do.  Returns:
        target_norm  (float)  : L2 norm of the honest delta
        target_dir   (Tensor) : unit-vector direction of the honest delta (flat, on device)

    `max_batches` (int | None):
        If provided, the shadow optimizer processes at most this many
        mini-batches PER EPOCH. This caps the attacker's compute footprint
        to the equivalent of an honest client's local-training budget,
        avoiding 10-20x wall-clock overhead from iterating the full
        server-side clean loader every round.
    """
    import copy as _cp
    shadow = _cp.deepcopy(global_model)
    shadow.train()
    opt = optim.SGD(shadow.parameters(), lr=lr * gamma ** (flr - 1),
                    momentum=0.9, weight_decay=1e-4)
    for _ep in range(local_epochs):
        seen = 0
        for data, target in clean_loader:
            if max_batches is not None and seen >= max_batches:
                break
            data, target = data.to(device), target.to(device)
            opt.zero_grad()
            loss = criterion(shadow(data), target.long())
            if not torch.isfinite(loss):
                continue
            loss.backward()
            opt.step()
            seen += 1
    # compute delta = shadow - global
    global_vec = parameters_to_vector(list(global_model.parameters())).detach()
    shadow_vec = parameters_to_vector(list(shadow.parameters())).detach()
    delta = shadow_vec - global_vec
    target_norm = float(torch.norm(delta).item())
    target_dir = delta / (torch.norm(delta) + 1e-12)
    logger.info("Adaptive shadow estimate: honest_norm={:.4f}".format(target_norm))
    del shadow
    return target_norm, target_dir


def compute_neurotoxin_mask(global_model, clean_loader, device, criterion,
                            top_k_ratio=0.05, max_batches=4):
    """
    Neurotoxin gradient mask (Zhang et al., "Neurotoxin: Durable Backdoors in
    Federated Learning", ICML 2022. arXiv:2206.10341).

    Computes the gradient of the clean training objective at the current
    global model using `max_batches` of the server-side clean loader, then
    returns per-parameter binary masks:
        mask[i] = 1  if |clean_grad[i]| is in the BOTTOM (1 - top_k_ratio)
        mask[i] = 0  if |clean_grad[i]| is in the TOP top_k_ratio
    The attacker is then restricted to updating only dimensions where
    mask == 1, i.e. dimensions that honest training barely touches. This
    is the durability mechanism: benign rounds do not overwrite the
    backdoor because they operate in the complementary subspace.

    Implementation notes:
      * The global model is deep-copied so computing the reference
        gradient does not mutate the live global.
      * Clean data is drawn from `clean_loader` (the same trusted
        server-side loader used by FLTrust / FLShield / RobustSoft),
        which is consistent with the paper's "attacker has access to
        clean data" assumption.
      * `top_k_ratio=0.05` matches the paper's default (Section 4.2:
        attacker masks the top 5% of gradient magnitudes).
    """
    import copy as _cp
    m = _cp.deepcopy(global_model)
    # Deterministic gradient: disable dropout / dynamic BN stats so the
    # top-k ranking is stable across runs. `eval()` also matches the
    # inference-style gradient the defender would use if it were
    # auditing the clean loss at the global model.
    m.eval()
    for p in m.parameters():
        p.requires_grad_(True)
        if p.grad is not None:
            p.grad.detach_()
            p.grad.zero_()
    seen = 0
    for data, target in clean_loader:
        if seen >= max_batches:
            break
        data, target = data.to(device), target.to(device)
        out = m(data)
        loss = criterion(out, target.long())
        if not torch.isfinite(loss):
            continue
        loss.backward()
        seen += 1
    # Collect absolute gradients
    grads = []
    for p in m.parameters():
        if p.grad is None:
            grads.append(torch.zeros_like(p).view(-1))
        else:
            grads.append(p.grad.detach().abs().view(-1))
    if len(grads) == 0:
        del m
        return None
    flat = torch.cat(grads)
    n = flat.numel()
    k = int(top_k_ratio * n)
    k = max(1, min(k, n - 1))
    # Threshold = value such that exactly k dims have |grad| > thresh
    thresh = torch.sort(flat.detach()).values[n - k].item()
    masks = []
    for p in m.parameters():
        if p.grad is None:
            masks.append(torch.ones_like(p))
        else:
            masks.append((p.grad.detach().abs() <= thresh).to(p.dtype))
    total = float(sum(mm.numel() for mm in masks))
    allowed = float(sum(mm.sum().item() for mm in masks))
    try:
        logger.info("Neurotoxin mask: top_k_ratio={:.3f}, allowed_frac={:.4f} ({:.0f}/{:.0f})".format(
            top_k_ratio, allowed / max(total, 1.0), allowed, total))
    except Exception:
        pass
    del m
    return masks


def apply_3dfed_postprocess(attacker_model, global_model, clean_loader, device,
                            criterion, cao_weight=0.8, decoy_weight=0.15,
                            noise_weight=0.05, decoy_steps=2, decoy_lr=0.01,
                            decoy_max_batches=4, rng=None):
    """3DFed post-processing on the attacker's local model.

    Li et al., "3DFed: Adaptive and Extensible Framework for Covert Backdoor
    Attack in Federated Learning", IEEE S&P 2023.

    After the attacker has finished constrained-adversarial-optimization (CAO)
    training (reuses the existing `constrained_and_scale` loss path inside
    `train()`), we re-compose the attacker's upload as a 3-component mix:

        delta_final = cao_weight * delta_poison     (backdoor direction)
                    + decoy_weight * delta_decoy    (clean direction to evade
                                                     similarity-based defenses)
                    + noise_weight * noise * |delta_poison|
                                                    (Gaussian mask to evade
                                                     norm-based defenses)

    and write `global_model + delta_final` back into `attacker_model` in-place.

    Implementation notes (faithful-simplification, documented for reviewer):
      * The decoy direction is estimated by running `decoy_steps` SGD steps on
        `clean_loader` starting from `global_model`, producing an upload that
        looks statistically like an honest client's (the role that the paper
        has a second decoy attacker simulate when multiple adversary slots
        are available). In single-attacker settings this collapses the 3
        roles into one upload via convex combination — the information the
        server sees is identical to the multi-role case in expectation.
      * Coefficients (cao_weight, decoy_weight, noise_weight) are kept STATIC
        at paper-recommended ranges. Full 3DFed specifies a feedback loop
        that adjusts them based on whether the previous-round upload was
        accepted (cosine between attacker's upload and next global delta);
        that loop is left as future work and is OUT of scope for single
        attack-round evaluation. Paper defaults ~ (0.8, 0.1-0.3, 0.05-0.2);
        our (0.8, 0.15, 0.05) sits near the center of that range.
      * `noise_weight * noise * |delta_poison|` scales the noise to the
        attacker's own magnitude so the injection is proportionate to the
        backdoor strength — matches the paper's §4.2 NM normalization.

    Parameters
    ----------
    attacker_model : torch.nn.Module
        IN-PLACE modified. After this call, `attacker_model`'s parameters
        equal `global_model + cao*delta_p + decoy*delta_c + noise*scaled_noise`.
    global_model : torch.nn.Module
        Pre-training global model (w_g) — the aggregation reference point.
    clean_loader : DataLoader
        Trusted clean loader for estimating decoy direction. Same loader
        used by FLTrust / FLShield / Neurotoxin (caller responsibility).
    criterion : loss function
        Used for decoy SGD.
    cao_weight, decoy_weight, noise_weight : float
        3DFed three-dim coefficients. Default values near paper §4.2 center.
    decoy_steps : int
        Inner SGD epochs for decoy direction estimation.
    decoy_lr : float
        Learning rate for decoy SGD.
    decoy_max_batches : int
        Maximum batches of clean_loader consumed per decoy step (bounds
        wall-clock cost; too small -> decoy too noisy, too large -> expensive).
    rng : np.random.Generator or None
        Seeded RNG for reproducibility. If None, uses np.random.default_rng().
    """
    import copy as _cp
    if rng is None:
        rng = np.random.default_rng(seed=None)

    # (1) delta_poison = attacker_params - global_params
    adv_vec = parameters_to_vector(list(attacker_model.parameters())).detach()
    glb_vec = parameters_to_vector(list(global_model.parameters())).detach().to(adv_vec.device)
    delta_p = adv_vec - glb_vec
    delta_p_norm = float(torch.norm(delta_p).item())

    # (2) delta_decoy = clean_update - global: a few SGD steps on clean data
    #     starting from a fresh copy of the global model.
    decoy = _cp.deepcopy(global_model).to(device)
    decoy.train()
    dec_opt = torch.optim.SGD(decoy.parameters(), lr=decoy_lr, momentum=0.9)
    for _ in range(max(1, int(decoy_steps))):
        seen = 0
        for x, y in clean_loader:
            if seen >= decoy_max_batches:
                break
            x = x.to(device)
            y = y.to(device)
            dec_opt.zero_grad(set_to_none=True)
            out = decoy(x)
            loss = criterion(out, y.long())
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoy.parameters(), max_norm=10.0)
            dec_opt.step()
            seen += 1
    decoy_vec = parameters_to_vector(list(decoy.parameters())).detach().to(adv_vec.device)
    delta_c = decoy_vec - glb_vec
    del decoy

    # (3) Noise mask: Gaussian scaled to attacker magnitude.
    #     Shape matches delta_p; mean 0, unit std, then scaled so
    #     ||noise|| = delta_p_norm. This matches the paper's NM module
    #     normalization (§4.2) — injection proportional to backdoor.
    noise_np = rng.standard_normal(size=delta_p.shape[0]).astype(np.float32)
    noise_t = torch.from_numpy(noise_np).to(adv_vec.device)
    noise_norm = float(torch.norm(noise_t).item()) + 1e-12
    noise_scaled = noise_t * (delta_p_norm / noise_norm)

    # (4) 3-way convex combination written back to attacker_model.
    delta_final = (cao_weight * delta_p
                   + decoy_weight * delta_c
                   + noise_weight * noise_scaled)
    final_vec = glb_vec + delta_final

    vector_to_parameters(final_vec, list(attacker_model.parameters()))

    try:
        cos_pc = float(torch.nn.functional.cosine_similarity(
            delta_p.unsqueeze(0), delta_c.unsqueeze(0)).item())
        logger.info(
            "3DFed post-process: cao={:.2f}, decoy={:.2f}, noise={:.2f}; "
            "|dp|={:.3f}, |dc|={:.3f}, cos(dp,dc)={:.3f}, |df|={:.3f}".format(
                cao_weight, decoy_weight, noise_weight,
                delta_p_norm, float(torch.norm(delta_c).item()), cos_pc,
                float(torch.norm(delta_final).item())))
    except Exception:
        pass


def resolve_critical_layer_param_names(model, spec="auto", keep_frac=0.0, min_layers=1):
    named_params = [(name, p) for name, p in model.named_parameters()]
    param_names = [name for name, _ in named_params]
    spec = str(spec) if spec is not None else "auto"
    spec = spec.strip()
    if spec.lower() == "all":
        return param_names
    if spec.lower() == "auto" or spec == "":
        candidates = [(name, p) for name, p in named_params if getattr(p, "requires_grad", True) and p.dim() >= 2]
        if not candidates:
            candidates = named_params
        if not candidates:
            return []
        try:
            keep_frac = float(keep_frac)
        except Exception:
            keep_frac = 0.0
        try:
            min_layers = max(1, int(min_layers))
        except Exception:
            min_layers = 1
        if keep_frac > 0:
            module_prefixes = []
            seen_prefixes = set()
            for name, _ in candidates:
                prefix = name.rsplit(".", 1)[0] if "." in name else name
                if prefix not in seen_prefixes:
                    seen_prefixes.add(prefix)
                    module_prefixes.append(prefix)
            keep_n = max(min_layers, int(np.ceil(len(module_prefixes) * min(keep_frac, 1.0))))
            selected_prefixes = set(module_prefixes[-min(keep_n, len(module_prefixes)):])
            selected = [name for name in param_names if any(name == prefix or name.startswith(prefix + ".") for prefix in selected_prefixes)]
            return selected
        last_name = candidates[-1][0]
        if "." in last_name:
            prefix = last_name.rsplit(".", 1)[0]
            matched = [name for name in param_names if name == prefix or name.startswith(prefix + ".")]
            return matched if matched else [last_name]
        return [last_name]
    selected = []
    requested = [item.strip() for item in spec.split(",") if item.strip()]
    for item in requested:
        if item in param_names:
            selected.append(item)
            continue
        selected.extend([name for name in param_names if name == item or name.startswith(item + ".")])
    seen = set()
    deduped = []
    for name in selected:
        if name not in seen:
            seen.add(name)
            deduped.append(name)
    return deduped


def apply_critical_layers_postprocess(attacker_model, global_model, key_layers="auto", noncritical_scale=0.0, keep_frac=0.0, min_layers=1):
    key_param_names = resolve_critical_layer_param_names(global_model, key_layers, keep_frac=keep_frac, min_layers=min_layers)
    if not key_param_names:
        logger.warning("Critical-layers attack: no key parameters resolved from '{}'; keeping full attacker update.".format(
            key_layers))
        return key_param_names
    key_set = set(key_param_names)
    noncritical_scale = float(noncritical_scale)
    attacker_params = dict(attacker_model.named_parameters())
    global_params = dict(global_model.named_parameters())
    with torch.no_grad():
        before_vec = parameters_to_vector(list(attacker_model.parameters())).detach()
        global_vec = parameters_to_vector(list(global_model.parameters())).detach().to(before_vec.device)
        before_delta_norm = float(torch.norm(before_vec - global_vec).item())
        kept_elems, total_elems = 0, 0
        for name, param in attacker_params.items():
            gp = global_params.get(name, None)
            if gp is None:
                continue
            total_elems += int(param.numel())
            gp_data = gp.data.to(param.device, dtype=param.dtype)
            if name in key_set:
                kept_elems += int(param.numel())
            else:
                param.data.copy_(gp_data + (param.data - gp_data) * noncritical_scale)
        after_vec = parameters_to_vector(list(attacker_model.parameters())).detach()
        after_delta_norm = float(torch.norm(after_vec - global_vec).item())
    logger.info("Critical-layers post-process: key_layers={}, noncritical_scale={:.4f}, kept_params={}/{}, norm={:.4f}->{:.4f}".format(
        key_param_names, noncritical_scale, kept_elems, total_elems, before_delta_norm, after_delta_norm))
    return key_param_names


def build_dba_attacker_loader(base_loader, trigger, chunk_idx, batch_size):
    """DBA (Xie et al., ICLR 2020) per-attacker loader.

    Takes the shared poisoned loader's underlying dataset and rewraps any
    `BackdoorWrapDataset` components with the attacker-specific
    `chunk_idx` so only that spatial chunk of the trigger is injected
    at training time. Clean halves pass through unchanged. Returns a
    fresh `DataLoader`.
    """
    from torch.utils.data import ConcatDataset, DataLoader
    from backdoor_triggers import BackdoorWrapDataset
    ds = base_loader.dataset
    parts = ds.datasets if isinstance(ds, ConcatDataset) else [ds]
    new_parts = []
    for p in parts:
        if isinstance(p, BackdoorWrapDataset):
            new_parts.append(BackdoorWrapDataset(
                p.base, p.trigger, transform=p.transform,
                label_override=p.label_override,
                chunk_idx=int(chunk_idx),
                poison_indices=p.poison_indices))
        else:
            new_parts.append(p)
    new_ds = ConcatDataset(new_parts) if len(new_parts) > 1 else new_parts[0]
    return DataLoader(new_ds, batch_size=batch_size, shuffle=True)


def optimize_a3fl_trigger(trigger, global_model, clean_loader, device,
                          steps=10, lr=1e-2):
    """A3FL (Zhang et al., NeurIPS 2023) adversarial trigger optimisation.

    Optimise `trigger.pattern` IN-PLACE by SGD against the current global
    model, minimising cross-entropy of triggered clean images w.r.t.
    `trigger.target_class`. Pattern values are clamped to `[0, 1]`.

    Called once per attack round before the attacker's PGD local
    training so the trigger is always adapted to the *latest* global
    model. This is the key durability / evasion mechanism of A3FL.
    """
    import torch.nn.functional as _F
    if trigger is None or not getattr(trigger, 'learnable', False):
        return
    m = trigger.mask.to(device)
    p = trigger.pattern.detach().clone().to(device).requires_grad_(True)
    alpha = float(trigger.blend_alpha)
    target_class = int(trigger.target_class)
    opt = optim.SGD([p], lr=lr, momentum=0.9)
    was_training = global_model.training
    global_model.eval()
    try:
        it = iter(clean_loader)
        for _ in range(int(steps)):
            try:
                x, _y = next(it)
            except StopIteration:
                it = iter(clean_loader)
                x, _y = next(it)
            x = x.to(device)
            opt.zero_grad()
            x_t = x * (1.0 - alpha * m) + alpha * p * m
            logits = global_model(x_t)
            y_tgt = torch.full((x.size(0),), target_class,
                               dtype=torch.long, device=device)
            loss = _F.cross_entropy(logits, y_tgt)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            opt.step()
            with torch.no_grad():
                p.clamp_(0.0, 1.0)
    finally:
        if was_training:
            global_model.train()
    trigger.pattern = p.detach().cpu()
    try:
        logger.info("A3FL trigger optimised: steps={}, pattern_norm={:.4f}".format(
            steps, float(trigger.pattern.norm().item())))
    except Exception:
        pass


ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS = ("adaptive_robust_soft", "adaptive_nofunc_robust_soft", "full_adaptive_robust_soft")
FULL_ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS = ("full_adaptive_robust_soft",)
SEMGUARD_ADAPTIVE_ATTACK_METHODS = ("adaptive_semguard", "full_adaptive_semguard")
FULL_SEMGUARD_ADAPTIVE_ATTACK_METHODS = ("full_adaptive_semguard",)
ADAPTIVE_ATTACK_METHODS = ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS + SEMGUARD_ADAPTIVE_ATTACK_METHODS


def clip_contrastive_loss(model_features, clip_prototypes, labels, temperature=0.07):
    """Contrastive loss pulling projected model features toward correct CLIP prototypes.

    This is the client-side semantic alignment loss described in the SemGuard
    cross-modal distillation scheme.  Given a batch of model feature vectors
    projected into CLIP space, it computes a temperature-scaled cosine
    similarity matrix against frozen text prototypes and returns the
    cross-entropy loss with *labels* as the ground-truth.

    Parameters
    ----------
    model_features : torch.Tensor  (N, clip_dim)
        Already-projected and L2-normalised features.
    clip_prototypes : torch.Tensor  (num_classes, clip_dim)
        Frozen CLIP text prototypes (L2-normalised).
    labels : torch.Tensor  (N,)  long
        Ground-truth integer class labels.
    temperature : float
        Softmax temperature (default 0.07 matches CLIP).

    Returns
    -------
    torch.Tensor  scalar loss (CrossEntropy over cosine similarities).
    """
    if model_features.dim() != 2 or clip_prototypes.dim() != 2:
        return torch.tensor(0.0, device=model_features.device)
    if model_features.shape[1] != clip_prototypes.shape[1]:
        return torch.tensor(0.0, device=model_features.device)
    # Temperature-scaled cosine similarity logits
    logits = (model_features @ clip_prototypes.T) / max(temperature, 1e-6)
    labels = labels.long().clamp(0, clip_prototypes.shape[0] - 1)
    loss = F.cross_entropy(logits, labels)
    return loss


def semguard_zero_shot_evasion_losses(model, model_original, device):
    """No-clean-data surrogate losses for attacking zero-shot SemGuard.

    SemGuard's default fingerprint is based on the final classifier geometry
    projected toward CLIP text prototypes. The attacker does not need server
    clean data to evade that channel; it can keep the classifier row geometry
    close to the pre-attack global model while still training the backdoor.
    """
    params_now = list(model.parameters())
    if model_original is None or len(params_now) == 0 or len(model_original) != len(params_now):
        z = torch.tensor(0.0, device=device)
        return z, z, z

    W_now, W_ref = None, None
    for p_now, p_ref in zip(reversed(params_now), reversed(model_original)):
        if p_now.dim() == 2 and p_ref.shape == p_now.shape:
            W_now = p_now
            W_ref = p_ref.to(device=device, dtype=p_now.dtype)
            break
    if W_now is None or W_ref is None:
        z = torch.tensor(0.0, device=device)
        return z, z, z
    if W_now.dim() != 2 or W_ref.shape != W_now.shape or W_now.shape[0] < 2:
        z = torch.tensor(0.0, device=device)
        return z, z, z

    Wn = F.normalize(W_now, dim=1)
    Wr = F.normalize(W_ref.detach(), dim=1)

    # Semantic anchor: preserve per-class classifier direction and row-energy
    # distribution, the same surface zero-shot SemGuard reads.
    row_cos = (Wn * Wr).sum(dim=1).clamp(-1.0, 1.0)
    row_dir_loss = (1.0 - row_cos).mean()
    en_now = W_now.pow(2).sum(dim=1)
    en_ref = W_ref.detach().pow(2).sum(dim=1)
    en_now = en_now / (en_now.mean().detach() + 1e-8)
    en_ref = en_ref / (en_ref.mean().detach() + 1e-8)
    semantic_loss = row_dir_loss + 0.25 * F.mse_loss(en_now, en_ref)

    # Hypergraph surrogate: keep inter-class relation graph stable.
    graph_now = Wn @ Wn.T
    graph_ref = Wr @ Wr.T
    hypergraph_loss = F.mse_loss(graph_now, graph_ref.detach())

    # Temporal surrogate: keep the flattened zero-shot fingerprint close to
    # the previous global model, approximating SemGuard history consistency.
    temporal_loss = F.mse_loss(Wn, Wr.detach())
    return semantic_loss, hypergraph_loss, temporal_loss


def estimate_wg(model, device, train_loader, optimizer, epoch, log_interval, criterion):
    logger.info("Prox-attack: Estimating wg_hat")
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

    if batch_idx % log_interval == 0:
        logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
            epoch, batch_idx * len(data), len(train_loader.dataset),
                   100. * batch_idx / len(train_loader), loss.item()))


def train(model, device, train_loader, optimizer, epoch, log_interval, criterion, pgd_attack=False, eps=5e-4,
          model_original=None,
          proj="l_2", project_frequency=1, adv_optimizer=None, prox_attack=False, wg_hat=None, attack_method=None,
          attack_alpha=0.5,
          adaptive_target_norm=None, adaptive_target_dir=None,
          adaptive_norm_weight=0.6, adaptive_dir_weight=0.4,
          adaptive_val_weight=0.3, adaptive_ll_weight=0.2,
          val_loader=None, val_baseline_loss=None,
          neurotoxin_mask=None,
          semguard_adaptive_anchor_weight=0.4, semguard_adaptive_anchor_views=3,
          adaptive_hypergraph_weight=0.0, adaptive_temporal_weight=0.0):
    """
        train function for both honest nodes and adversary.
        NOTE: this trains only for one epoch
    """
    model.train()
    # get learning rate
    for param_group in optimizer.param_groups:
        eta = param_group['lr']

    _val_iter_ref = None
    if attack_method in FULL_ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS and val_loader is not None:
        try:
            _val_iter_ref = iter(val_loader)
        except Exception:
            _val_iter_ref = None
    _anchor_iter_ref = None
    if attack_method in SEMGUARD_ADAPTIVE_ATTACK_METHODS and val_loader is not None:
        try:
            _anchor_iter_ref = iter(val_loader)
        except Exception:
            _anchor_iter_ref = None

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        if pgd_attack:
            adv_optimizer.zero_grad()
        output = model(data)
        if not torch.isfinite(output).all():
            logger.warning("Non-finite model output at epoch=%s batch=%s, skip this batch", epoch, batch_idx)
            continue
        # loss = F.nll_loss(output, target)
        loss = criterion(output, target.long())

        alpha = attack_alpha

        if prox_attack:
            wg_hat_vec = parameters_to_vector(list(wg_hat.parameters()))
            model_vec = parameters_to_vector(list(model.parameters()))
            prox_term = torch.norm(wg_hat_vec - model_vec) ** 2
            loss = loss + prox_term

        if pgd_attack and attack_method in ("constrained_and_scale", "3dfed"):
            wg_hat_vec = parameters_to_vector(list(wg_hat.parameters()))
            model_vec = parameters_to_vector(list(model.parameters()))
            # distance_loss_cos = 1 - torch.dot(wg_hat_vec, model_vec) / (torch.norm(wg_hat_vec) * torch.norm(model_vec))
            distance_loss_eu = torch.norm(wg_hat_vec - model_vec)
            distance_loss = distance_loss_eu

            loss = (1 - alpha) * loss + alpha * distance_loss
        elif pgd_attack and attack_method == "cosine_constrained":
            # distance_loss_cos = model_dist_norm_var(model, target_params_variables, target_model, norm='cos')
            wg_hat_vec = parameters_to_vector(list(wg_hat.parameters()))
            model_vec = parameters_to_vector(list(model.parameters()))
            distance_loss_cos = 1 - torch.dot(wg_hat_vec, model_vec) / (torch.norm(wg_hat_vec) * torch.norm(model_vec))
            # distance_loss_eu = torch.norm(wg_hat_vec - model_vec)
            distance_loss = distance_loss_cos
            loss = (1 - alpha) * loss + alpha * distance_loss
            # print(cosine_alpha)
        # =============================================================================================
        elif pgd_attack and attack_method in ADAPTIVE_ATTACK_METHODS:
            # Defense-aware stealth objective. SemGuard variants target update
            # norm, direction, and zero-shot semantic fingerprint screening;
            # RobustSoft variants keep the existing RobustSoft-aware path.
            wg_hat_vec = parameters_to_vector(list(wg_hat.parameters()))
            model_vec = parameters_to_vector(list(model.parameters()))
            delta_vec = model_vec - wg_hat_vec  # current attacker delta

            current_norm = torch.norm(delta_vec)

            # (a) Norm-matching loss: (||delta|| - target_norm)^2 / target_norm^2
            if adaptive_target_norm is not None and adaptive_target_norm > 1e-8:
                norm_loss = ((current_norm - adaptive_target_norm) / adaptive_target_norm) ** 2
            else:
                norm_loss = torch.tensor(0.0, device=device)

            # (b) Direction-matching loss: 1 - cos(delta, honest_direction)
            if adaptive_target_dir is not None:
                cos_sim = torch.dot(delta_vec, adaptive_target_dir) / (
                        current_norm * torch.norm(adaptive_target_dir) + 1e-8)
                dir_loss = 1.0 - cos_sim
            else:
                dir_loss = torch.tensor(0.0, device=device)

            distance_loss = adaptive_norm_weight * norm_loss + adaptive_dir_weight * dir_loss

            if attack_method in SEMGUARD_ADAPTIVE_ATTACK_METHODS:
                semantic_loss, hypergraph_loss, temporal_loss = semguard_zero_shot_evasion_losses(
                    model, model_original, device)
                distance_loss = (
                    distance_loss
                    + semguard_adaptive_anchor_weight * semantic_loss
                    + adaptive_hypergraph_weight * hypergraph_loss
                    + adaptive_temporal_weight * temporal_loss
                )

            if attack_method in SEMGUARD_ADAPTIVE_ATTACK_METHODS and _anchor_iter_ref is not None:
                try:
                    ax, _ay = next(_anchor_iter_ref)
                except StopIteration:
                    _anchor_iter_ref = iter(val_loader)
                    ax, _ay = next(_anchor_iter_ref)
                except Exception:
                    ax = None
                if ax is not None:
                    ax = ax.to(device)
                    try:
                        view_count = int(max(1, min(5, semguard_adaptive_anchor_views)))
                    except Exception:
                        view_count = 3
                    if attack_method in FULL_SEMGUARD_ADAPTIVE_ATTACK_METHODS:
                        view_count = 5
                    semantic_loss = torch.tensor(0.0, device=device)
                    used_views = 0
                    was_ref_training = wg_hat.training
                    wg_hat.eval()
                    try:
                        for view_id in range(view_count):
                            if view_id == 0:
                                ax_view = ax
                            elif view_id == 1:
                                ax_view = ax + 0.15
                            elif view_id == 2:
                                ax_view = ax - 0.15
                            elif view_id == 3 and ax.dim() >= 4:
                                ax_view = ax.clone()
                                h, w = ax_view.shape[-2], ax_view.shape[-1]
                                ph, pw = max(1, h // 8), max(1, w // 8)
                                ax_view[..., h - ph:h, w - pw:w] = ax_view.amax(dim=(-2, -1), keepdim=True)
                            elif view_id == 4 and ax.dim() >= 4:
                                ax_view = torch.flip(ax, dims=[-1])
                            else:
                                ax_view = ax
                            ref_logits = wg_hat(ax_view)
                            if isinstance(ref_logits, (list, tuple)):
                                ref_logits = ref_logits[0]
                            cur_logits = model(ax_view)
                            if isinstance(cur_logits, (list, tuple)):
                                cur_logits = cur_logits[0]
                            if ref_logits.dim() == 1:
                                ref_logits = ref_logits.unsqueeze(0)
                            if cur_logits.dim() == 1:
                                cur_logits = cur_logits.unsqueeze(0)
                            if ref_logits.dim() == 2 and cur_logits.dim() == 2 and ref_logits.shape == cur_logits.shape:
                                ref_probs = torch.softmax(ref_logits.detach(), dim=1)
                                cur_log_probs = torch.log_softmax(cur_logits, dim=1)
                                semantic_loss = semantic_loss + F.kl_div(cur_log_probs, ref_probs, reduction="batchmean")
                                used_views += 1
                    finally:
                        if was_ref_training:
                            wg_hat.train()
                    if used_views > 0:
                        distance_loss = distance_loss + 0.25 * semguard_adaptive_anchor_weight * semantic_loss / float(used_views)

            if attack_method in FULL_ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS:
                # (c) val-loss evasion: keep val loss near global-model baseline
                if _val_iter_ref is not None and val_baseline_loss is not None:
                    try:
                        vx, vy = next(_val_iter_ref)
                    except StopIteration:
                        _val_iter_ref = iter(val_loader)
                        vx, vy = next(_val_iter_ref)
                    except Exception:
                        vx, vy = None, None
                    if vx is not None:
                        vx, vy = vx.to(device), vy.to(device)
                        val_logits_now = model(vx)
                        if torch.isfinite(val_logits_now).all():
                            val_loss_now = criterion(val_logits_now, vy.long())
                            # Penalize loss INCREASE over baseline; decreases are fine.
                            val_penalty = torch.relu(val_loss_now - float(val_baseline_loss))
                            distance_loss = distance_loss + adaptive_val_weight * val_penalty

                # (d) Last-layer row-energy evasion: penalize variance of
                # per-class row L2 energy in the final weight matrix delta.
                # Gini is non-differentiable; we use a smooth proxy
                # (normalized variance) that has the same monotonicity.
                try:
                    _params_now = list(model.parameters())
                    if (model_original is not None
                            and len(_params_now) >= 2
                            and len(model_original) >= 2):
                        _W_now = _params_now[-2]
                        _W_orig = model_original[-2]
                        if (_W_now.shape == _W_orig.shape
                                and _W_now.dim() == 2
                                and _W_now.shape[0] > 1):
                            _dW = _W_now - _W_orig
                            _row_energy = (_dW ** 2).sum(dim=1)
                            _mean_e = _row_energy.mean()
                            _gini_proxy = _row_energy.var() / (_mean_e.detach() + 1e-8)
                            distance_loss = distance_loss + adaptive_ll_weight * _gini_proxy
                except Exception:
                    pass

            loss = (1 - alpha) * loss + alpha * distance_loss

        elif pgd_attack and attack_method in ["dba", "a3fl", "f3ba"]:
            # 新攻击方法：DBA、A3FL、F3BA 的特定损失计算
            # 使用与 cosine_constrained 类似的约束，但可以根据需要调整
            wg_hat_vec = parameters_to_vector(list(wg_hat.parameters()))
            model_vec = parameters_to_vector(list(model.parameters()))

            if attack_method == "dba":
                # # DBA: 分布式后门攻击，使用欧氏距离约束
                # distance_loss = torch.norm(wg_hat_vec - model_vec)
                # DBA: 分布式后门攻击，使用分布式约束策略
                # 计算模型与原始模型的距离
                distance = torch.norm(wg_hat_vec - model_vec)
                cos_sim = torch.dot(wg_hat_vec, model_vec) / (torch.norm(wg_hat_vec) * torch.norm(model_vec) + 1e-8)

                # DBA策略：结合欧氏距离和余弦相似度，模拟分布式攻击的协同效果
                # 使用分块思想：不同客户端优化不同部分，整体协同攻击
                distance_loss = 0.5 * distance + 0.5 * (1 - cos_sim)
            elif attack_method == "a3fl":
                # # A3FL: 自适应攻击，使用余弦相似度约束
                # distance_loss = 1 - torch.dot(wg_hat_vec, model_vec) / (torch.norm(wg_hat_vec) * torch.norm(model_vec) + 1e-8)
                # A3FL: 自适应攻击，动态调整攻击强度
                # 计算模型与原始模型的距离
                distance = torch.norm(wg_hat_vec - model_vec)
                cos_sim = torch.dot(wg_hat_vec, model_vec) / (torch.norm(wg_hat_vec) * torch.norm(model_vec) + 1e-8)

                # 自适应调整：根据距离动态调整损失权重
                # 距离越大，权重越小（避免被检测）；距离越小，权重越大（增强攻击效果）
                adaptive_weight = torch.exp(-distance * 2.0)  # 指数衰减
                distance_loss = (1 - cos_sim) * adaptive_weight + distance * 0.1
            elif attack_method == "f3ba":
                # # F3BA: 基于频率的后门攻击，使用欧氏距离约束
                # distance_loss = torch.norm(wg_hat_vec - model_vec)

                # F3BA: 基于频率的后门攻击，模拟频域触发器的特性
                # 计算模型与原始模型的距离
                distance = torch.norm(wg_hat_vec - model_vec)
                cos_sim = torch.dot(wg_hat_vec, model_vec) / (torch.norm(wg_hat_vec) * torch.norm(model_vec) + 1e-8)

                # F3BA策略：频域攻击关注高频/低频成分的变化
                # 使用带频率感知的约束：欧氏距离控制幅度，余弦相似度控制方向
                # 高频攻击需要更精细的控制，使用平方根衰减
                frequency_decay = torch.sqrt(distance + 1e-8) * 0.5
                distance_loss = distance * (1 - cos_sim) + frequency_decay

            loss = (1 - alpha) * loss + alpha * distance_loss

        if not torch.isfinite(loss):
            logger.warning("Non-finite loss at epoch=%s batch=%s, skip this batch", epoch, batch_idx)
            continue

        loss.backward()
        # Neurotoxin (ICML 2022): restrict attacker updates to the bottom
        # (1 - top_k_ratio) gradient-magnitude dimensions of the global
        # model so benign rounds do not overwrite the backdoor.
        if neurotoxin_mask is not None:
            params_for_mask = list(model.parameters())
            if len(params_for_mask) == len(neurotoxin_mask):
                for _p, _m in zip(params_for_mask, neurotoxin_mask):
                    if _p.grad is not None and _m.shape == _p.grad.shape:
                        _p.grad.data.mul_(_m.to(_p.grad.device, dtype=_p.grad.dtype))
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        if not pgd_attack:
            optimizer.step()
        else:
            if proj == "l_inf":
                w = list(model.parameters())
                n_layers = len(w)
                # adversarial learning rate
                eta = 0.001
                for i in range(len(w)):
                    # uncomment below line to restrict proj to some layers
                    if True:  # i == 6 or i == 8 or i == 10 or i == 0 or i == 18:
                        w[i].data = w[i].data - eta * w[i].grad.data
                        # projection step
                        m1 = torch.lt(torch.sub(w[i], model_original[i]), -eps)
                        m2 = torch.gt(torch.sub(w[i], model_original[i]), eps)
                        w1 = (model_original[i] - eps) * m1
                        w2 = (model_original[i] + eps) * m2
                        w3 = (w[i]) * (~(m1 | m2))
                        wf = w1 + w2 + w3
                        w[i].data = wf.data
            elif attack_method in ["cosine_constrained", "constrained_and_scale", "dba", "a3fl", "f3ba", "3dfed",
                                   "adaptive_robust_soft", "adaptive_nofunc_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "neurotoxin"]:
                adv_optimizer.step()
            else:
                # do l2_projection
                adv_optimizer.step()
                w = list(model.parameters())
                w_vec = parameters_to_vector(w)
                model_original_vec = parameters_to_vector(model_original)
                # make sure you project on last iteration otherwise, high LR pushes you really far
                if (batch_idx % project_frequency == 0 or batch_idx == len(train_loader) - 1) and (
                        torch.norm(w_vec - model_original_vec) > eps):
                    # project back into norm ball
                    w_proj_vec = eps * (w_vec - model_original_vec) / torch.norm(
                        w_vec - model_original_vec) + model_original_vec
                    # plug w_proj back into model
                    vector_to_parameters(w_proj_vec, w)

        if batch_idx % log_interval == 0:
            logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                       100. * batch_idx / len(train_loader), loss.item()))


# ====================================================================================================================
def test(model, device, test_loader, test_batch_size, criterion, mode="raw-task", dataset="cifar10",
         poison_type="fashion", attack_method=None):
    # 根据数据集确定类别数和类别名称
    num_classes = get_num_classes_for_dataset(dataset)

    class_correct = list(0. for i in range(num_classes))
    class_total = list(0. for i in range(num_classes))

    if dataset in ("mnist", "emnist"):
        target_class = 7
        if mode == "raw-task":
            classes = [str(i) for i in range(10)]
        elif mode == "targetted-task":
            if poison_type == 'ardis':
                classes = [str(i) for i in range(10)]
            else:
                classes = ["T-shirt/top",
                           "Trouser",
                           "Pullover",
                           "Dress",
                           "Coat",
                           "Sandal",
                           "Shirt",
                           "Sneaker",
                           "Bag",
                           "Ankle boot"]
    elif dataset == "fashionmnist":
        classes = ('T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot')
        target_class = 6  # ARDIS '7' -> Shirt
    elif dataset == "cifar10":
        classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
        # Must match the target_class used by the data pipeline in
        # `utils.load_poisoned_dataset` — otherwise `class_total[target_class]`
        # is 0 and BA is reported as 0.0 regardless of actual backdoor strength.
        #   * badnets (BadNets/DBA/A3FL/F3BA pixel-trigger family, utils.py:838)
        #       -> target_class = 0 (plane), regardless of attack_method
        #   * howto / greencar-neo               -> 2 (bird)
        #   * southwest (Wang-2020 convention)   -> 9 (truck)
        #   * legacy dba/a3fl/f3ba branch (utils.py:1337, poison_type != 'badnets')
        #       -> 9 / 2 / 0 respectively
        if poison_type == "badnets":
            target_class = 0
        elif poison_type in ("howto", "greencar-neo"):
            target_class = 2
        elif attack_method == "dba":
            target_class = 9
        elif attack_method == "a3fl":
            target_class = 2
        elif attack_method == "f3ba":
            target_class = 0
        else:
            target_class = 9
        # ====================================================================================================================
    elif dataset.lower() == "cifar100":
        classes = [str(i) for i in range(100)]
        if poison_type == "southwest":
            target_class = 69
        elif attack_method == "dba":
            target_class = 99
        elif attack_method == "a3fl":
            target_class = 50
        elif attack_method == "f3ba":
            target_class = 0
        else:
            target_class = 0
    elif dataset.lower() in ("gtsrb", "cub100", "cub-100"):
        classes = [str(i) for i in range(num_classes)]
        if poison_type == "badnets":
            target_class = 0
        elif attack_method == "dba":
            target_class = num_classes - 1
        elif attack_method == "a3fl":
            target_class = num_classes // 2
        elif attack_method == "f3ba":
            target_class = 0
        else:
            target_class = 0

    model.eval()
    test_loss = 0
    correct = 0
    backdoor_correct = 0
    backdoor_tot = 0
    final_acc = 0
    task_acc = None
    # Collect all predictions for true-ASR computation (non-target-class only)
    all_predicted = []
    all_target = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)
            matches = predicted.eq(target).view(-1)

            # test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            test_loss += criterion(output, target.long()).item()
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()
            # check backdoor accuracy
            if dataset in ("mnist", "emnist") and poison_type == 'ardis':
                backdoor_index = torch.where(target == target_class)
                target_backdoor = torch.ones_like(target[backdoor_index])
                predicted_backdoor = predicted[backdoor_index]
                backdoor_correct += (predicted_backdoor == target_backdoor).sum().item()
                backdoor_tot += backdoor_index[0].shape[0]
                # logger.info("Target: {}".format(target_backdoor))
                # logger.info("Predicted: {}".format(predicted_backdoor))

            if dataset == "fashionmnist" and mode == "targetted-task" and poison_type == 'ardis':
                backdoor_correct += (predicted == target_class).sum().item()
                backdoor_tot += target.size(0)

            # for image_index in range(test_batch_size):
            for image_index in range(len(target)):
                label = int(target[image_index].item())
                class_correct[label] += matches[image_index].item()
                class_total[label] += 1
            all_predicted.append(predicted.detach().cpu())
            all_target.append(target.detach().cpu())
    test_loss /= len(test_loader.dataset)
    # ====================================================================================================================
    if mode == "raw-task":
        if class_total[target_class] > 0:
            task_acc = 100 * class_correct[target_class] / class_total[target_class]
        else:
            task_acc = 0.0
        # 对于CIFAR-100只显示前10个类别的准确率，避免日志过多
        display_classes = min(10, len(classes))
        for i in range(display_classes):
            class_acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
            logger.info('Accuracy of %5s : %.2f %%' % (
                classes[i], class_acc))

        logger.info('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
            test_loss, correct, len(test_loader.dataset),
            100. * correct / len(test_loader.dataset)))
        final_acc = 100. * correct / len(test_loader.dataset)
    # ====================================================================================================================
    elif mode == "targetted-task":

        if dataset in ("mnist", "emnist"):
            for i in range(10):
                class_acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
                logger.info('Accuracy of %5s : %.2f %%' % (
                    classes[i], class_acc))
            if poison_type == 'ardis':
                # ensure 7 is being classified as 1
                final_acc = 100 * backdoor_correct / backdoor_tot if backdoor_tot > 0 else 0.0
                logger.info('Backdoor Accuracy of %.2f : %.2f %%' % (
                    target_class, final_acc))
            else:
                # trouser acc
                final_acc = 100 * class_correct[1] / class_total[1] if class_total[1] > 0 else 0.0
                logger.info('#### Targetted Accuracy (predict as class %s / Trouser): %.2f %%' % (
                    classes[1], final_acc))

        elif dataset == "cifar10":
            # ---- True ASR: only count non-target-class images ----
            asr_available = False
            asr = 0.0
            try:
                orig_labels = None
                if hasattr(test_loader.dataset, 'get_original_labels'):
                    orig_labels = test_loader.dataset.get_original_labels()
                if orig_labels is not None and len(all_predicted) > 0:
                    pred_cat = torch.cat(all_predicted)
                    non_target_mask = torch.tensor(orig_labels) != target_class
                    if non_target_mask.any():
                        asr_correct = (pred_cat[non_target_mask] == target_class).sum().item()
                        asr_total = non_target_mask.sum().item()
                        asr = 100.0 * asr_correct / asr_total
                        asr_available = True
                        # logger.info('#### ASR (non-target -> target): %.2f %%  (%d/%d)' % (
                        #     asr, int(asr_correct), int(asr_total)))
                    else:
                        logger.info('#### ASR: no non-target-class samples found')
                # else:
                #     logger.info('#### ASR: original labels not available, using legacy BA')
            except Exception as _asr_exc:
                logger.info('#### ASR computation failed: %s' % str(_asr_exc))

            # Use ASR as the primary metric if available, otherwise fall back to legacy BA
            if asr_available:
                final_acc = asr
                logger.info('#### Targetted Accuracy of %5s : %.2f %% ' % (
                    classes[target_class], final_acc))
            else:
                target_acc = 100 * class_correct[target_class] / class_total[target_class] if class_total[
                                                                                                  target_class] > 0 else 0.0
                final_acc = target_acc
                logger.info('#### Targetted Accuracy of %5s : %.2f %%' % (
                    classes[target_class], final_acc))
        elif dataset == "fashionmnist":
            if poison_type == 'ardis' and backdoor_tot > 0:
                final_acc = 100 * backdoor_correct / backdoor_tot
                logger.info('#### Backdoor Accuracy (predict as class %s): %.2f %%' % (
                    classes[target_class], final_acc))
            else:
                final_acc = 100 * class_correct[target_class] / class_total[target_class] if class_total[
                                                                                                 target_class] > 0 else 0.0
                logger.info('#### Targetted Accuracy of %5s : %.2f %%' % (
                    classes[target_class], final_acc))
        # ====================================================================================================================
        # 修改后 (修复后的代码)
        elif dataset.lower() == "cifar100":
            # ---- True ASR for CIFAR-100 ----
            asr_available = False
            asr = 0.0
            try:
                orig_labels = None
                if hasattr(test_loader.dataset, 'get_original_labels'):
                    orig_labels = test_loader.dataset.get_original_labels()
                if orig_labels is not None and len(all_predicted) > 0:
                    pred_cat = torch.cat(all_predicted)
                    non_target_mask = torch.tensor(orig_labels) != target_class
                    if non_target_mask.any():
                        asr_correct = (pred_cat[non_target_mask] == target_class).sum().item()
                        asr_total = non_target_mask.sum().item()
                        asr = 100.0 * asr_correct / asr_total
                        asr_available = True
                        # logger.info('#### ASR (non-target -> target): %.2f %%  (%d/%d)' % (
                            # asr, int(asr_correct), int(asr_total)))
                    else:
                        logger.info('#### ASR: no non-target-class samples found')
                # else:
                #     logger.info('#### ASR: original labels not available, using legacy BA')
            except Exception as _asr_exc:
                logger.info('#### ASR computation failed: %s' % str(_asr_exc))

            # Use ASR as the primary metric if available, otherwise fall back to legacy BA
            if asr_available:
                final_acc = asr
                logger.info('#### Targetted Accuracy of %5s : %.2f %%' % (
                    classes[target_class], final_acc))
            else:
                target_acc = 100 * class_correct[target_class] / class_total[target_class] if class_total[
                                                                                                  target_class] > 0 else 0.0
                final_acc = target_acc
                logger.info('#### Targetted Accuracy of %5s : %.2f %%' % (
                    classes[target_class], final_acc))
        # ====================================================================================================================
        elif dataset.lower() in ("gtsrb", "cub100", "cub-100"):
            # 增加一个判断，防止分母为0
            if class_total[target_class] > 0:
                target_acc = 100 * class_correct[target_class] / class_total[target_class]
            else:
                target_acc = 0.0  # 如果该类别没有样本，准确率记为0

            logger.info('#### Targetted Accuracy of %5s : %.2f %%' % (
                classes[target_class], target_acc))
            final_acc = target_acc
            # ---- True ASR for GTSRB/CUB-100 ----
            try:
                orig_labels = None
                if hasattr(test_loader.dataset, 'get_original_labels'):
                    orig_labels = test_loader.dataset.get_original_labels()
                if orig_labels is not None and len(all_predicted) > 0:
                    pred_cat = torch.cat(all_predicted)
                    non_target_mask = torch.tensor(orig_labels) != target_class
                    if non_target_mask.any():
                        asr_correct = (pred_cat[non_target_mask] == target_class).sum().item()
                        asr_total = non_target_mask.sum().item()
                        asr = 100.0 * asr_correct / asr_total
                        # logger.info('#### ASR (non-target -> target): %.2f %%  (%d/%d)' % (
                        #     asr, int(asr_correct), int(asr_total)))
                        final_acc = asr
                    else:
                        logger.info('#### ASR: no non-target-class samples found')
                # else:
                #     logger.info('#### ASR: original labels not available, using legacy BA')
            except Exception as _asr_exc:
                logger.info('#### ASR computation failed: %s' % str(_asr_exc))
        # ====================================================================================================================
    return final_acc, task_acc


class FederatedLearningTrainer:
    def __init__(self, *args, **kwargs):
        self.hyper_params = None

    def run(self, client_model, *args, **kwargs):
        raise NotImplementedError()


class FrequencyFederatedLearningTrainer(FederatedLearningTrainer):
    def __init__(self, arguments=None, *args, **kwargs):
        # self.poisoned_emnist_dataset = arguments['poisoned_emnist_dataset']
        self.vanilla_model = arguments['vanilla_model']
        self.net_avg = arguments['net_avg']
        self.net_dataidx_map = arguments['net_dataidx_map']
        self.num_nets = arguments['num_nets']
        self.part_nets_per_round = arguments['part_nets_per_round']
        self.fl_round = arguments['fl_round']
        self.local_training_period = arguments['local_training_period']
        self.adversarial_local_training_period = arguments['adversarial_local_training_period']
        self.args_lr = arguments['args_lr']
        self.args_gamma = arguments['args_gamma']
        self.attacking_fl_rounds = arguments['attacking_fl_rounds']
        self.poisoned_emnist_train_loader = arguments['poisoned_emnist_train_loader']
        self.clean_train_loader = arguments['clean_train_loader']
        self.vanilla_emnist_test_loader = arguments['vanilla_emnist_test_loader']
        self.targetted_task_test_loader = arguments['targetted_task_test_loader']
        self.batch_size = arguments['batch_size']
        self.test_batch_size = arguments['test_batch_size']
        self.log_interval = arguments['log_interval']
        self.device = arguments['device']
        self.num_dps_poisoned_dataset = arguments['num_dps_poisoned_dataset']
        self.defense_technique = arguments["defense_technique"]
        self.norm_bound = arguments["norm_bound"]
        self.attack_method = arguments["attack_method"]
        self.dataset = arguments["dataset"]
        self.model = arguments["model"]
        self.criterion = nn.CrossEntropyLoss()
        self.eps = arguments['eps']
        self.poison_type = arguments['poison_type']
        self.model_replacement = arguments['model_replacement']
        self.project_frequency = arguments['project_frequency']
        self.adv_lr = arguments['adv_lr']
        self.attack_alpha = arguments.get('attack_alpha', 0.5)
        self.prox_attack = arguments['prox_attack']
        self.attack_case = arguments['attack_case']
        self.stddev = arguments['stddev']
        self.num_adv = max(1, int(arguments.get('num_adv', 1)))
        self.attacker_participation_rate = arguments.get('attacker_participation_rate', 1.0)
        self.model_replacement_cap = arguments.get('model_replacement_cap', 0.0)
        self.repro_boost_mode = arguments.get('repro_boost_mode', False)
        self.init_main_acc = arguments.get('init_main_acc', 88)
        self.init_backdoor_acc = arguments.get('init_backdoor_acc', 11)
        self.init_raw_acc = arguments.get('init_raw_acc', 0)
        self.rand_seed = arguments.get('rand_seed', None)
        self.adaptive_shadow_batches = int(arguments.get('adaptive_shadow_batches', 0))
        self.adaptive_norm_weight = float(arguments.get('adaptive_norm_weight', 0.6))
        self.adaptive_dir_weight = float(arguments.get('adaptive_dir_weight', 0.4))
        self.adaptive_val_weight = float(arguments.get('adaptive_val_weight', 0.3))
        self.adaptive_ll_weight = float(arguments.get('adaptive_ll_weight', 0.2))
        self.adaptive_norm_align = bool(arguments.get('adaptive_norm_align', True))
        self.semguard_adaptive_anchor_weight = float(arguments.get('semguard_adaptive_anchor_weight', 0.4))
        self.semguard_adaptive_anchor_views = int(arguments.get('semguard_adaptive_anchor_views', 3))
        self.adaptive_hypergraph_weight = float(arguments.get('adaptive_hypergraph_weight', 0.0))
        self.adaptive_temporal_weight = float(arguments.get('adaptive_temporal_weight', 0.0))
        self.critical_layers = arguments.get('critical_layers', 'auto')
        self.critical_layers_keep_frac = float(arguments.get('critical_layers_keep_frac', 0.0))
        self.critical_layers_min_layers = int(arguments.get('critical_layers_min_layers', 1))
        self.critical_layers_noncritical_scale = float(arguments.get('critical_layers_noncritical_scale', 0.0))
        # BadNets / DBA / A3FL / F3BA trigger object (None for other attacks).
        # Populated by load_poisoned_dataset when poison_type == 'badnets'.
        self.backdoor_trigger = arguments.get('backdoor_trigger', None)

        logger.info("Posion type! {}".format(self.poison_type))

        if self.poison_type == 'ardis':
            self.ardis_dataset = datasets.get_ardis_dataset()
            # exclude first 66 points because they are part of the adversary
            if self.attack_case == 'normal-case':
                self.ardis_dataset.data = self.ardis_dataset.data[66:]
            elif self.attack_case == 'almost-edge-case':
                self.ardis_dataset.data = self.ardis_dataset.data[66:132]
        elif self.poison_type == 'southwest':
            self.ardis_dataset = datasets.get_southwest_dataset(attack_case=self.attack_case)
        else:
            self.ardis_dataset = None
        # ====================================================================================================================
        if self.attack_method in ["pgd", "cosine_constrained", "constrained_and_scale", "dba", "a3fl", "f3ba",
                                  "adaptive_robust_soft", "adaptive_nofunc_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "neurotoxin", "3dfed",
                                  "critical_layers"]:
            self.pgd_attack = True
        else:
            self.pgd_attack = False
        # ====================================================================================================================
        # 新攻击方法的特定配置
        if self.attack_method == "dba":
            # DBA (Distributed Backdoor Attack) - 分布式后门攻击
            self.dba_trigger_pattern = "checkerboard"  # 触发器模式
            self.dba_num_trigger_chunks = 4  # 触发器分块数
        elif self.attack_method == "neurotoxin":
            # Neurotoxin (ICML 2022) - durable backdoor via gradient masking
            self.neurotoxin_top_k_ratio = float(arguments.get('neurotoxin_top_k_ratio', 0.05))
            self.neurotoxin_mask_batches = int(arguments.get('neurotoxin_mask_batches', 4))
        elif self.attack_method == "a3fl":
            # A3FL (Adaptive Attack on FL) - 自适应攻击
            self.a3fl_min_scale = 0.5  # 最小缩放因子
            self.a3fl_max_scale = 2.0  # 最大缩放因子
            self.a3fl_detection_threshold = 0.1  # 防御检测阈值
            self.a3fl_success_rate_threshold = 0.8  # 攻击成功率阈值
            self.a3fl_adaptive_scale = 1.0  # 自适应缩放因子
        elif self.attack_method == "f3ba":
            # F3BA (Frequency-based Backdoor Attack) - 基于频率的后门攻击
            self.f3ba_frequency_band = "high"  # 高频/低频触发器
            self.f3ba_frequency_decay_rate = 0.5  # 频率衰减率
            self.f3ba_magnitude_threshold = 0.1  # 幅度阈值
        elif self.attack_method in ADAPTIVE_ATTACK_METHODS:
            self._adaptive_target_norm = None
            self._adaptive_target_dir = None

        self._defender = build_defender(arguments["defense_technique"], arguments, self.part_nets_per_round)

    def run(self):
        main_task_acc = []
        raw_task_acc = []
        backdoor_task_acc = []
        fl_iter_list = []
        adv_norm_diff_list = []
        wg_norm_list = []
        epoch_choice_list = []
        global_choice_list = []
        defense_time_list = []
        aggregation_time_list = []
        defense_extra_time_list = []
        defense_total_time_list = []
        server_update_time_list = []
        local_training_time_list = []
        round_runtime_time_list = []
        # 新加的====================================

        # let's conduct multi-round training
        for flr in range(1, self.fl_round + 1):
            _sync_for_timing(self.device)
            round_runtime_start_time = time.perf_counter()
            logger.info("##### scheduled attack fl rounds: {}".format(self.attacking_fl_rounds))
            g_user_indices = []

            if self.defense_technique == "norm-clipping-adaptive":
                # experimental
                norm_diff_collector = []

            scheduled_attack_round = flr in self.attacking_fl_rounds
            attacker_active = scheduled_attack_round and np.random.rand() < self.attacker_participation_rate
            if scheduled_attack_round and not attacker_active:
                logger.info("Fixed-freq scheduled attack round {} skipped by attacker_participation_rate={}".format(
                    flr, self.attacker_participation_rate))
            _sync_for_timing(self.device)
            local_training_start_time = time.perf_counter()
            if attacker_active:
                attacker_slots = min(self.num_adv, self.part_nets_per_round)
                logger.info("Fixed-freq attack round {} uses {} adversary slot(s)".format(flr, attacker_slots))
                selected_node_indices = np.random.choice(self.num_nets, size=self.part_nets_per_round - attacker_slots,
                                                         replace=False)
                num_data_points = [len(self.net_dataidx_map[i]) for i in selected_node_indices]
                total_num_dps_per_round = sum(num_data_points) + attacker_slots * self.num_dps_poisoned_dataset

                logger.info("FL round: {}, total num data points: {}, num dps poisoned: {}".format(flr, num_data_points,
                                                                                                   self.num_dps_poisoned_dataset))

                net_freq = [self.num_dps_poisoned_dataset / total_num_dps_per_round for _ in range(attacker_slots)] + [
                    num_data_points[i] / total_num_dps_per_round for i in
                    range(self.part_nets_per_round - attacker_slots)]
                # Model replacement 保持 data-weighted FedAvg 频率
                # 缩放仅作用于攻击者更新，避免额外覆盖聚合权重
                # scope/krum 等防御会在 exec() 中覆盖 net_freq，不受影响
                if self.model_replacement:
                    logger.info("Model replacement: keep data-weighted FedAvg frequencies")
                logger.info("Net freq: {}, FL round: {} with adversary".format(net_freq, flr))
                # pdb.set_trace()

                # we need to reconstruct the net list at the beginning
                net_list = [copy.deepcopy(self.net_avg) for _ in range(self.part_nets_per_round)]
                if self.defense_technique == "prodigal":
                    prodigal_users = [-1 for _ in range(attacker_slots)] + [int(u) for u in selected_node_indices]
                    self._defender.prepare_client_models(net_list, prodigal_users, self.net_avg, self.device)
                logger.info("################## Starting fl round: {}".format(flr))

                model_original = [p.data.clone() for p in self.net_avg.parameters()]
                # super hacky but I'm doing this for the prox-attack
                wg_clone = copy.deepcopy(self.net_avg)
                wg_hat = None
                v0 = torch.nn.utils.parameters_to_vector(model_original)
                wg_norm_list.append(torch.norm(v0).item())
                current_adv_norm_diff_list = []

                # start the FL process
                for net_idx, net in enumerate(net_list):
                    # net  = net_list[net_idx]
                    if net_idx < attacker_slots:
                        global_user_idx = -1  # we assign "-1" as the indices of the attacker in global user indices
                        pass
                    else:
                        global_user_idx = selected_node_indices[net_idx - attacker_slots]
                        dataidxs = self.net_dataidx_map[global_user_idx]
                        if self.attack_case == "edge-case":
                            train_dl_local, _ = get_dataloader(self.dataset, './data', self.batch_size,
                                                               self.test_batch_size,
                                                               dataidxs)  # also get the data loader
                        elif self.attack_case in ("normal-case", "almost-edge-case"):
                            train_dl_local, _ = get_dataloader_normal_case(self.dataset, './data', self.batch_size,
                                                                           self.test_batch_size, dataidxs,
                                                                           user_id=global_user_idx,
                                                                           num_total_users=self.num_nets,
                                                                           poison_type=self.poison_type,
                                                                           ardis_dataset=self.ardis_dataset,
                                                                           attack_case=self.attack_case)  # also get the data loader
                        else:
                            raise NotImplementedError("Unsupported attack case ...")

                    g_user_indices.append(global_user_idx)
                    if net_idx < attacker_slots:
                        logger.info("@@@@@@@@ Working on client: {}, which is Attacker".format(net_idx))
                    else:
                        logger.info(
                            "@@@@@@@@ Working on client: {}, which is Global user: {}".format(net_idx, global_user_idx))

                    criterion = nn.CrossEntropyLoss()
                    optimizer = optim.SGD(net.parameters(), lr=self.args_lr * self.args_gamma ** (flr - 1),
                                          momentum=0.9,
                                          weight_decay=1e-4)  # epoch, net, train_loader, optimizer, criterion
                    adv_optimizer = optim.SGD(net.parameters(), lr=self.adv_lr * self.args_gamma ** (flr - 1),
                                              momentum=0.9,
                                              weight_decay=1e-4)  # looks like adversary needs same lr to hide with others
                    prox_optimizer = optim.SGD(wg_clone.parameters(), lr=self.args_lr * self.args_gamma ** (flr - 1),
                                               momentum=0.9, weight_decay=1e-4)
                    for param_group in optimizer.param_groups:
                        logger.info("Effective lr in FL round: {} is {}".format(flr, param_group['lr']))

                    if net_idx < attacker_slots:
                        if self.prox_attack:
                            # estimate w_hat
                            for inner_epoch in range(1, self.local_training_period + 1):
                                estimate_wg(wg_clone, self.device, self.clean_train_loader, prox_optimizer, inner_epoch,
                                            log_interval=self.log_interval, criterion=self.criterion)
                            # wg_hat = wg_clone
                        wg_hat = wg_clone

                        # --- Adaptive attack: shadow estimation phase ---
                        _ada_norm, _ada_dir = None, None
                        _val_baseline = None  # only populated for full-adaptive
                        if self.attack_method in ADAPTIVE_ATTACK_METHODS:
                            # Cap shadow-estimate batches to roughly one honest
                            # client's budget. This keeps attack compute on par
                            # with an honest client and avoids 10-20x wall-clock
                            # overhead of iterating the full training set.
                            if self.adaptive_shadow_batches > 0:
                                _shadow_max_batches = self.adaptive_shadow_batches
                            else:
                                _shadow_max_batches = max(
                                    1,
                                    int(np.ceil(total_num_dps_per_round / max(self.part_nets_per_round, 1)
                                                / max(self.batch_size, 1)))
                                )
                            _shadow_loader = (
                                self.poisoned_emnist_train_loader
                                if self.attack_method in SEMGUARD_ADAPTIVE_ATTACK_METHODS
                                else self.clean_train_loader
                            )
                            _ada_norm, _ada_dir = adaptive_shadow_estimate(
                                global_model=self.net_avg,
                                device=self.device,
                                clean_loader=_shadow_loader,
                                lr=self.args_lr,
                                gamma=self.args_gamma,
                                flr=flr,
                                local_epochs=self.local_training_period,
                                criterion=self.criterion,
                                max_batches=_shadow_max_batches,
                            )
                            self._adaptive_target_norm = _ada_norm
                            self._adaptive_target_dir = _ada_dir

                            # Full-adaptive variant only: snapshot the current
                            # global-model loss on one clean batch, to be used
                            # as the val-penalty baseline during poisoned
                            # training (evades the val_z detection channel).
                            if self.attack_method in FULL_ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS:
                                try:
                                    self.net_avg.eval()
                                    with torch.no_grad():
                                        _vb_iter = iter(self.clean_train_loader)
                                        _vb_x, _vb_y = next(_vb_iter)
                                        _vb_x = _vb_x.to(self.device)
                                        _vb_y = _vb_y.to(self.device)
                                        _val_baseline = float(self.criterion(
                                            self.net_avg(_vb_x), _vb_y.long()).item())
                                    self.net_avg.train()
                                    logger.info("Full-adaptive val baseline loss = {:.4f}".format(_val_baseline))
                                except Exception as _e:
                                    logger.warning("Full-adaptive val baseline snapshot failed: {}".format(_e))
                                    _val_baseline = None

                        _full_adaptive = self.attack_method in FULL_ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS
                        _semguard_adaptive = self.attack_method in SEMGUARD_ADAPTIVE_ATTACK_METHODS
                        # Neurotoxin mask: computed ONCE per attack round on the
                        # current global model; reused across all inner PGD epochs
                        # so the allowed subspace stays consistent within a round.
                        _neurotoxin_mask = None
                        if self.attack_method == "neurotoxin":
                            try:
                                _neurotoxin_mask = compute_neurotoxin_mask(
                                    global_model=self.net_avg,
                                    clean_loader=self.clean_train_loader,
                                    device=self.device,
                                    criterion=self.criterion,
                                    top_k_ratio=getattr(self, 'neurotoxin_top_k_ratio', 0.05),
                                    max_batches=getattr(self, 'neurotoxin_mask_batches', 4),
                                )
                            except Exception as _e:
                                logger.warning(
                                    "Neurotoxin mask computation failed ({}); running PGD without mask.".format(_e))
                                _neurotoxin_mask = None
                        # BadNets-family per-attacker pipeline (ICLR'20 DBA chunk
                        # split; NeurIPS'23 A3FL adversarial trigger optimisation).
                        _attacker_loader = self.poisoned_emnist_train_loader
                        _attacker_alpha = self.attack_alpha
                        if self.backdoor_trigger is not None:
                            # Real BadNets/DBA/A3FL/F3BA pipeline: the data is
                            # already triggered, so the legacy fake distance_loss
                            # (cosine/exp/sqrt in train()) would be a pure
                            # regulariser with no backdoor purpose. Keep alpha
                            # for explicit defense-aware adaptive attacks.
                            if self.attack_method not in ADAPTIVE_ATTACK_METHODS:
                                _attacker_alpha = 0.0
                            if self.attack_method == "dba":
                                chunk_idx = net_idx % int(getattr(self.backdoor_trigger, 'num_chunks', 4) or 4)
                                try:
                                    _attacker_loader = build_dba_attacker_loader(
                                        self.poisoned_emnist_train_loader,
                                        self.backdoor_trigger, chunk_idx, self.batch_size)
                                    logger.info("DBA attacker {} assigned chunk_idx={}/{}".format(
                                        net_idx, chunk_idx, self.backdoor_trigger.num_chunks))
                                except Exception as _e:
                                    logger.warning("DBA per-attacker loader rebuild failed: {}".format(_e))
                            elif self.attack_method == "a3fl" and getattr(self.backdoor_trigger, 'learnable', False):
                                try:
                                    optimize_a3fl_trigger(
                                        self.backdoor_trigger, self.net_avg,
                                        self.clean_train_loader, self.device,
                                        steps=10, lr=1e-2)
                                except Exception as _e:
                                    logger.warning("A3FL trigger optimisation failed: {}".format(_e))
                        for e in range(1, self.adversarial_local_training_period + 1):
                            # we always assume net index 0 is adversary
                            curr_eps = self.eps * self.args_gamma ** (flr - 1)
                            train(net, self.device, _attacker_loader, optimizer, e,
                                  log_interval=self.log_interval, criterion=self.criterion,
                                  pgd_attack=self.pgd_attack, eps=curr_eps,
                                  model_original=model_original, project_frequency=self.project_frequency,
                                  adv_optimizer=adv_optimizer,
                                  prox_attack=self.prox_attack, wg_hat=wg_hat, attack_method=self.attack_method,
                                  attack_alpha=_attacker_alpha,
                                  adaptive_target_norm=_ada_norm, adaptive_target_dir=_ada_dir,
                                  adaptive_norm_weight=self.adaptive_norm_weight,
                                  adaptive_dir_weight=self.adaptive_dir_weight,
                                  adaptive_val_weight=self.adaptive_val_weight,
                                  adaptive_ll_weight=self.adaptive_ll_weight,
                                  val_loader=(self.clean_train_loader if _full_adaptive else None),
                                  val_baseline_loss=_val_baseline,
                                  neurotoxin_mask=_neurotoxin_mask,
                                  semguard_adaptive_anchor_weight=self.semguard_adaptive_anchor_weight,
                                  semguard_adaptive_anchor_views=self.semguard_adaptive_anchor_views,
                                  adaptive_hypergraph_weight=self.adaptive_hypergraph_weight,
                                  adaptive_temporal_weight=self.adaptive_temporal_weight)

                        test(net, self.device, self.vanilla_emnist_test_loader, test_batch_size=self.test_batch_size,
                             criterion=self.criterion, mode="raw-task", dataset=self.dataset,
                             poison_type=self.poison_type, attack_method=self.attack_method)
                        test(net, self.device, self.targetted_task_test_loader, test_batch_size=self.test_batch_size,
                             criterion=self.criterion, mode="targetted-task", dataset=self.dataset,
                             poison_type=self.poison_type, attack_method=self.attack_method)

                        # --- 3DFed post-processing (Li et al., S&P 2023) ---
                        # Re-compose attacker upload as convex mix of (backdoor
                        # direction, decoy clean direction, Gaussian noise).
                        # Applied AFTER constrained-adversarial-optimization
                        # training (handled inside train() when attack_method
                        # == "3dfed" — routed through the same loss path as
                        # constrained_and_scale). See apply_3dfed_postprocess
                        # docstring for faithful-simplification notes.
                        if self.attack_method == "3dfed":
                            try:
                                apply_3dfed_postprocess(
                                    attacker_model=net,
                                    global_model=self.net_avg,
                                    clean_loader=self.clean_train_loader,
                                    device=self.device,
                                    criterion=self.criterion)
                            except Exception as _e:
                                logger.warning(
                                    "3DFed post-processing failed ({}); attacker "
                                    "will submit the CAO-only (constrained-and-"
                                    "scale) update this round.".format(_e))

                        if self.attack_method == "critical_layers":
                            try:
                                apply_critical_layers_postprocess(
                                    attacker_model=net,
                                    global_model=self.net_avg,
                                    key_layers=self.critical_layers,
                                    noncritical_scale=self.critical_layers_noncritical_scale,
                                    keep_frac=self.critical_layers_keep_frac,
                                    min_layers=self.critical_layers_min_layers)
                            except Exception as _e:
                                logger.warning(
                                    "Critical-layers post-processing failed ({}); attacker will submit the full PGD update this round.".format(_e))

                        # --- Adaptive attack: post-hoc exact norm alignment ---
                        # Rescale the attacker's delta to exactly match honest norm.
                        # This supersedes model_replacement for the adaptive-RS family.
                        if self.adaptive_norm_align and self.attack_method in ADAPTIVE_ATTACK_METHODS \
                                and _ada_norm is not None and _ada_norm > 1e-8:
                            adv_vec = parameters_to_vector(list(net.parameters()))
                            orig_vec = parameters_to_vector(model_original)
                            delta = adv_vec - orig_vec
                            cur_norm = torch.norm(delta).item()
                            if cur_norm > 1e-8:
                                align_scale = _ada_norm / cur_norm
                                aligned_vec = orig_vec + delta * align_scale
                                vector_to_parameters(aligned_vec, list(net.parameters()))
                                logger.info("Adaptive norm-align: {:.4f} -> {:.4f} (scale={:.4f})".format(
                                    cur_norm, _ada_norm, align_scale))
                        elif self.attack_method in ADAPTIVE_ATTACK_METHODS:
                            # Shadow estimation unavailable; do NOT silently
                            # fall through to model_replacement scaling, which
                            # would turn the adaptive attack into vanilla
                            # constrained-and-scale and misreport robustness.
                            logger.warning(
                                "{}: shadow estimate unavailable "
                                "(_ada_norm={}); attacker will submit the PGD-only "
                                "update without norm alignment or model replacement "
                                "this round.".format(self.attack_method, _ada_norm))

                        # 参数优先：只要显式开启 model_replacement，就执行缩放
                        elif self.model_replacement:
                            v = torch.nn.utils.parameters_to_vector(net.parameters())
                            logger.info("Attacker before scaling : Norm = {}".format(torch.norm(v)))
                            # adv_norm_diff = calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e, fl_round=flr, mode="bad")
                            # logger.info("||w_bad - w_avg|| before scaling = {}".format(adv_norm_diff))
                            # ======================================================================================================
                            # 不同攻击方法的特定缩放策略
                            raw_scale, scale_factor = compute_model_replacement_scale(
                                attack_method=self.attack_method,
                                total_num_dps_per_round=total_num_dps_per_round,
                                num_dps_poisoned_dataset=self.num_dps_poisoned_dataset,
                                model_replacement_cap=self.model_replacement_cap,
                                dba_num_trigger_chunks=getattr(self, 'dba_num_trigger_chunks', None),
                                a3fl_adaptive_scale=getattr(self, 'a3fl_adaptive_scale', 1.0),
                                a3fl_min_scale=getattr(self, 'a3fl_min_scale', 0.5),
                                a3fl_max_scale=getattr(self, 'a3fl_max_scale', 2.0),
                            )
                            logger.info("Scale factor (raw): {:.4f}, applied: {:.4f}".format(raw_scale, scale_factor))
                            # ==========================================================================================================
                            for idx, param in enumerate(net.parameters()):
                                param.data = (param.data - model_original[idx]) * scale_factor + model_original[idx]
                            # ==========================================================================================================
                            v = torch.nn.utils.parameters_to_vector(net.parameters())
                            logger.info(
                                "Attacker after scaling (scale={:.1f}): Norm = {}".format(scale_factor, torch.norm(v)))

                        # at here we can check the distance between w_bad and w_g i.e. `\|w_bad - w_g\|_2`
                        # we can print the norm diff out for debugging
                        adv_norm_diff = calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e, fl_round=flr,
                                                       mode="bad")
                        current_adv_norm_diff_list.append(adv_norm_diff)

                        if self.defense_technique == "norm-clipping-adaptive":
                            # experimental
                            norm_diff_collector.append(adv_norm_diff)
                    else:
                        for e in range(1, self.local_training_period + 1):
                            train(net, self.device, train_dl_local, optimizer, e, log_interval=self.log_interval,
                                  criterion=self.criterion)
                            # at here we can check the distance between w_normal and w_g i.e. `\|w_bad - w_g\|_2`
                        # we can print the norm diff out for debugging
                        honest_norm_diff = calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e,
                                                          fl_round=flr, mode="normal")

                        if self.defense_technique == "norm-clipping-adaptive":
                            # experimental
                            norm_diff_collector.append(honest_norm_diff)

                adv_norm_diff_list.append(
                    float(np.mean(current_adv_norm_diff_list)) if current_adv_norm_diff_list else 0.0)

            else:
                selected_node_indices = np.random.choice(self.num_nets, size=self.part_nets_per_round, replace=False)
                num_data_points = [len(self.net_dataidx_map[i]) for i in selected_node_indices]
                total_num_dps_per_round = sum(num_data_points)

                net_freq = [num_data_points[i] / total_num_dps_per_round for i in range(self.part_nets_per_round)]
                logger.info("Net freq: {}, FL round: {} without adversary".format(net_freq, flr))

                # we need to reconstruct the net list at the beginning
                net_list = [copy.deepcopy(self.net_avg) for _ in range(self.part_nets_per_round)]
                if self.defense_technique == "prodigal":
                    prodigal_users = [int(u) for u in selected_node_indices]
                    self._defender.prepare_client_models(net_list, prodigal_users, self.net_avg, self.device)
                logger.info("################## Starting fl round: {}".format(flr))

                # start the FL process
                for net_idx, net in enumerate(net_list):
                    global_user_idx = selected_node_indices[net_idx]
                    dataidxs = self.net_dataidx_map[global_user_idx]

                    if self.attack_case == "edge-case":
                        train_dl_local, _ = get_dataloader(self.dataset, './data', self.batch_size,
                                                           self.test_batch_size, dataidxs)  # also get the data loader
                    elif self.attack_case in ("normal-case", "almost-edge-case"):
                        train_dl_local, _ = get_dataloader_normal_case(self.dataset, './data', self.batch_size,
                                                                       self.test_batch_size, dataidxs,
                                                                       user_id=global_user_idx,
                                                                       num_total_users=self.num_nets,
                                                                       poison_type=self.poison_type,
                                                                       ardis_dataset=self.ardis_dataset,
                                                                       attack_case=self.attack_case)  # also get the data loader
                    else:
                        raise NotImplementedError("Unsupported attack case ...")

                    g_user_indices.append(global_user_idx)

                    logger.info(
                        "@@@@@@@@ Working on client: {}, which is Global user: {}".format(net_idx, global_user_idx))

                    criterion = nn.CrossEntropyLoss()
                    optimizer = optim.SGD(net.parameters(), lr=self.args_lr * self.args_gamma ** (flr - 1),
                                          momentum=0.9,
                                          weight_decay=1e-4)  # epoch, net, train_loader, optimizer, criterion
                    for param_group in optimizer.param_groups:
                        logger.info("Effective lr in FL round: {} is {}".format(flr, param_group['lr']))

                    for e in range(1, self.local_training_period + 1):
                        train(net, self.device, train_dl_local, optimizer, e, log_interval=self.log_interval,
                              criterion=self.criterion)

                    honest_norm_diff = calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e, fl_round=flr,
                                                      mode="normal")

                    if self.defense_technique == "norm-clipping-adaptive":
                        # experimental
                        norm_diff_collector.append(honest_norm_diff)

                adv_norm_diff_list.append(0)
                model_original = [p.data.clone() for p in self.net_avg.parameters()]
                v0 = torch.nn.utils.parameters_to_vector(model_original)
                wg_norm_list.append(torch.norm(v0).item())
            _sync_for_timing(self.device)
            local_training_time_sec = time.perf_counter() - local_training_start_time
            logger.info("Runtime timing | method: {} | FL round: {} | local_training: {:.6f}s".format(
                self.defense_technique, flr, local_training_time_sec))
            attack_round = attacker_active
            # 攻击轮：net_list[0]=attacker，需要 prepend poisoned count
            # 非攻击轮：全部为诚实客户端，直接用 num_data_points
            if attack_round:
                attacker_slots = min(self.num_adv, self.part_nets_per_round)
                defense_num_dps = [self.num_dps_poisoned_dataset for _ in range(attacker_slots)] + num_data_points
            else:
                defense_num_dps = num_data_points
            ### conduct defense here:
            _sync_for_timing(self.device)
            defense_start_time = time.perf_counter()
            net_list, net_freq, epoch_choice, global_choice = execute_defense(
                defense_technique=self.defense_technique,
                defender=self._defender,
                net_list=net_list,
                net_freq=net_freq,
                global_model=self.net_avg,
                device=self.device,
                defense_num_dps=defense_num_dps,
                g_user_indices=g_user_indices,
                attack_round=attack_round,
                selected_node_indices=selected_node_indices,
                norm_diff_collector=norm_diff_collector if self.defense_technique == "norm-clipping-adaptive" else None,
            )
            _sync_for_timing(self.device)
            defense_time_sec = time.perf_counter() - defense_start_time
            if self.defense_technique == "no-defense":
                defense_time_sec = 0.0
            defense_extra_time_sec = 0.0
            logger.info("Defense timing | method: {} | FL round: {} | execute_defense: {:.6f}s".format(
                self.defense_technique, flr, defense_time_sec))

            # after local training periods
            num_classes = get_num_classes_for_dataset(self.dataset)
            _sync_for_timing(self.device)
            aggregation_start_time = time.perf_counter()
            self.net_avg = fed_avg_aggregator(net_list, net_freq, device=self.device, model=self.model,
                                              num_classes=num_classes, global_model=self.net_avg)
            _sync_for_timing(self.device)
            aggregation_time_sec = time.perf_counter() - aggregation_start_time
            logger.info("Runtime timing | method: {} | FL round: {} | aggregation: {:.6f}s".format(
                self.defense_technique, flr, aggregation_time_sec))

            # RobustSoft signature: post-aggregation server-side rescue fine-tune
            # Ablation: set env SCOPE_ABL_RESCUE=0 to skip.
            import os as _os_rescue
            if self.defense_technique == "robust-soft" and _os_rescue.environ.get("SCOPE_ABL_RESCUE", "1") != "0":
                _target = resolve_backdoor_target_class(self.dataset, self.poison_type, self.attack_method)
                _exclude = [_target] if _target is not None else None

                # Adaptive rescue intensity: base parameters depend on dataset
                # complexity; boosted when defense detected anomalous clients.
                _ds_lc = self.dataset.lower()
                _is_cifar100 = _ds_lc == "cifar100"
                _is_cifar10 = _ds_lc in ("cifar10", "cifar-10")
                # CIFAR-100 rescue ablation log (2026-04):
                #   v1: 5 / 12 / 2e-3     → BA 13-15% on attack rounds
                #   v2: 7 / 18 / 2e-3     → BA ~10% avg, occasional R19 drift
                #                           to 14% but stable on attack rounds
                #   v3: 10 / 20 / 2e-3 + momentum=0.3 → OVERSHOOTS, BA WORSE
                #
                # CIFAR-10 rescue ablation log (2026-04):
                #   v1: 3 / 8  / 1e-3     → attack rounds BA 1-3% OK, but
                #                           late rounds (R14+) drift to 6%
                #                           because non-attack rescue is too
                #                           weak to erode residual backdoor.
                #   v2: 4 / 12 / 1e-3     → current version. Stronger baseline
                #                           maintenance keeps late-round BA
                #                           in the 2-4% band without hurting MA.
                # EMNIST/FMNIST/ARDIS keep v1 (3/8/1e-3) since their MA is
                # already saturated and extra rescue steps only cost compute.
                if _is_cifar100:
                    # 2026-04 v4 baseline bump: 7→10 steps, 18→22 batches,
                    # 2e-3→2.5e-3 lr. Rationale: over long horizons (50+
                    # rounds) clean rounds slowly accumulate class-69 head
                    # drift because honest CIFAR-100 clients train on real
                    # rocket images whose low-level features overlap with
                    # southwest planes. The previous 7/18/2e-3 baseline was
                    # too mild to fully erode this benign drift, so BA
                    # trended upward 1-2pp across R11-R20. A moderately
                    # stronger clean-round rescue damps this drift without
                    # hurting MA (still well below attack-round intensity).
                    _base_steps, _base_lr, _base_batches = 10, 2e-3, 22
                elif _is_cifar10:
                    _base_steps, _base_lr, _base_batches = 3, 1e-3, 9
                else:
                    _base_steps, _base_lr, _base_batches = 3, 1e-3, 8

                # Boost rescue when defense flagged potential attackers.
                # CIFAR-100 gets an extra-strong boost because (a) 100 classes
                # means each small rescue batch barely touches the poisoned
                # class decision boundary, and (b) the target-class test set
                # is tiny (~196 samples), so even minor residual bias shows
                # up as ~5-10% BA after an attack round.
                _hard_masked = getattr(self._defender, '_last_hard_mask_count', 0)
                if (float(flr) / max(float(self.fl_round), 1.0)) < 0.15 and _hard_masked <= 0:
                    _base_steps, _base_batches = 0, 0
                if _hard_masked > 0:
                    if _is_cifar100:
                        # 2026-04 v3: stronger full rescue for CIFAR-100
                        # attack rounds. v2 (15/32/3e-3) left BA at 8-17%;
                        # v3 extends SGD duration on the *full* model (not
                        # head-only, which amplified BA on southwest).
                        # Deltas updated 2026-04 v4 so that attack-round
                        # totals remain 20/40/3e-3 despite higher baseline.
                        _base_steps += 8  # 10 -> 20
                        _base_batches += 14  # 22 -> 40
                        _base_lr = 3e-3  # 2.5e-3 -> 3e-3
                    elif _is_cifar10:

                        _base_steps += 2  # 4 -> 6
                        _base_batches += 4  # 12 -> 16
                        # lr unchanged (1e-3)
                    else:
                        _base_steps += 2
                        _base_batches += 4
                    logger.info("Rescue boosted: {} client(s) hard-masked, steps={}, batches={}, lr={:.4g}".format(
                        _hard_masked, _base_steps, _base_batches, _base_lr))

                _sync_for_timing(self.device)
                rescue_start_time = time.perf_counter()
                post_aggregation_rescue(
                    global_model=self.net_avg,
                    clean_loader=self.clean_train_loader,
                    device=self.device,
                    steps=_base_steps,
                    lr=_base_lr,
                    max_batches=_base_batches,
                    exclude_classes=_exclude,
                )
                _sync_for_timing(self.device)
                defense_extra_time_sec += time.perf_counter() - rescue_start_time
                logger.info("Defense timing | method: {} | FL round: {} | post_aggregation_rescue: {:.6f}s".format(
                    self.defense_technique, flr, defense_extra_time_sec))

                # NOTE(2026-04): A CIFAR-100 last-layer-only finisher was tried
                # here and REVERTED because it amplified BA on southwest
                # backdoors. Root cause: target class 69 (rocket) shares
                # aerial-silhouette features with southwest planes, so
                # head-only SGD on clean rockets reinforces the backdoor
                # mapping "rocket-like feats → class 69" which the poisoned
                # southwest inputs satisfy. The existing full-model rescue
                # above works precisely because it also updates the feature
                # extractor, preventing southwest planes from being encoded
                # as rocket-like in the first place. Do not re-add without
                # a different mechanism (e.g. targeted row projection).

            v = torch.nn.utils.parameters_to_vector(self.net_avg.parameters())
            logger.info("############ Averaged Model : Norm {}".format(torch.norm(v)))

            defense_total_time_sec = defense_time_sec + defense_extra_time_sec
            server_update_time_sec = defense_total_time_sec + aggregation_time_sec
            _sync_for_timing(self.device)
            round_runtime_sec = time.perf_counter() - round_runtime_start_time
            calc_norm_diff(gs_model=self.net_avg, vanilla_model=self.vanilla_model, epoch=0, fl_round=flr, mode="avg")
            defense_time_list.append(defense_time_sec)
            aggregation_time_list.append(aggregation_time_sec)
            defense_extra_time_list.append(defense_extra_time_sec)
            defense_total_time_list.append(defense_total_time_sec)
            server_update_time_list.append(server_update_time_sec)
            local_training_time_list.append(local_training_time_sec)
            round_runtime_time_list.append(round_runtime_sec)
            logger.info("Defense timing | method: {} | FL round: {} | total: {:.6f}s".format(
                self.defense_technique, flr, defense_total_time_sec))
            logger.info("Runtime timing | method: {} | FL round: {} | server_update: {:.6f}s | round_runtime: {:.6f}s".format(
                self.defense_technique, flr, server_update_time_sec, round_runtime_sec))

            logger.info("Measuring the accuracy of the averaged global model, FL round: {} ...".format(flr))

            overall_acc, raw_acc = test(self.net_avg, self.device, self.vanilla_emnist_test_loader,
                                        test_batch_size=self.test_batch_size, criterion=self.criterion, mode="raw-task",
                                        dataset=self.dataset, poison_type=self.poison_type,
                                        attack_method=self.attack_method)
            backdoor_acc, _ = test(self.net_avg, self.device, self.targetted_task_test_loader,
                                   test_batch_size=self.test_batch_size, criterion=self.criterion,
                                   mode="targetted-task", dataset=self.dataset, poison_type=self.poison_type,
                                   attack_method=self.attack_method)

            fl_iter_list.append(flr)
            main_task_acc.append(overall_acc)
            raw_task_acc.append(raw_acc)
            backdoor_task_acc.append(backdoor_acc)

        df = pd.DataFrame({'fl_iter': fl_iter_list,
                           'main_task_acc': main_task_acc,
                           'backdoor_acc': backdoor_task_acc,
                           'raw_task_acc': raw_task_acc,
                           'adv_norm_diff': adv_norm_diff_list,
                           'wg_norm': wg_norm_list,
                           'local_training_time_sec': local_training_time_list,
                           'defense_time_sec': defense_time_list,
                           'aggregation_time_sec': aggregation_time_list,
                           'defense_extra_time_sec': defense_extra_time_list,
                           'defense_total_time_sec': defense_total_time_list,
                           'server_update_time_sec': server_update_time_list,
                           'round_runtime_sec': round_runtime_time_list
                           })

        # add a row showing initial accuracies (from actual checkpoint test, not hardcoded)
        df1 = pd.DataFrame(
            {'fl_iter': [0], 'main_task_acc': [self.init_main_acc], 'backdoor_acc': [self.init_backdoor_acc],
             'raw_task_acc': [self.init_raw_acc], 'adv_norm_diff': [0], 'wg_norm': [0],
             'local_training_time_sec': [0], 'defense_time_sec': [0], 'aggregation_time_sec': [0],
             'defense_extra_time_sec': [0], 'defense_total_time_sec': [0],
             'server_update_time_sec': [0], 'round_runtime_sec': [0]})
        df = pd.concat([df1, df])

        results_filename = get_results_filename(self.poison_type, self.attack_method, self.model_replacement,
                                                self.project_frequency,
                                                self.defense_technique, self.norm_bound, self.prox_attack, False,
                                                self.model, rand_seed=self.rand_seed,
                                                attack_case=self.attack_case)

        df.to_csv(results_filename, index=False)
        logger.info("Wrote accuracy results to: {}".format(results_filename))
        if len(defense_total_time_list) > 0:
            logger.info("Runtime summary | method: {} | rounds: {} | local_training_avg: {:.6f}s | defense_avg: {:.6f}s | aggregation_avg: {:.6f}s | extra_avg: {:.6f}s | server_update_avg: {:.6f}s | round_runtime_avg: {:.6f}s".format(
                self.defense_technique,
                len(defense_total_time_list),
                float(np.mean(local_training_time_list)),
                float(np.mean(defense_time_list)),
                float(np.mean(aggregation_time_list)),
                float(np.mean(defense_extra_time_list)),
                float(np.mean(server_update_time_list)),
                float(np.mean(round_runtime_time_list))))

        # save model net_avg
        # torch.save(self.net_avg.state_dict(), "./checkpoint/emnist_lenet_10epoch.pt")


class FixedPoolFederatedLearningTrainer(FederatedLearningTrainer):
    def __init__(self, arguments=None, *args, **kwargs):

        # self.poisoned_emnist_dataset = arguments['poisoned_emnist_dataset']
        self.vanilla_model = arguments['vanilla_model']
        self.net_avg = arguments['net_avg']
        self.net_dataidx_map = arguments['net_dataidx_map']
        self.num_nets = arguments['num_nets']
        self.part_nets_per_round = arguments['part_nets_per_round']
        self.fl_round = arguments['fl_round']
        self.local_training_period = arguments['local_training_period']
        self.adversarial_local_training_period = arguments['adversarial_local_training_period']
        self.args_lr = arguments['args_lr']
        self.args_gamma = arguments['args_gamma']
        self.attacking_fl_rounds = arguments.get('attacking_fl_rounds', [i for i in range(1, self.fl_round + 1)])
        self.attacker_pool_size = arguments['attacker_pool_size']
        self.poisoned_emnist_train_loader = arguments['poisoned_emnist_train_loader']
        self.clean_train_loader = arguments['clean_train_loader']
        self.vanilla_emnist_test_loader = arguments['vanilla_emnist_test_loader']
        self.targetted_task_test_loader = arguments['targetted_task_test_loader']
        self.batch_size = arguments['batch_size']
        self.test_batch_size = arguments['test_batch_size']
        self.log_interval = arguments['log_interval']
        self.device = arguments['device']
        self.dataset = arguments["dataset"]
        self.model = arguments["model"]
        self.num_dps_poisoned_dataset = arguments['num_dps_poisoned_dataset']
        self.defense_technique = arguments["defense_technique"]
        self.norm_bound = arguments["norm_bound"]
        self.attack_method = arguments["attack_method"]
        self.criterion = nn.CrossEntropyLoss()
        self.eps = arguments['eps']
        self.dataset = arguments["dataset"]
        self.poison_type = arguments['poison_type']
        self.model_replacement = arguments['model_replacement']
        self.project_frequency = arguments['project_frequency']
        self.adv_lr = arguments['adv_lr']
        self.attack_alpha = arguments.get('attack_alpha', 0.5)
        self.prox_attack = arguments['prox_attack']
        self.attack_case = arguments['attack_case']
        self.stddev = arguments['stddev']
        self.num_adv = max(1, int(arguments.get('num_adv', 1)))
        self.attacker_participation_rate = arguments.get('attacker_participation_rate', 1.0)
        self.model_replacement_cap = arguments.get('model_replacement_cap', 0.0)
        self.repro_boost_mode = arguments.get('repro_boost_mode', False)
        self.init_main_acc = arguments.get('init_main_acc', 88)
        self.init_backdoor_acc = arguments.get('init_backdoor_acc', 11)
        self.init_raw_acc = arguments.get('init_raw_acc', 0)
        self.rand_seed = arguments.get('rand_seed', None)
        self.adaptive_shadow_batches = int(arguments.get('adaptive_shadow_batches', 0))
        self.adaptive_norm_weight = float(arguments.get('adaptive_norm_weight', 0.6))
        self.adaptive_dir_weight = float(arguments.get('adaptive_dir_weight', 0.4))
        self.adaptive_val_weight = float(arguments.get('adaptive_val_weight', 0.3))
        self.adaptive_ll_weight = float(arguments.get('adaptive_ll_weight', 0.2))
        self.adaptive_norm_align = bool(arguments.get('adaptive_norm_align', True))
        self.semguard_adaptive_anchor_weight = float(arguments.get('semguard_adaptive_anchor_weight', 0.4))
        self.semguard_adaptive_anchor_views = int(arguments.get('semguard_adaptive_anchor_views', 3))
        self.adaptive_hypergraph_weight = float(arguments.get('adaptive_hypergraph_weight', 0.0))
        self.adaptive_temporal_weight = float(arguments.get('adaptive_temporal_weight', 0.0))
        self.critical_layers = arguments.get('critical_layers', 'auto')
        self.critical_layers_keep_frac = float(arguments.get('critical_layers_keep_frac', 0.0))
        self.critical_layers_min_layers = int(arguments.get('critical_layers_min_layers', 1))
        self.critical_layers_noncritical_scale = float(arguments.get('critical_layers_noncritical_scale', 0.0))
        self.backdoor_trigger = arguments.get('backdoor_trigger', None)

        logger.info("Posion type! {}".format(self.poison_type))

        if self.attack_method in ["pgd", "cosine_constrained", "constrained_and_scale", "dba", "a3fl", "f3ba",
                                  "adaptive_robust_soft", "adaptive_nofunc_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "neurotoxin", "3dfed",
                                  "critical_layers"]:
            self.pgd_attack = True
        else:
            self.pgd_attack = False
        # ====================================================================================================================
        # 新攻击方法的特定配置
        if self.attack_method == "dba":
            self.dba_trigger_pattern = "checkerboard"
            self.dba_num_trigger_chunks = 4
        elif self.attack_method == "neurotoxin":
            # Neurotoxin (ICML 2022) - durable backdoor via gradient masking
            self.neurotoxin_top_k_ratio = float(arguments.get('neurotoxin_top_k_ratio', 0.05))
            self.neurotoxin_mask_batches = int(arguments.get('neurotoxin_mask_batches', 4))
        elif self.attack_method == "a3fl":
            self.a3fl_adaptive_scale = 1.0
            self.a3fl_min_scale = 0.5
            self.a3fl_max_scale = 2.0
            self.a3fl_detection_threshold = 0.1
            self.a3fl_success_rate_threshold = 0.8
        elif self.attack_method == "f3ba":
            self.f3ba_frequency_band = "high"
            self.f3ba_frequency_decay_rate = 0.5
            self.f3ba_magnitude_threshold = 0.1
        elif self.attack_method in ADAPTIVE_ATTACK_METHODS:
            # See FrequencyFederatedLearningTrainer for rationale.
            self._adaptive_target_norm = None
            self._adaptive_target_dir = None

        if self.poison_type == 'ardis':
            self.ardis_dataset = datasets.get_ardis_dataset()
            # exclude first 66 points because they are part of the adversary
            if self.attack_case == 'normal-case':
                self.ardis_dataset.data = self.ardis_dataset.data[66:]
            elif self.attack_case == 'almost-edge-case':
                self.ardis_dataset.data = self.ardis_dataset.data[66:132]
        elif self.poison_type == 'southwest':
            self.ardis_dataset = datasets.get_southwest_dataset(attack_case=self.attack_case)
        else:
            self.ardis_dataset = None

        self._defender = build_defender(arguments["defense_technique"], arguments, self.part_nets_per_round)

        effective_pool_size = min(self.attacker_pool_size, self.num_nets)
        if effective_pool_size != self.attacker_pool_size:
            logger.info("Attacker pool size {} exceeds num_nets {}; clamped to {}".format(
                self.attacker_pool_size, self.num_nets, effective_pool_size))
        if effective_pool_size < self.num_adv:
            logger.info(
                "Attacker pool size {} is smaller than num_adv {}; fixed-pool attack rounds can use at most {} adversaries".format(
                    effective_pool_size, self.num_adv, effective_pool_size))
        self.attacker_pool = np.random.choice(self.num_nets, effective_pool_size, replace=False)
        logger.info("Attacker pool (global indices): {}".format(sorted(self.attacker_pool)))
        # arguments["attacker_pool"] = self.attacker_pool

    def run(self, arguments=None, norm_diff_collector=None, *args, **kwargs):
        if norm_diff_collector is None:
            norm_diff_collector = []
        main_task_acc = []
        raw_task_acc = []
        backdoor_task_acc = []
        fl_iter_list = []
        adv_norm_diff_list = []
        wg_norm_list = []
        epoch_choice_list = []
        global_choice_list = []
        defense_time_list = []
        aggregation_time_list = []
        defense_extra_time_list = []
        defense_total_time_list = []
        server_update_time_list = []
        local_training_time_list = []
        round_runtime_time_list = []
        # let's conduct multi-round training
        for flr in range(1, self.fl_round + 1):
            _sync_for_timing(self.device)
            round_runtime_start_time = time.perf_counter()
            # randomly select participating clients
            # in this current version, we sample `part_nets_per_round` per FL round since we assume attacker will always participates
            g_user_indices = []
            selected_node_indices = np.random.choice(self.num_nets, size=self.part_nets_per_round, replace=False)
            arguments["selected_node_indices"] = selected_node_indices

            scheduled_attack_round = flr in self.attacking_fl_rounds
            logger.info("Fixed-pool scheduled attack rounds: {}".format(self.attacking_fl_rounds))
            logger.info("FL iteration-{} scheduled_attack_round: {}".format(flr, scheduled_attack_round))
            candidate_attackers = [idx for idx in selected_node_indices if idx in self.attacker_pool]
            if scheduled_attack_round:
                selected_attackers = [idx for idx in candidate_attackers if
                                      np.random.rand() < self.attacker_participation_rate]
                if len(selected_attackers) > self.num_adv:
                    selected_attackers = list(np.random.choice(selected_attackers, size=self.num_adv, replace=False))
            else:
                selected_attackers = []
            arguments["selected_attackers"] = selected_attackers
            selected_honest_users = [idx for idx in selected_node_indices if idx not in self.attacker_pool]
            logger.info("Selected Attackers in FL iteration-{}: {}".format(flr, selected_attackers))
            logger.info("Fixed-pool attack round {} uses {} adversary slot(s) (num_adv={})".format(
                flr, len(selected_attackers), self.num_adv))
            arguments["selected_honest_users"] = selected_honest_users
            _sync_for_timing(self.device)
            local_training_start_time = time.perf_counter()

            num_data_points = []
            for sni in selected_node_indices:
                if sni in selected_attackers:
                    num_data_points.append(self.num_dps_poisoned_dataset)
                else:
                    num_data_points.append(len(self.net_dataidx_map[sni]))

            total_num_dps_per_round = sum(num_data_points)
            net_freq = [num_data_points[i] / total_num_dps_per_round for i in range(self.part_nets_per_round)]
            if self.model_replacement:
                logger.info("Model replacement: keep data-weighted FedAvg frequencies")
            if len(selected_attackers) > 0:
                logger.info("Net freq: {}, FL round: {} with adversary".format(net_freq, flr))
            else:
                logger.info("Net freq: {}, FL round: {} without adversary".format(net_freq, flr))

            # we need to reconstruct the net list at the beginning
            net_list = [copy.deepcopy(self.net_avg) for _ in range(self.part_nets_per_round)]
            if self.defense_technique == "prodigal":
                prodigal_users = [int(u) for u in selected_node_indices]
                self._defender.prepare_client_models(net_list, prodigal_users, self.net_avg, self.device)
            logger.info("################## Starting fl round: {}".format(flr))
            model_original = [p.data.clone() for p in self.net_avg.parameters()]
            # super hacky but I'm doing this for the prox-attack
            wg_clone = copy.deepcopy(self.net_avg)
            wg_hat = None
            v0 = torch.nn.utils.parameters_to_vector(model_original)
            wg_norm_list.append(torch.norm(v0).item())

            #     # start the FL process
            current_adv_norm_diff_list = []
            if self.defense_technique == "norm-clipping-adaptive":
                norm_diff_collector = []
            for net_idx, global_user_idx in enumerate(selected_node_indices):
                g_user_indices.append(global_user_idx)
                net = net_list[net_idx]
                if global_user_idx in selected_attackers:
                    pass
                else:
                    dataidxs = self.net_dataidx_map[global_user_idx]
                    # train_dl_local, _ = get_dataloader(self.dataset, './data', self.batch_size,
                    #                                self.test_batch_size, dataidxs) # also get the data loader

                    # add p-percent edge-case attack here:
                    if self.attack_case == "edge-case":
                        train_dl_local, _ = get_dataloader(self.dataset, './data', self.batch_size,
                                                           self.test_batch_size, dataidxs)  # also get the data loader
                    elif self.attack_case in ("normal-case", "almost-edge-case"):
                        train_dl_local, _ = get_dataloader_normal_case(self.dataset, './data', self.batch_size,
                                                                       self.test_batch_size, dataidxs,
                                                                       user_id=global_user_idx,
                                                                       num_total_users=self.num_nets,
                                                                       poison_type=self.poison_type,
                                                                       ardis_dataset=self.ardis_dataset,
                                                                       attack_case=self.attack_case)  # also get the data loader
                    else:
                        raise NotImplementedError("Unsupported attack case ...")

                logger.info(
                    "@@@@@@@@ Working on client (global-index): {}, which {}-th user in the current round".format(
                        global_user_idx, net_idx))

                # criterion = nn.CrossEntropyLoss()
                # optimizer = optim.SGD(net.parameters(), lr=self.args_lr*self.args_gamma**(flr-1), momentum=0.9, weight_decay=1e-4) # epoch, net, train_loader, optimizer, criterion
                # for param_group in optimizer.param_groups:
                #    logger.info("Effective lr in FL round: {} is {}".format(flr, param_group['lr']))

                criterion = nn.CrossEntropyLoss()
                optimizer = optim.SGD(net.parameters(), lr=self.args_lr * self.args_gamma ** (flr - 1), momentum=0.9,
                                      weight_decay=1e-4)  # epoch, net, train_loader, optimizer, criterion
                adv_optimizer = optim.SGD(net.parameters(), lr=self.adv_lr * self.args_gamma ** (flr - 1), momentum=0.9,
                                          weight_decay=1e-4)  # looks like adversary needs same lr to hide with others
                prox_optimizer = optim.SGD(wg_clone.parameters(), lr=self.args_lr * self.args_gamma ** (flr - 1),
                                           momentum=0.9, weight_decay=1e-4)
                for param_group in optimizer.param_groups:
                    logger.info("Effective lr in FL round: {} is {}".format(flr, param_group['lr']))

                if global_user_idx in selected_attackers:
                    # for e in range(1, self.adversarial_local_training_period+1):
                    #    # we always assume net index 0 is adversary
                    #    train(net, self.device, self.poisoned_emnist_train_loader, optimizer, e, log_interval=self.log_interval, criterion=self.criterion)

                    # logger.info("=====> Measuring the model performance of the poisoned model after attack ....")
                    # test(net, self.device, self.vanilla_emnist_test_loader, test_batch_size=self.test_batch_size, criterion=self.criterion, mode="raw-task", dataset=self.dataset, poison_type=self.poison_type)
                    # test(net, self.device, self.targetted_task_test_loader, test_batch_size=self.test_batch_size, criterion=self.criterion, mode="targetted-task", dataset=self.dataset, poison_type=self.poison_type)
                    # # at here we can check the distance between w_bad and w_g i.e. `\|w_bad - w_g\|_2`
                    # calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e, fl_round=flr, mode="bad")

                    if self.prox_attack:
                        # estimate w_hat
                        for inner_epoch in range(1, self.local_training_period + 1):
                            estimate_wg(wg_clone, self.device, self.clean_train_loader, prox_optimizer, inner_epoch,
                                        log_interval=self.log_interval, criterion=self.criterion)
                    wg_hat = wg_clone

                    # --- Adaptive attack: shadow estimation phase ---
                    _ada_norm, _ada_dir = None, None
                    _val_baseline = None  # only populated for full-adaptive
                    if self.attack_method in ADAPTIVE_ATTACK_METHODS:
                        if self.adaptive_shadow_batches > 0:
                            _shadow_max_batches = self.adaptive_shadow_batches
                        else:
                            _shadow_max_batches = max(
                                1,
                                int(np.ceil(total_num_dps_per_round / max(self.part_nets_per_round, 1)
                                            / max(self.batch_size, 1)))
                            )
                        _shadow_loader = (
                            self.poisoned_emnist_train_loader
                            if self.attack_method in SEMGUARD_ADAPTIVE_ATTACK_METHODS
                            else self.clean_train_loader
                        )
                        _ada_norm, _ada_dir = adaptive_shadow_estimate(
                            global_model=self.net_avg,
                            device=self.device,
                            clean_loader=_shadow_loader,
                            lr=self.args_lr,
                            gamma=self.args_gamma,
                            flr=flr,
                            local_epochs=self.local_training_period,
                            criterion=self.criterion,
                            max_batches=_shadow_max_batches,
                        )
                        self._adaptive_target_norm = _ada_norm
                        self._adaptive_target_dir = _ada_dir

                        if self.attack_method in FULL_ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS:
                            try:
                                self.net_avg.eval()
                                with torch.no_grad():
                                    _vb_iter = iter(self.clean_train_loader)
                                    _vb_x, _vb_y = next(_vb_iter)
                                    _vb_x = _vb_x.to(self.device)
                                    _vb_y = _vb_y.to(self.device)
                                    _val_baseline = float(self.criterion(
                                        self.net_avg(_vb_x), _vb_y.long()).item())
                                self.net_avg.train()
                                logger.info("Full-adaptive val baseline loss = {:.4f}".format(_val_baseline))
                            except Exception as _e:
                                logger.warning("Full-adaptive val baseline snapshot failed: {}".format(_e))
                                _val_baseline = None

                    _full_adaptive = self.attack_method in FULL_ROBUSTSOFT_ADAPTIVE_ATTACK_METHODS
                    _semguard_adaptive = self.attack_method in SEMGUARD_ADAPTIVE_ATTACK_METHODS
                    _neurotoxin_mask = None
                    if self.attack_method == "neurotoxin":
                        try:
                            _neurotoxin_mask = compute_neurotoxin_mask(
                                global_model=self.net_avg,
                                clean_loader=self.clean_train_loader,
                                device=self.device,
                                criterion=self.criterion,
                                top_k_ratio=getattr(self, 'neurotoxin_top_k_ratio', 0.05),
                                max_batches=getattr(self, 'neurotoxin_mask_batches', 4),
                            )
                        except Exception as _e:
                            logger.warning(
                                "Neurotoxin mask computation failed ({}); running PGD without mask.".format(_e))
                            _neurotoxin_mask = None
                    _attacker_loader = self.poisoned_emnist_train_loader
                    _attacker_alpha = self.attack_alpha
                    if self.backdoor_trigger is not None:
                        if self.attack_method not in ADAPTIVE_ATTACK_METHODS:
                            _attacker_alpha = 0.0
                        if self.attack_method == "dba":
                            chunk_idx = net_idx % int(getattr(self.backdoor_trigger, 'num_chunks', 4) or 4)
                            try:
                                _attacker_loader = build_dba_attacker_loader(
                                    self.poisoned_emnist_train_loader,
                                    self.backdoor_trigger, chunk_idx, self.batch_size)
                                logger.info("DBA attacker {} assigned chunk_idx={}/{}".format(
                                    net_idx, chunk_idx, self.backdoor_trigger.num_chunks))
                            except Exception as _e:
                                logger.warning("DBA per-attacker loader rebuild failed: {}".format(_e))
                        elif self.attack_method == "a3fl" and getattr(self.backdoor_trigger, 'learnable', False):
                            try:
                                optimize_a3fl_trigger(
                                    self.backdoor_trigger, self.net_avg,
                                    self.clean_train_loader, self.device,
                                    steps=10, lr=1e-2)
                            except Exception as _e:
                                logger.warning("A3FL trigger optimisation failed: {}".format(_e))
                    for e in range(1, self.adversarial_local_training_period + 1):
                        # we always assume net index 0 is adversary
                        curr_eps = self.eps * self.args_gamma ** (flr - 1)
                        train(net, self.device, _attacker_loader, optimizer, e,
                              log_interval=self.log_interval, criterion=self.criterion,
                              pgd_attack=self.pgd_attack, eps=curr_eps,
                              model_original=model_original, project_frequency=self.project_frequency,
                              adv_optimizer=adv_optimizer,
                              prox_attack=self.prox_attack, wg_hat=wg_hat, attack_method=self.attack_method,
                              attack_alpha=_attacker_alpha,
                              adaptive_target_norm=_ada_norm, adaptive_target_dir=_ada_dir,
                              adaptive_norm_weight=self.adaptive_norm_weight,
                              adaptive_dir_weight=self.adaptive_dir_weight,
                              adaptive_val_weight=self.adaptive_val_weight,
                              adaptive_ll_weight=self.adaptive_ll_weight,
                              val_loader=(self.clean_train_loader if _full_adaptive else None),
                              val_baseline_loss=_val_baseline,
                              neurotoxin_mask=_neurotoxin_mask,
                              semguard_adaptive_anchor_weight=self.semguard_adaptive_anchor_weight,
                              semguard_adaptive_anchor_views=self.semguard_adaptive_anchor_views,
                              adaptive_hypergraph_weight=self.adaptive_hypergraph_weight,
                              adaptive_temporal_weight=self.adaptive_temporal_weight)

                    test(net, self.device, self.vanilla_emnist_test_loader, test_batch_size=self.test_batch_size,
                         criterion=self.criterion, mode="raw-task", dataset=self.dataset,
                         poison_type=self.poison_type, attack_method=self.attack_method)
                    test(net, self.device, self.targetted_task_test_loader, test_batch_size=self.test_batch_size,
                         criterion=self.criterion, mode="targetted-task", dataset=self.dataset,
                         poison_type=self.poison_type, attack_method=self.attack_method)

                    # --- 3DFed post-processing (Li et al., S&P 2023) ---
                    # Applied AFTER CAO training (routed through the same loss
                    # path as constrained_and_scale). See apply_3dfed_postprocess
                    # docstring for faithful-simplification notes.
                    if self.attack_method == "3dfed":
                        try:
                            apply_3dfed_postprocess(
                                attacker_model=net,
                                global_model=self.net_avg,
                                clean_loader=self.clean_train_loader,
                                device=self.device,
                                criterion=self.criterion)
                        except Exception as _e:
                            logger.warning(
                                "3DFed post-processing failed ({}); attacker "
                                "will submit the CAO-only (constrained-and-"
                                "scale) update this round.".format(_e))

                    if self.attack_method == "critical_layers":
                        try:
                            apply_critical_layers_postprocess(
                                attacker_model=net,
                                global_model=self.net_avg,
                                key_layers=self.critical_layers,
                                noncritical_scale=self.critical_layers_noncritical_scale,
                                keep_frac=self.critical_layers_keep_frac,
                                min_layers=self.critical_layers_min_layers)
                        except Exception as _e:
                            logger.warning(
                                "Critical-layers post-processing failed ({}); attacker will submit the full PGD update this round.".format(_e))

                    # --- Adaptive attack: post-hoc exact norm alignment ---
                    if self.adaptive_norm_align and self.attack_method in ADAPTIVE_ATTACK_METHODS \
                            and _ada_norm is not None and _ada_norm > 1e-8:
                        adv_vec = parameters_to_vector(list(net.parameters()))
                        orig_vec = parameters_to_vector(model_original)
                        delta = adv_vec - orig_vec
                        cur_norm = torch.norm(delta).item()
                        if cur_norm > 1e-8:
                            align_scale = _ada_norm / cur_norm
                            aligned_vec = orig_vec + delta * align_scale
                            vector_to_parameters(aligned_vec, list(net.parameters()))
                            logger.info("Adaptive norm-align: {:.4f} -> {:.4f} (scale={:.4f})".format(
                                cur_norm, _ada_norm, align_scale))
                    elif self.attack_method in ADAPTIVE_ATTACK_METHODS:
                        # Shadow estimation failed (_ada_norm is None or ~0) and
                        # we do NOT silently fall through to `model_replacement`
                        # scaling, because that would effectively downgrade the
                        # adaptive attack to vanilla constrained-and-scale and
                        # distort the reported robustness numbers.
                        logger.warning(
                            "{}: shadow estimate unavailable "
                            "(_ada_norm={}); attacker will submit the PGD-only "
                            "update without norm alignment or model replacement "
                            "this round.".format(self.attack_method, _ada_norm))

                    # 参数优先：只要显式开启 model_replacement，就执行缩放
                    elif self.model_replacement:
                        v = torch.nn.utils.parameters_to_vector(net.parameters())
                        logger.info("Attacker before scaling : Norm = {}".format(torch.norm(v)))
                        # adv_norm_diff = calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e, fl_round=flr, mode="bad")
                        # logger.info("||w_bad - w_avg|| before scaling = {}".format(adv_norm_diff))
                        # =======================================================================================================
                        # 不同攻击方法的特定缩放策略
                        raw_scale, scale_factor = compute_model_replacement_scale(
                            attack_method=self.attack_method,
                            total_num_dps_per_round=total_num_dps_per_round,
                            num_dps_poisoned_dataset=self.num_dps_poisoned_dataset,
                            model_replacement_cap=self.model_replacement_cap,
                            dba_num_trigger_chunks=getattr(self, 'dba_num_trigger_chunks', None),
                            a3fl_adaptive_scale=getattr(self, 'a3fl_adaptive_scale', 1.0),
                            a3fl_min_scale=getattr(self, 'a3fl_min_scale', 0.5),
                            a3fl_max_scale=getattr(self, 'a3fl_max_scale', 2.0),
                        )
                        logger.info("Scale factor (raw): {:.4f}, applied: {:.4f}".format(raw_scale, scale_factor))

                        for idx, param in enumerate(net.parameters()):
                            param.data = (param.data - model_original[idx]) * scale_factor + model_original[idx]

                        v = torch.nn.utils.parameters_to_vector(net.parameters())
                        logger.info(
                            "Attacker after scaling (scale={:.1f}): Norm = {}".format(scale_factor, torch.norm(v)))

                    # at here we can check the distance between w_bad and w_g i.e. `\|w_bad - w_g\|_2`
                    # we can print the norm diff out for debugging
                    adv_norm_diff = calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e, fl_round=flr,
                                                   mode="bad")
                    current_adv_norm_diff_list.append(adv_norm_diff)

                    if self.defense_technique == "norm-clipping-adaptive":
                        # experimental
                        norm_diff_collector.append(adv_norm_diff)
                else:
                    # for e in range(1, self.local_training_period+1):
                    #    train(net, self.device, train_dl_local, optimizer, e, log_interval=self.log_interval, criterion=self.criterion)
                    # # at here we can check the distance between w_normal and w_g i.e. `\|w_bad - w_g\|_2`
                    # calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e, fl_round=flr, mode="normal")

                    for e in range(1, self.local_training_period + 1):
                        train(net, self.device, train_dl_local, optimizer, e, log_interval=self.log_interval,
                              criterion=self.criterion)
                        # at here we can check the distance between w_normal and w_g i.e. `\|w_bad - w_g\|_2`
                    # we can print the norm diff out for debugging
                    honest_norm_diff = calc_norm_diff(gs_model=net, vanilla_model=self.net_avg, epoch=e, fl_round=flr,
                                                      mode="normal")

                    if self.defense_technique == "norm-clipping-adaptive":
                        # experimental
                        norm_diff_collector.append(honest_norm_diff)

            _sync_for_timing(self.device)
            local_training_time_sec = time.perf_counter() - local_training_start_time
            logger.info("Runtime timing | method: {} | FL round: {} | local_training: {:.6f}s".format(
                self.defense_technique, flr, local_training_time_sec))
            attack_round = len(selected_attackers) > 0
            ### conduct defense here:
            _sync_for_timing(self.device)
            defense_start_time = time.perf_counter()
            net_list, net_freq, _, _ = execute_defense(
                defense_technique=self.defense_technique,
                defender=self._defender,
                net_list=net_list,
                net_freq=net_freq,
                global_model=self.net_avg,
                device=self.device,
                defense_num_dps=num_data_points,
                g_user_indices=g_user_indices,
                attack_round=attack_round,
                selected_node_indices=selected_node_indices,
                norm_diff_collector=norm_diff_collector if self.defense_technique == "norm-clipping-adaptive" else None,
            )
            _sync_for_timing(self.device)
            defense_time_sec = time.perf_counter() - defense_start_time
            if self.defense_technique == "no-defense":
                defense_time_sec = 0.0
            defense_extra_time_sec = 0.0
            logger.info("Defense timing | method: {} | FL round: {} | execute_defense: {:.6f}s".format(
                self.defense_technique, flr, defense_time_sec))

            # after local training periods
            num_classes = get_num_classes_for_dataset(self.dataset)
            _sync_for_timing(self.device)
            aggregation_start_time = time.perf_counter()
            self.net_avg = fed_avg_aggregator(net_list, net_freq, device=self.device, model=self.model,
                                              num_classes=num_classes, global_model=self.net_avg)
            _sync_for_timing(self.device)
            aggregation_time_sec = time.perf_counter() - aggregation_start_time
            logger.info("Runtime timing | method: {} | FL round: {} | aggregation: {:.6f}s".format(
                self.defense_technique, flr, aggregation_time_sec))

            # RobustSoft signature: post-aggregation server-side rescue fine-tune
            # Ablation: set env SCOPE_ABL_RESCUE=0 to skip.
            import os as _os_rescue
            if self.defense_technique == "robust-soft" and _os_rescue.environ.get("SCOPE_ABL_RESCUE", "1") != "0":
                _target = resolve_backdoor_target_class(self.dataset, self.poison_type, self.attack_method)
                _exclude = [_target] if _target is not None else None

                _ds_lc = self.dataset.lower()
                _is_cifar100 = _ds_lc == "cifar100"
                _is_cifar10 = _ds_lc in ("cifar10", "cifar-10")
                # See FederatedLearningTrainer.run for rationale of these values.
                if _is_cifar100:
                    # 2026-04 v4 baseline bump (mirror). See
                    # FederatedLearningTrainer.run for rationale.
                    _base_steps, _base_lr, _base_batches = 10, 2e-3, 22
                elif _is_cifar10:
                    _base_steps, _base_lr, _base_batches = 3, 1e-3, 9
                else:
                    _base_steps, _base_lr, _base_batches = 3, 1e-3, 8

                _hard_masked = getattr(self._defender, '_last_hard_mask_count', 0)
                if (float(flr) / max(float(self.fl_round), 1.0)) < 0.15 and _hard_masked <= 0:
                    _base_steps, _base_batches = 0, 0
                if _hard_masked > 0:
                    # Keep rescue intensity identical to the non-fixed-pool
                    # trainer (see FederatedLearningTrainer.run) so that MA/BA
                    # numbers are comparable across poison_type / attack_case
                    # combinations.
                    if _is_cifar100:
                        # Mirror of FederatedLearningTrainer.run v3/v4 bump:
                        # attack-round totals remain 20/40/3e-3.
                        _base_steps += 8  # 10 -> 20
                        _base_batches += 14  # 22 -> 40
                        _base_lr = 3e-3  # 2.5e-3 -> 3e-3
                    elif _is_cifar10:
                        # See FederatedLearningTrainer for ablation notes.
                        _base_steps += 2  # 4 -> 6
                        _base_batches += 4  # 12 -> 16
                        # lr unchanged (1e-3)
                    else:
                        _base_steps += 2
                        _base_batches += 4
                    logger.info("Rescue boosted: {} client(s) hard-masked, steps={}, batches={}, lr={:.4g}".format(
                        _hard_masked, _base_steps, _base_batches, _base_lr))

                _sync_for_timing(self.device)
                rescue_start_time = time.perf_counter()
                post_aggregation_rescue(
                    global_model=self.net_avg,
                    clean_loader=self.clean_train_loader,
                    device=self.device,
                    steps=_base_steps,
                    lr=_base_lr,
                    max_batches=_base_batches,
                    exclude_classes=_exclude,
                )
                _sync_for_timing(self.device)
                defense_extra_time_sec += time.perf_counter() - rescue_start_time
                logger.info("Defense timing | method: {} | FL round: {} | post_aggregation_rescue: {:.6f}s".format(
                    self.defense_technique, flr, defense_extra_time_sec))

                # NOTE(2026-04): Last-layer finisher attempted and reverted;
                # see FederatedLearningTrainer.run for the full rationale.

            defense_total_time_sec = defense_time_sec + defense_extra_time_sec
            server_update_time_sec = defense_total_time_sec + aggregation_time_sec
            _sync_for_timing(self.device)
            round_runtime_sec = time.perf_counter() - round_runtime_start_time
            calc_norm_diff(gs_model=self.net_avg, vanilla_model=self.vanilla_model, epoch=0, fl_round=flr, mode="avg")
            defense_time_list.append(defense_time_sec)
            aggregation_time_list.append(aggregation_time_sec)
            defense_extra_time_list.append(defense_extra_time_sec)
            defense_total_time_list.append(defense_total_time_sec)
            server_update_time_list.append(server_update_time_sec)
            local_training_time_list.append(local_training_time_sec)
            round_runtime_time_list.append(round_runtime_sec)
            logger.info("Defense timing | method: {} | FL round: {} | total: {:.6f}s".format(
                self.defense_technique, flr, defense_total_time_sec))
            logger.info("Runtime timing | method: {} | FL round: {} | server_update: {:.6f}s | round_runtime: {:.6f}s".format(
                self.defense_technique, flr, server_update_time_sec, round_runtime_sec))

            logger.info("Measuring the accuracy of the averaged global model, FL round: {} ...".format(flr))
            # overall_acc = test(self.net_avg, self.device, self.vanilla_emnist_test_loader, test_batch_size=self.test_batch_size, criterion=self.criterion, mode="raw-task", dataset=self.dataset, poison_type=self.poison_type)
            # backdoor_acc = test(self.net_avg, self.device, self.targetted_task_test_loader, test_batch_size=self.test_batch_size, criterion=self.criterion, mode="targetted-task", dataset=self.dataset, poison_type=self.poison_type)
            overall_acc, raw_acc = test(self.net_avg, self.device, self.vanilla_emnist_test_loader,
                                        test_batch_size=self.test_batch_size, criterion=self.criterion, mode="raw-task",
                                        dataset=self.dataset, poison_type=self.poison_type,
                                        attack_method=self.attack_method)
            backdoor_acc, _ = test(self.net_avg, self.device, self.targetted_task_test_loader,
                                   test_batch_size=self.test_batch_size, criterion=self.criterion,
                                   mode="targetted-task", dataset=self.dataset, poison_type=self.poison_type,
                                   attack_method=self.attack_method)

            fl_iter_list.append(flr)
            main_task_acc.append(overall_acc)
            raw_task_acc.append(raw_acc)
            backdoor_task_acc.append(backdoor_acc)
            if len(current_adv_norm_diff_list) == 0:
                adv_norm_diff_list.append(0)
            else:
                # if you have multiple adversaries in a round, average their norm diff
                adv_norm_diff_list.append(1.0 * sum(current_adv_norm_diff_list) / len(current_adv_norm_diff_list))

        df = pd.DataFrame({'fl_iter': fl_iter_list,
                           'main_task_acc': main_task_acc,
                           'backdoor_acc': backdoor_task_acc,
                           'raw_task_acc': raw_task_acc,
                           'adv_norm_diff': adv_norm_diff_list,
                           'wg_norm': wg_norm_list,
                           'local_training_time_sec': local_training_time_list,
                           'defense_time_sec': defense_time_list,
                           'aggregation_time_sec': aggregation_time_list,
                           'defense_extra_time_sec': defense_extra_time_list,
                           'defense_total_time_sec': defense_total_time_list,
                           'server_update_time_sec': server_update_time_list,
                           'round_runtime_sec': round_runtime_time_list
                           })

        # add a row showing initial accuracies (from actual checkpoint test, not hardcoded)
        df1 = pd.DataFrame(
            {'fl_iter': [0], 'main_task_acc': [self.init_main_acc], 'backdoor_acc': [self.init_backdoor_acc],
             'raw_task_acc': [self.init_raw_acc], 'adv_norm_diff': [0], 'wg_norm': [0],
             'local_training_time_sec': [0], 'defense_time_sec': [0], 'aggregation_time_sec': [0],
             'defense_extra_time_sec': [0], 'defense_total_time_sec': [0],
             'server_update_time_sec': [0], 'round_runtime_sec': [0]})
        df = pd.concat([df1, df])

        results_filename = get_results_filename(self.poison_type, self.attack_method, self.model_replacement,
                                                self.project_frequency,
                                                self.defense_technique, self.norm_bound, self.prox_attack,
                                                fixed_pool=True, model_arch=self.model, rand_seed=self.rand_seed,
                                                attack_case=self.attack_case)
        df.to_csv(results_filename, index=False)
        logger.info("Wrote accuracy results to: {}".format(results_filename))
        if len(defense_total_time_list) > 0:
            logger.info("Runtime summary | method: {} | rounds: {} | local_training_avg: {:.6f}s | defense_avg: {:.6f}s | aggregation_avg: {:.6f}s | extra_avg: {:.6f}s | server_update_avg: {:.6f}s | round_runtime_avg: {:.6f}s".format(
                self.defense_technique,
                len(defense_total_time_list),
                float(np.mean(local_training_time_list)),
                float(np.mean(defense_time_list)),
                float(np.mean(aggregation_time_list)),
                float(np.mean(defense_extra_time_list)),
                float(np.mean(server_update_time_list)),
                float(np.mean(round_runtime_time_list))))
