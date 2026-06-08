import time
import copy

import torch
from utils import *

from geometric_median import geometric_median
import sklearn.metrics.pairwise as smp
import numpy as np
from sklearn.cluster import DBSCAN, KMeans

from utils import logger


def vectorize_net(net):
    return torch.cat([p.view(-1) for p in net.parameters()])


def load_model_weight(net, weight):
    index_bias = 0
    for p_index, p in enumerate(net.parameters()):
        p.data = weight[index_bias:index_bias + p.numel()].view(p.size())
        index_bias += p.numel()


def aggregate_bn_buffers(target, sources, weights):
    """Weighted average of float buffers (BN running_mean / running_var) from
    `sources` into `target`.

    Non-float buffers (e.g. BatchNorm.num_batches_tracked) are copied from the
    source with the largest weight, which keeps the count consistent with the
    dominant update direction.

    This is required because `vectorize_net` / `load_model_weight` operate on
    `.parameters()` only, so BN running statistics would otherwise leak from
    whichever `client_models[0]` happened to be (often the attacker in our
    setup). For architectures without BN (LeNet), this is effectively a no-op.
    """
    weights = np.asarray(weights, dtype=np.float64)
    w_sum = float(weights.sum())
    if w_sum <= 0 or len(sources) == 0:
        return
    w = weights / w_sum
    target_buffers = dict(target.named_buffers())
    if not target_buffers:
        return
    source_buffers_list = [dict(s.named_buffers()) for s in sources]
    dominant = int(np.argmax(w))
    with torch.no_grad():
        for name, tgt_buf in target_buffers.items():
            if not tgt_buf.is_floating_point():
                src = source_buffers_list[dominant].get(name)
                if src is not None:
                    tgt_buf.copy_(src.to(tgt_buf.device).to(tgt_buf.dtype))
                continue
            acc = None
            for i, sb in enumerate(source_buffers_list):
                src = sb.get(name)
                if src is None or float(w[i]) == 0.0:
                    continue
                val = src.to(tgt_buf.device).float() * float(w[i])
                acc = val if acc is None else acc + val
            if acc is not None:
                tgt_buf.copy_(acc.to(tgt_buf.dtype))


def _safe_num_dps(num_dps, n):
    dps = np.asarray(num_dps, dtype=np.float32).reshape(-1)
    if n <= 0:
        return np.asarray([], dtype=np.float32)
    if dps.size == 0:
        return np.ones(n, dtype=np.float32)
    if dps.size < n:
        pad_value = float(np.median(dps)) if dps.size > 0 else 1.0
        dps = np.pad(dps, (0, n - dps.size), constant_values=pad_value)
    else:
        dps = dps[:n]
    dps = np.where(np.isfinite(dps) & (dps > 0), dps, 1.0).astype(np.float32)
    return dps


def load_model_weight_diff(net, weight_diff, global_weight):
    """
    load rule: w_t + clipped(w^{local}_t - w_t)
    """
    listed_global_weight = list(global_weight.parameters())
    index_bias = 0
    for p_index, p in enumerate(net.parameters()):
        p.data = weight_diff[index_bias:index_bias + p.numel()].view(p.size()) + listed_global_weight[p_index]
        index_bias += p.numel()


class Defense:
    def __init__(self, *args, **kwargs):
        self.hyper_params = None

    def exec(self, client_model, *args, **kwargs):
        raise NotImplementedError()


class ClippingDefense(Defense):
    """
    Deprecated, do not use this method
    """

    def __init__(self, norm_bound, *args, **kwargs):
        self.norm_bound = norm_bound

    def exec(self, client_model, *args, **kwargs):
        vectorized_net = vectorize_net(client_model)
        weight_norm = torch.norm(vectorized_net).item()
        clipped_weight = vectorized_net / max(1, weight_norm / self.norm_bound)

        logger.info("Norm Clipped Mode {}".format(
            torch.norm(clipped_weight).item()))
        load_model_weight(client_model, clipped_weight)
        # index_bias = 0
        # for p_index, p in enumerate(client_model.parameters()):
        #     p.data =  clipped_weight[index_bias:index_bias+p.numel()].view(p.size())
        #     index_bias += p.numel()
        ##weight_norm = torch.sqrt(sum([torch.norm(p)**2 for p in client_model.parameters()]))
        # for p_index, p in enumerate(client_model.parameters()):
        #    p.data /= max(1, weight_norm/self.norm_bound)
        return None


class WeightDiffClippingDefense(Defense):
    def __init__(self, norm_bound, *args, **kwargs):
        self.norm_bound = norm_bound

    def exec(self, client_model, global_model, *args, **kwargs):
        """
        global_model: the global model at iteration T, bcast from the PS
        client_model: starting from `global_model`, the model on the clients after local retraining
        """
        vectorized_client_net = vectorize_net(client_model)
        vectorized_global_net = vectorize_net(global_model)
        vectorize_diff = vectorized_client_net - vectorized_global_net

        weight_diff_norm = torch.norm(vectorize_diff).item()
        clipped_weight_diff = vectorize_diff / max(1, weight_diff_norm / self.norm_bound)

        logger.info("Norm Weight Diff: {}, Norm Clipped Weight Diff {}".format(weight_diff_norm,
                                                                               torch.norm(clipped_weight_diff).item()))
        load_model_weight_diff(client_model, clipped_weight_diff, global_model)
        return None


class WeakDPDefense(Defense):
    def __init__(self, norm_bound, stddev, *args, **kwargs):
        self.norm_bound = norm_bound
        self.stddev = stddev

    def exec(self, client_models, global_model, net_freq, device, *args, **kwargs):
        self.device = device
        if len(client_models) == 0:
            return [copy.deepcopy(global_model)], [1.0]
        if len(client_models) == 1:
            return [copy.deepcopy(client_models[0])], [1.0]
        global_vec = vectorize_net(global_model).detach().to(self.device)

        clipped_updates = []
        raw_norms = []
        clipped_norms = []
        for client_model in client_models:
            client_vec = vectorize_net(client_model).detach().to(self.device)
            update = client_vec - global_vec
            raw_norm = torch.norm(update).item()
            clipped_update = update / max(1.0, raw_norm / self.norm_bound)
            clipped_updates.append(clipped_update)
            raw_norms.append(raw_norm)
            clipped_norms.append(torch.norm(clipped_update).item())

        # Defensive: caller is expected to pass a normalized net_freq with
        # the same length as client_models, but tolerate length mismatches /
        # non-finite weights instead of IndexError'ing inside the FL round.
        nf = np.asarray(net_freq, dtype=np.float32).reshape(-1)
        if nf.size != len(clipped_updates):
            nf = np.ones(len(clipped_updates), dtype=np.float32) / max(len(clipped_updates), 1)
        nf = np.where(np.isfinite(nf) & (nf >= 0), nf, 0.0)
        nf_sum = float(nf.sum())
        if nf_sum > 1e-12:
            nf = nf / nf_sum
        else:
            nf = np.ones(len(clipped_updates), dtype=np.float32) / max(len(clipped_updates), 1)
        aggregated_update = sum(
            float(nf[i]) * clipped_updates[i]
            for i in range(len(clipped_updates))
        )
        target_noise_norm = self.stddev * self.norm_bound
        gaussian_noise = torch.randn_like(aggregated_update)
        gaussian_noise = gaussian_noise / (torch.norm(gaussian_noise) + 1e-12) * target_noise_norm
        aggregated_weight = global_vec + aggregated_update + gaussian_noise

        # Use deepcopy(global_model) as container so BN running stats and any
        # non-parameter state are not silently inherited from client_models[0]
        # (which is the attacker in attack rounds). BN buffers are weighted-
        # averaged with the same net_freq that weights the parameter update.
        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, aggregated_weight)
        aggregate_bn_buffers(aggregated_model, client_models, nf)

        logger.info("Weak DP Defense: raw client update norms {}".format([round(v, 4) for v in raw_norms]))
        logger.info("Weak DP Defense: clipped client update norms {}".format([round(v, 4) for v in clipped_norms]))
        logger.info("Weak DP Defense: aggregated clipped update norm {}".format(torch.norm(aggregated_update).item()))
        logger.info("Weak DP Defense: added Gaussian noise norm {}".format(torch.norm(gaussian_noise).item()))

        neo_net_list = [aggregated_model]
        neo_net_freq = [1.0]
        return neo_net_list, neo_net_freq


class AddNoise(Defense):
    def __init__(self, stddev, norm_bound=None, *args, **kwargs):
        self.stddev = stddev
        self.norm_bound = norm_bound

    def exec(self, client_model, device, *args, **kwargs):
        self.device = device
        vectorized_net = vectorize_net(client_model)

        if self.norm_bound is not None:
            # 鍣０ norm 涓?norm_bound 鎴愭瘮渚嬶紝涓庢ā鍨嬬淮搴︽棤鍏?
            # noise_norm = stddev * norm_bound锛堜緥濡?0.158 * 10 = 1.58锛?
            # 閬垮厤閫愬弬鏁板櫔澹板湪楂樼淮妯″瀷涓婄疮绉垚 stddev * sqrt(d) 鐨勫法澶?norm
            target_noise_norm = self.stddev * self.norm_bound
            gaussian_noise = torch.randn(vectorized_net.size(), device=self.device)
            gaussian_noise = gaussian_noise / torch.norm(gaussian_noise) * target_noise_norm
        else:
            # 鍏煎鏃ц皟鐢細閫愬弬鏁板櫔澹帮紙浠呴€傜敤浜庡皬妯″瀷锛?
            gaussian_noise = torch.randn(vectorized_net.size(),
                                         device=self.device) * self.stddev

        dp_weight = vectorized_net + gaussian_noise
        load_model_weight(client_model, dp_weight)
        logger.info("Weak DP Defense: added noise of norm: {}".format(torch.norm(gaussian_noise)))

        return None

class Multi_metrics(Defense):
    """
    Wu et al. (PR 2022) Multi-metrics byzantine-robust aggregation. Uses
    Mahalanobis distance over (cosine, Manhattan, length) as the per-client
    outlier score and excludes the top `num_adv` scorers on attack rounds.
    """

    def __init__(self, num_workers, num_adv, *args, **kwargs):
        self.num_workers = num_workers
        self.s = num_adv

    def exec(self, client_models, num_dps, g_user_indices, device, attack_round=False, global_model=None, *args, **kwargs):

        vectorize_nets = [vectorize_net(cm).detach().cpu().numpy() for cm in client_models]
        n_clients = len(vectorize_nets)
        if n_clients == 0:
            return [], []
        if n_clients == 1:
            return [copy.deepcopy(client_models[0])], [1.0]
        # Use model updates (螖w) rather than absolute weights for distance computation
        if global_model is not None:
            global_vec = vectorize_net(global_model).detach().cpu().numpy()
            vectorize_nets = [v - global_vec for v in vectorize_nets]

        cos_dis = [0.0] * len(vectorize_nets)
        length_dis = [0.0] * len(vectorize_nets)
        manhattan_dis = [0.0] * len(vectorize_nets)
        for i, g_i in enumerate(vectorize_nets):
            for j in range(len(vectorize_nets)):
                if i != j:
                    g_j = vectorize_nets[j]

                    denom = np.linalg.norm(g_i) * np.linalg.norm(g_j) + 1e-12
                    cosine_distance = float((1 - np.dot(g_i, g_j) / denom) ** 2)   #Compute the different value of cosine distance
                    manhattan_distance = float(np.linalg.norm(g_i - g_j, ord=1))    #Compute the different value of Manhattan distance
                    length_distance = np.abs(float(np.linalg.norm(g_i) - np.linalg.norm(g_j)))    #Compute the different value of Euclidean distance

                    cos_dis[i] += cosine_distance
                    length_dis[i] += length_distance
                    manhattan_dis[i] += manhattan_distance

        tri_distance = np.vstack([cos_dis, manhattan_dis, length_dis]).T

        cov_matrix = np.cov(tri_distance.T)
        cov_matrix = np.nan_to_num(cov_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        inv_matrix = np.linalg.pinv(cov_matrix + 1e-12 * np.eye(cov_matrix.shape[0], dtype=cov_matrix.dtype))

        ma_distances = []
        for i, g_i in enumerate(vectorize_nets):
            t = tri_distance[i]
            ma_dis = np.dot(np.dot(t, inv_matrix), t.T)
            ma_distances.append(ma_dis)

        scores = ma_distances

        # Exclude the top `num_adv` scorers on attack rounds (Wu et al. 2022);
        # keep all clients on non-attack rounds.
        num_excluded = self.s if attack_round else 0
        num_selected = max(1, min(len(scores), len(scores) - num_excluded))
        topk_ind = np.argpartition(scores, num_selected - 1)[:num_selected]   #sort

        safe_dps = _safe_num_dps(num_dps, len(vectorize_nets))
        selected_num_dps = safe_dps[topk_ind]
        selected_sum = float(np.sum(selected_num_dps))
        reconstructed_freq = [float(snd) / selected_sum for snd in selected_num_dps]

        logger.info("Num data points: {}".format(num_dps))
        logger.info("Num selected data points: {}".format(selected_num_dps))
        logger.info("The chosen ones are users: {}, which are global users: {}".format(topk_ind,
                                                                                       [g_user_indices[ti] for ti in
                                                                                        topk_ind]))
        aggregated_grad = np.average(np.array(vectorize_nets)[topk_ind, :], weights=reconstructed_freq,
                                     axis=0).astype(np.float32)
        # When using deltas, convert back to absolute weights for model loading
        if global_model is not None:
            aggregated_grad = aggregated_grad + global_vec.astype(np.float32)

        # Use deepcopy(global_model) as aggregation container (falls back to a
        # selected client if global_model is not available) so BN running
        # stats and any non-parameter state are NOT silently inherited from
        # client_models[0] (which is the attacker in attack rounds). Aggregate
        # BN buffers over the selected clients with the same reconstructed_freq
        # used for parameter averaging.
        template_src = global_model if global_model is not None else client_models[int(topk_ind[0])]
        aggregated_model = copy.deepcopy(template_src)
        load_model_weight(aggregated_model, torch.from_numpy(aggregated_grad).to(device))
        bn_w = np.zeros(len(client_models), dtype=np.float32)
        for idx, w in zip(topk_ind, reconstructed_freq):
            bn_w[int(idx)] = float(w)
        aggregate_bn_buffers(aggregated_model, client_models, bn_w)
        neo_net_list = [aggregated_model]
        neo_net_freq = [1.0]
        return neo_net_list, neo_net_freq


# class RobustSoftDefense(Defense):
#     """
#     Two-stage robust soft-weighted defense for Federated Learning.

#     Stage I 鈥?Multi-view anomaly-aware aggregation:
#       1) Update extraction + robust norm clipping + JL projection + robust normalization.
#       2) Three-view risk signals: Geometric (norm + isolation), Temporal (deviation + history),
#          Functional (validation behaviour + last-layer energy concentration).
#       3) Cascade-guarded Tukey soft-weighting for final aggregation.
#     Stage II 鈥?Post-aggregation clean rescue (implemented in fl_trainer.py).
#     """

#     def __init__(self, num_workers, num_adv=1, history_weight=0.5, proj_dim=128, beta=3.0, max_history=10, proj_seed=None,
#                  val_loader=None, val_max_samples=256, val_weight=1.0, norm_weight=1.0,
#                  dataset=None,
#                  *args, **kwargs):
#         # 缁ф壙鍩虹被锛岄槻姝㈡鏋朵紶鍙傛姤閿?
#         super(RobustSoftDefense, self).__init__(*args, **kwargs)

#         # Dataset identifier (lower-cased).  Retained for logging / future
#         # extensions only.  All defence hyperparameters are now derived from
#         # the number of output classes C (read off the global model's last
#         # linear layer at the start of every `exec` call), so the algorithm
#         # has no per-benchmark hand-tuning.
#         self._dataset_lc = str(dataset).lower() if dataset is not None else ""
#         # Cached number of classes; populated on first exec().
#         self._last_num_classes = 10.0

#         self.num_workers = num_workers
#         # num_adv: assumed upper bound on Byzantine clients per round, exactly
#         # like Krum / Multi-Krum / Bulyan. This is a HYPERPARAMETER known to
#         # the defender ahead of time (stated in threat model), NOT an online
#         # oracle that tells us which rounds are under attack. We use it purely
#         # to cap the total number of clients that can be *hard*-masked in any
#         # single round, which bounds collateral damage on honest rounds while
#         # preserving attack-round capability. Soft weighting is unaffected.
#         self.num_adv = int(max(1, num_adv))
#         self.history_weight = history_weight  # alpha in paper
#         self.proj_dim = proj_dim
#         self.beta = beta  # legacy; reserved for future non-linear score transforms
#         self.max_history = int(max_history) if max_history is not None else None
#         self._proj_matrix = None

#         # Projection seed: deterministic constant by design, NOT drawn from
#         # any global RNG.
#         #
#         # Previous iterations of this code used (a) torch.randint or (b)
#         # np.random.randint inside __init__, both of which advance ONE global
#         # RNG stream by exactly one step but ONLY for the robust-soft branch.
#         # That silently desynchronised robust-soft's RNG stream from every
#         # baseline's stream under the same --seed, contaminating paired
#         # comparisons (client sampling / data augmentation / PGD noise all
#         # differ by one step afterwards).
#         #
#         # Using a fixed constant keeps the projection matrix fully reproducible
#         # under --seed while leaving BOTH the numpy and torch global streams
#         # untouched. The `proj_seed` ctor argument is still honoured for
#         # ablation studies that explicitly want to vary the projection basis.
#         if proj_seed is not None:
#             self._proj_seed = int(proj_seed)
#         else:
#             self._proj_seed = 20240501  # arbitrary constant; do not touch RNG
#         # History EMA of normalized update direction per client; pruned LRU-style
#         # whenever it exceeds max_history * num_workers entries.
#         self._history_ema = {}
#         self._history_touch = {}  # uid -> monotonic counter for LRU pruning
#         self._history_tick = 0

#         self._val_loader = val_loader
#         self.val_max_samples = int(val_max_samples)
#         self.val_weight = float(val_weight)
#         self.norm_weight = float(norm_weight)
#         self._val_data = None  # lazily cached (x, y) tensors on device

#     def _ensure_projection(self, dim_in):
#         if self._proj_matrix is None or self._proj_matrix.shape[0] != dim_in:
#             rng = np.random.default_rng(seed=self._proj_seed)
#             self._proj_matrix = rng.standard_normal(size=(dim_in, self.proj_dim)).astype(np.float32)
#             self._proj_matrix /= np.sqrt(self.proj_dim)

#     def _project_update(self, vecs):
#         dim_in = vecs.shape[1]
#         self._ensure_projection(dim_in)
#         return vecs @ self._proj_matrix

#     @staticmethod
#     def _robust_normalize(Z, eps=1e-8):
#         if Z.size == 0:
#             return Z
#         med = np.median(Z, axis=0, keepdims=True)
#         mad = np.median(np.abs(Z - med), axis=0, keepdims=True)
#         # Intentional: NO per-column floor. When a projection column has
#         # near-zero MAD (all clients tied on that dim), `1/(mad+eps)` amplifies
#         # that dim by ~1e8 and row-L2 normalization saturates on it. This is
#         # the mechanism that makes dev_scores discriminative 鈥?attackers'
#         # deviations on "consensus dims" get magnified. Adding a floor here
#         # flattens dev_z to ~卤0.1 and eliminates the signal.
#         Z_hat = (Z - med) / (mad + eps)

#         norms = np.linalg.norm(Z_hat, axis=1, keepdims=True)
#         norms = np.maximum(norms, eps)
#         return Z_hat / norms

#     def _update_history_and_scores(self, Z_hat, g_user_indices, eps=1e-8):
#         n_clients = Z_hat.shape[0]
#         if n_clients == 0:
#             return np.array([]), np.array([])

#         center = np.median(Z_hat, axis=0, keepdims=True)
#         dev_scores = np.linalg.norm(Z_hat - center, axis=1)

#         time_scores = np.zeros(n_clients, dtype=np.float32)
#         momentum = 0.8

#         for i, uid in enumerate(g_user_indices):
#             cur_dir = Z_hat[i]

#             if uid not in self._history_ema:
#                 time_scores[i] = 0.0
#                 self._history_ema[uid] = cur_dir.copy()
#             else:
#                 hist_dir = self._history_ema[uid]
#                 h_norm = np.linalg.norm(hist_dir) + eps
#                 c_norm = np.linalg.norm(cur_dir) + eps
#                 cos_sim = float(np.dot(hist_dir, cur_dir) / (h_norm * c_norm))
#                 cos_sim = np.clip(cos_sim, -1.0, 1.0)
#                 time_scores[i] = 1.0 - cos_sim

#                 updated_hist = momentum * hist_dir + (1.0 - momentum) * cur_dir
#                 self._history_ema[uid] = updated_hist / (np.linalg.norm(updated_hist) + eps)

#             # Touch LRU record
#             self._history_tick += 1
#             self._history_touch[uid] = self._history_tick

#         # LRU prune: cap total entries at max_history * num_workers so the dict
#         # does not grow unbounded in fixed-pool regimes with many distinct uids.
#         if self.max_history is not None:
#             cap = max(self.max_history * max(self.num_workers, 1), 1)
#             if len(self._history_ema) > cap:
#                 # drop the oldest (smallest touch tick) entries
#                 to_drop = len(self._history_ema) - cap
#                 victims = sorted(self._history_touch.items(), key=lambda kv: kv[1])[:to_drop]
#                 for uid, _ in victims:
#                     self._history_ema.pop(uid, None)
#                     self._history_touch.pop(uid, None)

#         return dev_scores, time_scores

#     @staticmethod
#     def _robust_zscore(x, eps=1e-8):
#         if x.size == 0:
#             return x
#         med = np.median(x)
#         dev = np.abs(x - med)
#         mad = np.median(dev)
#         # Use 95th-percentile of deviations (not max) for the floor so that a
#         # single extreme outlier cannot inflate the scale and self-protect.
#         # Old: 0.05 * max(dev) 鈥?attacker norm=240 鈫?scale=11.8 (24脳 MAD).
#         # New: 0.05 * p95(dev) 鈥?attacker excluded 鈫?scale stays near MAD.
#         p95_dev = float(np.percentile(dev, 95)) if len(dev) >= 3 else float(np.max(dev))
#         # Magnitude floor: scale must be at least 2% of |median|.
#         # Without this, when honest clients produce very consistent norms
#         # (e.g. non-attack round, MAD ~ 0.06, median ~ 10), a routine 0.4
#         # deviation inflates to z ~ 7 and falsely triggers cascade-kill.
#         # Tying the floor to the value magnitude keeps z bounded by roughly
#         # 50 / 2% = 50 for the largest possible "still-honest" deviation,
#         # forcing cascade-kill (z > 3) to require a ~6% away-from-median gap.
#         # Attackers with norm = 15x median are obviously still caught because
#         # their z-score reaches hundreds regardless of the floor.
#         magnitude_floor = 0.02 * float(np.abs(med))
#         scale = max(mad, 0.05 * p95_dev, magnitude_floor, eps)
#         return (x - med) / scale

#     # ------------------------------------------------------------------
#     # Signal A: Last-layer energy concentration (NEUP-inspired)
#     # ------------------------------------------------------------------
#     @staticmethod
#     def _find_last_linear(module):
#         """Locate the final nn.Linear by module-tree order."""
#         last = None
#         for m in module.modules():
#             if isinstance(m, torch.nn.Linear):
#                 last = m
#         return last

#     def _last_layer_anomaly(self, client_models, global_model):
#         """Measure how concentrated each client's update energy is in the
#         final classification layer.  A backdoor attack must heavily alter the
#         rows corresponding to the target class, producing a measurable spike
#         that random projection misses.

#         Returns per-client z-scores (higher = more concentrated = suspicious).
#         """
#         n = len(client_models)
#         g_linear = self._find_last_linear(global_model)
#         if g_linear is None:
#             return np.zeros(n, dtype=np.float32)
#         g_w = g_linear.weight.detach().cpu().numpy().astype(np.float32)
#         g_b = (g_linear.bias.detach().cpu().numpy().astype(np.float32)
#                if g_linear.bias is not None else None)
#         C = g_w.shape[0]

#         ratios = np.ones(n, dtype=np.float32)
#         for i, cm in enumerate(client_models):
#             c_linear = self._find_last_linear(cm)
#             if c_linear is None:
#                 continue
#             c_w = c_linear.weight.detach().cpu().numpy().astype(np.float32)
#             dW = c_w - g_w
#             energy = (dW ** 2).sum(axis=1)
#             if g_b is not None and c_linear.bias is not None:
#                 dB = (c_linear.bias.detach().cpu().numpy().astype(np.float32)
#                       - g_b)
#                 energy += dB ** 2
#             total = float(energy.sum())
#             if total < 1e-12:
#                 continue
#             # max-to-uniform ratio: 1.0 = perfectly uniform, C = single-class
#             ratios[i] = float(np.max(energy / total)) * C

#         return np.maximum(0.0, self._robust_zscore(ratios)).astype(np.float32)

#     # ------------------------------------------------------------------
#     # Signal B: Pairwise cosine isolation
#     # ------------------------------------------------------------------
#     def _pairwise_isolation(self, delta_mat, eps=1e-8):
#         """Mean angular distance of each client to every other.
#         An attacker pushing in a unique direction has high isolation,
#         complementing the median-deviation signal.
#         """
#         n = delta_mat.shape[0]
#         if n <= 2:
#             return np.zeros(n, dtype=np.float32)
#         norms = np.linalg.norm(delta_mat, axis=1, keepdims=True)
#         norms = np.maximum(norms, eps)
#         normed = (delta_mat / norms).astype(np.float32)
#         cos_sim = normed @ normed.T
#         np.clip(cos_sim, -1.0, 1.0, out=cos_sim)
#         cos_dist = 1.0 - cos_sim
#         np.fill_diagonal(cos_dist, 0.0)
#         isolation = cos_dist.sum(axis=1) / max(n - 1, 1)
#         return np.maximum(0.0, self._robust_zscore(isolation)).astype(np.float32)

#     def _compute_weights(self, scores, num_dps, eps=1e-8):
#         scores = np.asarray(scores, dtype=np.float32)
#         dps = _safe_num_dps(num_dps, len(scores))
#         n = len(scores)
#         uniform_freq = np.ones(n, dtype=np.float32) / max(n, 1)
#         if len(dps) >= 4:
#             d_med = float(np.median(dps))
#             d_mad = float(np.median(np.abs(dps - d_med)))
#             dps_cap = max(d_med + 0.75 * 1.4826 * max(d_mad, 1.0), 1.0)
#             dps = np.minimum(dps, dps_cap)
#         size_freq = np.sqrt(np.maximum(dps, eps))
#         size_freq = size_freq / np.maximum(size_freq.sum(), eps)
#         base_freq = 0.5 * uniform_freq + 0.5 * size_freq

#         q25 = float(np.percentile(scores, 25))
#         q75 = float(np.percentile(scores, 75))
#         iqr = q75 - q25

#         # Class-count-adaptive Tukey fence multipliers.
#         # Let rho = log10(C / 10).  All three coefficients shrink linearly in
#         # rho because as the number of classes grows the combined_scores tail
#         # becomes flatter (more honest non-IID variance) and a constant fence
#         # would let mid-magnitude attackers slip through.
#         #   _hard_mult  = 1.5  - 0.50 * rho   (C=10:1.50, C=100:1.00)
#         #   _soft_mult  = 0.5  - 0.25 * rho   (C=10:0.50, C=100:0.25)
#         #   _iqr_floor  = 0.3  - 0.10 * rho   (C=10:0.30, C=100:0.20)
#         _C_eff = getattr(self, "_last_num_classes", 10.0)
#         _rho = float(np.log10(max(_C_eff / 10.0, 1.0)))
#         _hard_mult = 1.5 - 0.50 * _rho
#         _soft_mult = 0.5 - 0.25 * _rho
#         _iqr_floor = 0.3 - 0.10 * _rho
#         hard_thresh = q75 + _hard_mult * max(iqr, _iqr_floor)
#         # 杞儵缃氶棬妲涗粠 1.5 闄嶄负 0.5锛屽彧瑕佺◢寰亸绂诲ぇ閮ㄩ槦灏卞紑濮嬮檷鏉?
#         soft_thresh = q75 + _soft_mult * max(iqr, _iqr_floor)

#         hard_mask = scores > hard_thresh
#         soft_mask = (scores > soft_thresh) & (~hard_mask)
#         # Cap hard-mask count at `num_adv` (standard Byzantine-robust assumption,
#         # e.g. Krum / Multi-Krum / Bulyan all rely on f). This bounds honest-round
#         # collateral damage: even if `num_adv` honest outliers exceed hard_thresh
#         # (e.g. extreme non-IID clients), at most `num_adv` can be zeroed out.
#         # Candidates beyond the top-`num_adv` by score are demoted to soft_mask.
#         n_hard_candidates = int(np.sum(hard_mask))
#         if n_hard_candidates > self.num_adv:
#             # Keep only the top-num_adv candidates in hard_mask (highest scores)
#             candidate_idx = np.where(hard_mask)[0]
#             keep_top = candidate_idx[np.argsort(scores[candidate_idx])[-self.num_adv:]]
#             new_hard_mask = np.zeros_like(hard_mask)
#             new_hard_mask[keep_top] = True
#             # Demoted candidates still suspicious 鈫?move to soft_mask
#             demoted = hard_mask & ~new_hard_mask
#             soft_mask = soft_mask | demoted
#             hard_mask = new_hard_mask
#         self._last_hard_mask_count = int(np.sum(hard_mask))

#         weights = base_freq.copy()

#         if np.any(hard_mask):
#             weights[hard_mask] = 0.0

#         if np.any(soft_mask):
#             span = max(hard_thresh - soft_thresh, eps)
#             over = np.clip((scores[soft_mask] - soft_thresh) / span, 0.0, 1.0)
#             # Tightened: soft-zone attackers now keep at most 20% of base weight
#             # (previously 50%). Linearly decays to 0% as score approaches hard fence.
#             factor = 0.2 - 0.2 * over
#             weights[soft_mask] = weights[soft_mask] * factor

#         total = float(weights.sum())
#         if total < eps:
#             # All clients got zero weight (every score past the hard fence).
#             # Returning uniform here would resurrect the hard-masked attackers,
#             # so only redistribute across non-hard-masked survivors.
#             survivors_mask = ~hard_mask
#             if np.any(survivors_mask):
#                 w = base_freq * survivors_mask
#                 s = float(w.sum())
#                 if s > eps:
#                     return w / s
#             return np.ones_like(base_freq) / len(base_freq)
#         return weights / total

#     def _prepare_val_cache(self, device):
#         if self._val_data is not None or self._val_loader is None:
#             return
#         xs, ys, collected = [], [], 0
#         for x, y in self._val_loader:
#             xs.append(x)
#             ys.append(y)
#             collected += x.size(0)
#             if collected >= self.val_max_samples:
#                 break
#         if len(xs) == 0:
#             return
#         x_cat = torch.cat(xs, dim=0)[: self.val_max_samples].to(device)
#         y_cat = torch.cat(ys, dim=0)[: self.val_max_samples].to(device)
#         self._val_data = (x_cat, y_cat)

#     def _validation_trust(self, client_models, global_model, device):
#         n = len(client_models)
#         if self._val_loader is None:
#             return np.zeros(n, dtype=np.float32)

#         self._prepare_val_cache(device)
#         if self._val_data is None:
#             return np.zeros(n, dtype=np.float32)

#         # Guard against unexpected failures (OOM, shape/BN mismatch, NaN
#         # logits, etc.) so one broken client forward pass never crashes the
#         # entire FL round. Returning zeros simply skips val-trust for this
#         # round and lets the other anomaly signals do the work.
#         try:
#             return self._validation_trust_inner(client_models, global_model, device)
#         except Exception as e:
#             try:
#                 logger.warning("Robust-Soft _validation_trust failed ({}: {}); returning zeros".format(
#                     type(e).__name__, e))
#             except Exception:
#                 pass
#             return np.zeros(n, dtype=np.float32)

#     def _validation_trust_inner(self, client_models, global_model, device):
#         n = len(client_models)
#         x, y = self._val_data
#         accs = np.zeros(n, dtype=np.float32)
#         avg_probs_list = []

#         with torch.no_grad():
#             for i, cm in enumerate(client_models):
#                 was_training = cm.training
#                 cm.eval()
#                 try:
#                     logits = cm(x)
#                     probs = torch.softmax(logits, dim=1)
#                     pred = logits.argmax(dim=1)
#                     accs[i] = (pred == y).float().mean().item()
#                     avg_probs_list.append(probs.mean(dim=0).detach().cpu().numpy().astype(np.float32))
#                 finally:
#                     if was_training:
#                         cm.train()

#             was_training_g = global_model.training
#             global_model.eval()
#             try:
#                 logits_g = global_model(x)
#                 probs_g = torch.softmax(logits_g, dim=1)
#                 ref = probs_g.mean(dim=0).detach().cpu().numpy().astype(np.float32)
#                 pred_g = probs_g.argmax(dim=1)
#                 global_acc = (pred_g == y).float().mean().item()
#             finally:
#                 if was_training_g:
#                     global_model.train()

#         eps = 1e-8
#         avg_probs = np.stack(avg_probs_list, axis=0)
#         ref = ref / max(float(ref.sum()), 1e-8)
#         ref_safe = np.clip(ref, eps, 1.0)

#         kl_scores = np.zeros(n, dtype=np.float32)
#         for i in range(n):
#             p = avg_probs[i]
#             p = p / max(float(p.sum()), 1e-8)
#             p_safe = np.clip(p, eps, 1.0)
#             kl_scores[i] = float(np.sum(p_safe * (np.log(p_safe) - np.log(ref_safe))))

#         acc_gap = np.maximum(0.0, float(global_acc) - accs).astype(np.float32)

#         def _outlier_mask(scores, k_sigma, floor):
#             med = float(np.median(scores))
#             mad = float(np.median(np.abs(scores - med)))
#             threshold = med + max(k_sigma * (mad / 0.6745), floor)
#             return (scores > threshold).astype(np.float32)

#         # Functional trust signal with a class-count-adaptive KL floor.
#         # For larger C, average softmax mass is spread across more classes, so
#         # the minimum KL deviation required for an outlier flag scales as 1/C.
#         num_classes = int(avg_probs.shape[1]) if avg_probs.ndim == 2 else 10
#         kl_floor = 0.02 * (10.0 / max(num_classes, 1))
#         kl_mask = _outlier_mask(kl_scores, k_sigma=3.0, floor=kl_floor)
#         acc_mask = _outlier_mask(acc_gap, k_sigma=3.0, floor=0.02)

#         # 鏀惧ぇ鐢变簬绮惧害涓嬮檷甯︽潵鐨勬儵缃氱郴鏁?(浠?10.0 鎻愬崌鍒?15.0)
#         signal = kl_scores * kl_mask + 15.0 * acc_gap * acc_mask
#         return signal.astype(np.float32)

#     def exec(self, client_models, global_model, num_dps, g_user_indices, device, attack_round=False, *args, **kwargs):
#         n_clients = len(client_models)
#         current_num_dps = num_dps[:n_clients]

#         # Determine number of output classes C once per round.  All downstream
#         # class-count-driven hyperparameters (norm clip MAD multiplier, signal
#         # weights _ll_w/_iso_w, cascade kill threshold, Tukey fence multipliers
#         # in _compute_weights) read from self._last_num_classes, so this
#         # MUST be set before any of those code paths execute.
#         _g_linear_top = self._find_last_linear(global_model)
#         _C = float(_g_linear_top.weight.shape[0]) if _g_linear_top is not None else 10.0
#         self._last_num_classes = _C

#         global_vec = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
#         vectorize_nets = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models]
#         vec_mat = np.stack(vectorize_nets, axis=0)

#         delta_mat = vec_mat - global_vec

#         # ==========================================================
#         # Robust adaptive L2 norm clipping based on the median and MAD of
#         # client update norms.
#         # ==========================================================
#         client_norms = np.linalg.norm(delta_mat, axis=1, keepdims=True)
#         # Preserve pre-clip norms for the magnitude penalty. Otherwise the clip
#         # below compresses the top tail to SERVER_CLIP_BOUND and hides scaling
#         # attackers from `norm_penalty`.
#         raw_norms = client_norms.squeeze(-1).copy()
#         median_norm = float(np.median(client_norms))
#         mad_norm = float(np.median(np.abs(client_norms - median_norm)))

#         # Class-count-adaptive norm-clip MAD multiplier.
#         # rho = log10(C / 10).  As C grows, the standardised honest-client
#         # norm distribution tightens, so a smaller multiplier still covers
#         # >84% of honest updates while clipping scaling-based attackers
#         # earlier.
#         #   _mad_mult = 1.5 - 0.5 * rho      (C=10:1.50, C=100:1.00)
#         _rho = float(np.log10(max(_C / 10.0, 1.0)))
#         _mad_mult = 1.5 - 0.5 * _rho
#         SERVER_CLIP_BOUND = max(median_norm + _mad_mult * mad_norm, 1.0)

#         scale_factors = np.minimum(1.0, SERVER_CLIP_BOUND / (client_norms + 1e-8))
#         delta_mat = delta_mat * scale_factors

#         vec_mat = global_vec + delta_mat
#         actual_norms = np.linalg.norm(delta_mat, axis=1)

#         try:
#             logger.info("Robust-Soft clip: median={:.2f}, mad={:.2f}, bound={:.2f}, max_norm={:.2f}".format(
#                 median_norm, mad_norm, SERVER_CLIP_BOUND, float(np.max(client_norms))))
#         except Exception:
#             pass
#         # ==========================================================

#         Z = self._project_update(delta_mat)
#         Z_hat = self._robust_normalize(Z)

#         dev_scores, time_scores = self._update_history_and_scores(Z_hat, g_user_indices)

#         dev_z = self._robust_zscore(dev_scores)
#         time_z = self._robust_zscore(time_scores)

#         # ==========================================================
#         # Nonlinear magnitude penalty computed from pre-clip norms, so clipping
#         # cannot hide scaling attacks from the anomaly score.
#         # ==========================================================
#         norm_z = self._robust_zscore(raw_norms)
#         # 鐢?1.5 娆℃柟锛堟寚鏁扮骇锛夋儵缃氬弻鍚戝ぇ灏忓紓甯革紝鎾曠牬鎶曞奖鏀诲嚮鑰呯殑浼
#         norm_penalty = np.abs(norm_z) ** 1.5

#         val_anomaly = self._validation_trust(client_models, global_model, device)
#         val_z = self._robust_zscore(val_anomaly) if np.any(val_anomaly > 0) else np.zeros_like(dev_z)
#         val_penalty = np.maximum(0.0, val_z)

#         # ==========================================================
#         # Signal A: Last-layer energy concentration (NEUP-inspired)
#         # Catches backdoor concentrated in classification head 鈥?invisible
#         # to random projection but high-precision for targeted attacks.
#         # ==========================================================
#         ll_z = self._last_layer_anomaly(client_models, global_model)

#         # ==========================================================
#         # Signal B: Pairwise cosine isolation
#         # Mean angular distance to all other clients 鈥?complements median
#         # deviation by catching attackers near the projected median.
#         # ==========================================================
#         iso_z = self._pairwise_isolation(Z)  # use projected space (128-d) for efficiency

#         alpha = float(self.history_weight)

#         # Class-count-driven signal weights (paper: w = phi(C)).
#         # Rationale: more classes => backdoor must rewrite a sharper fraction
#         # of the classification head => last-layer energy concentration and
#         # pairwise isolation signals have higher SNR.  The functional forms
#         # sqrt and x^0.3 are chosen so that:
#         #   C=10  -> (_ll_w, _iso_w) 鈮?(0.50, 0.40)   [EMNIST / CIFAR-10 / FMNIST]
#         #   C=100 -> (_ll_w, _iso_w) 鈮?(1.58, 0.80)   [CIFAR-100]
#         # and intermediate / future C values get reasonable interpolation
#         # without per-dataset hand-tuning.
#         # _C already computed at exec entry and cached in self._last_num_classes.
#         _ll_w = 0.5 * np.sqrt(_C / 10.0)
#         _iso_w = 0.4 * (_C / 10.0) ** 0.3

#         combined_scores = (
#                 (1.0 - alpha) * dev_z
#                 + alpha * time_z
#                 + self.norm_weight * norm_penalty
#                 + self.val_weight * val_penalty
#                 + _ll_w * ll_z  # last-layer anomaly
#                 + _iso_w * iso_z  # cosine isolation
#         )

#         # ==========================================================
#         # Cascade hard-kill: if ANY single signal has z-score exceeding
#         # CASCADE_KILL_Z, that client is immediately hard-killed before
#         # Tukey thresholding.  Prevents signal dilution 鈥?a clear outlier
#         # on one dimension cannot hide by being normal on others.
#         # ==========================================================
#         # Cascade threshold fixed at 3.0 across all C. The previous 4.0 fence
#         # let attackers with norm_z = 3.4-3.9 slip through (observed on
#         # CIFAR-10 + cosine_constrained, where two adversaries kept ~18%
#         # aggregation weight each, driving BA to 15-20% in early rounds).
#         # Lowering to 3.0 closes that gap while the num_adv cap below
#         # bounds false positives to at most num_adv clients.
#         CASCADE_KILL_Z = 3.0
#         cascade_kill = np.zeros(n_clients, dtype=bool)
#         # Only norm_z is used for independent cascade hard-kill. Last-layer and
#         # validation-trust signals can be large for honest non-IID clients, so
#         # they contribute to the soft score but are not used as independent
#         # hard-kill triggers.
#         #
#         # Cascade-kill uses only observable signal statistics 鈥?no oracle.
#         # The `magnitude_floor` in `_robust_zscore` prevents MAD collapse on
#         # tight honest distributions from inflating routine deviations.
#         for sig_name, sig_vals in [("norm", norm_z)]:
#             kills = sig_vals > CASCADE_KILL_Z
#             if np.any(kills):
#                 cascade_kill |= kills
#         joint_kill = (norm_z > 2.5) & ((iso_z > 2.5) | (ll_z > 2.5) | (val_anomaly > 0.25))
#         if np.any(joint_kill):
#             cascade_kill |= joint_kill
#         # Cap cascade-kill count at num_adv (Byzantine-robust assumption).
#         if int(np.sum(cascade_kill)) > self.num_adv:
#             cand = np.where(cascade_kill)[0]
#             kill_score = norm_z[cand] + iso_z[cand] + ll_z[cand] + val_anomaly[cand]
#             keep = cand[np.argsort(kill_score)[-self.num_adv:]]
#             new_cascade = np.zeros_like(cascade_kill)
#             new_cascade[keep] = True
#             cascade_kill = new_cascade
#         # Expose cascade-kill count separately from Tukey hard-mask count for
#         # diagnostics. The trainer uses _last_hard_mask_count, which includes
#         # both Tukey hard masks and cascade kills, to trigger boosted rescue.
#         self._last_cascade_kill_count = int(np.sum(cascade_kill))
#         if np.any(cascade_kill):
#             try:
#                 logger.info("Robust-Soft cascade-kill on 'norm': clients {} (z={})".format(
#                     list(np.where(cascade_kill)[0]),
#                     [round(float(norm_z[j]), 2) for j in np.where(cascade_kill)[0]]))
#             except Exception:
#                 pass

#         net_freq = self._compute_weights(combined_scores, current_num_dps)

#         # Apply cascade kills on top of Tukey weighting
#         if np.any(cascade_kill):
#             net_freq[cascade_kill] = 0.0
#             freq_sum = float(net_freq.sum())
#             if freq_sum > 1e-9:
#                 net_freq = net_freq / freq_sum
#             # Include cascade kills in _last_hard_mask_count so downstream
#             # logging and rescue gating see the full set of zero-weighted
#             # clients.
#             self._last_hard_mask_count = max(
#                 getattr(self, '_last_hard_mask_count', 0),
#                 int(np.sum(cascade_kill)))


#         nq25 = float(np.percentile(actual_norms, 25))
#         nq75 = float(np.percentile(actual_norms, 75))
#         norm_iqr = nq75 - nq25
#         med_norm = float(np.median(actual_norms))
#         dps_signal = _safe_num_dps(current_num_dps, n_clients)
#         dps_q80 = float(np.percentile(dps_signal, 80)) if len(dps_signal) > 0 else 0.0
#         dps_med = float(np.median(dps_signal)) if len(dps_signal) > 0 else 0.0
#         high_dps = dps_signal >= max(dps_q80, 1.50 * dps_med, 1.0)
#         fl_round = kwargs.get("fl_round", None)
#         total_fl_round = kwargs.get("total_fl_round", None)
#         try:
#             train_progress = float(fl_round) / max(float(total_fl_round), 1.0)
#         except Exception:
#             train_progress = 0.0
#         late_stage = train_progress >= 0.75
#         mag_iqr_floor = 0.05 * abs(med_norm)  # 5% of typical norm
#         # Small-norm guard using an extreme-outlier Tukey fence. The wider
#         # lower-tail fence avoids rejecting benign low-magnitude updates when
#         # the honest cohort has a very tight norm distribution, while still
#         # blocking clients that deliberately scale updates far below Q25.
#         small_norm_fence = max(nq25 - 2.0 * max(norm_iqr, 0.1, mag_iqr_floor), 0.0)
#         small_norm_kill = actual_norms < small_norm_fence
#         # Absolute ratio guard for silent attackers: require a small-norm
#         # candidate to be clearly below the honest cluster in both IQR and
#         # median-relative terms before hard rejection.
#         if med_norm > 1e-9:
#             ratio_guard = actual_norms < 0.65 * med_norm
#             small_norm_kill = small_norm_kill & ratio_guard
#         # Cap norm-floor kills at num_adv as well.
#         if int(np.sum(small_norm_kill)) > self.num_adv:
#             cand = np.where(small_norm_kill)[0]
#             # Keep the num_adv SMALLEST-norm ones (furthest below fence)
#             keep = cand[np.argsort(actual_norms[cand])[:self.num_adv]]
#             new_sk = np.zeros_like(small_norm_kill)
#             new_sk[keep] = True
#             small_norm_kill = new_sk

#         if np.any(small_norm_kill):
#             net_freq[small_norm_kill] = 0.0
#             self._last_hard_mask_count = max(
#                 getattr(self, '_last_hard_mask_count', 0),
#                 int(np.sum(small_norm_kill | cascade_kill)))
#             try:
#                 logger.info("Robust-Soft norm-floor kill: fence={:.3f}, killed clients {} (norms={})".format(
#                     small_norm_fence,
#                     list(np.where(small_norm_kill)[0]),
#                     [round(float(actual_norms[i]), 3) for i in np.where(small_norm_kill)[0]]))
#             except Exception:
#                 pass
#             freq_sum = float(net_freq.sum())
#             if freq_sum > 1e-9:
#                 net_freq = net_freq / freq_sum

#         stealth_small_norm_kill = np.zeros_like(cascade_kill)
#         if med_norm > 1e-9:
#             stealth_small_norm_kill = (actual_norms < 0.60 * med_norm) & ((ll_z > 3.5) | ((ll_z > 2.5) & (val_anomaly > 0.25)))
#             if late_stage:
#                 stealth_small_norm_kill = stealth_small_norm_kill | (
#                         (actual_norms < 0.75 * med_norm) & ((ll_z > 2.5) | (val_anomaly > 0.25)) & high_dps
#                 )
#             if int(np.sum(stealth_small_norm_kill)) > self.num_adv:
#                 cand = np.where(stealth_small_norm_kill)[0]
#                 stealth_score = ll_z[cand] + val_anomaly[cand] + np.maximum(0.0, -norm_z[cand])
#                 keep = cand[np.argsort(stealth_score)[-self.num_adv:]]
#                 new_stealth = np.zeros_like(stealth_small_norm_kill)
#                 new_stealth[keep] = True
#                 stealth_small_norm_kill = new_stealth
#             if np.any(stealth_small_norm_kill):
#                 net_freq[stealth_small_norm_kill] = 0.0
#                 self._last_hard_mask_count = max(
#                     getattr(self, '_last_hard_mask_count', 0),
#                     int(np.sum(stealth_small_norm_kill | small_norm_kill | cascade_kill)))
#                 try:
#                     logger.info("Robust-Soft stealth-norm kill: clients {} (norms={}, ll_z={})".format(
#                         list(np.where(stealth_small_norm_kill)[0]),
#                         [round(float(actual_norms[i]), 3) for i in np.where(stealth_small_norm_kill)[0]],
#                         [round(float(ll_z[i]), 2) for i in np.where(stealth_small_norm_kill)[0]]))
#                 except Exception:
#                     pass
#                 freq_sum = float(net_freq.sum())
#                 if freq_sum > 1e-9:
#                     net_freq = net_freq / freq_sum

#         late_stealth_kill = np.zeros_like(cascade_kill)
#         if med_norm > 1e-9:
#             late_stealth_kill = high_dps & (
#                     ((ll_z > 4.0) & (actual_norms < 0.75 * med_norm) & ((iso_z > 1.0) | (val_anomaly > 0.25)))
#                     | ((ll_z > 2.5) & (actual_norms < 0.60 * med_norm))
#             )
#             late_stealth_kill = late_stealth_kill & (~cascade_kill) & (~small_norm_kill) & (~stealth_small_norm_kill)
#             if int(np.sum(late_stealth_kill)) > self.num_adv:
#                 cand = np.where(late_stealth_kill)[0]
#                 stealth_score = ll_z[cand] + np.maximum(0.0, dps_signal[cand] / max(dps_med, 1.0) - 1.0)
#                 keep = cand[np.argsort(stealth_score)[-self.num_adv:]]
#                 new_late_stealth = np.zeros_like(late_stealth_kill)
#                 new_late_stealth[keep] = True
#                 late_stealth_kill = new_late_stealth
#             if np.any(late_stealth_kill):
#                 net_freq[late_stealth_kill] = 0.0
#                 self._last_hard_mask_count = max(
#                     getattr(self, '_last_hard_mask_count', 0),
#                     int(np.sum(late_stealth_kill | stealth_small_norm_kill | small_norm_kill | cascade_kill)))
#                 try:
#                     logger.info("Robust-Soft late-stealth kill: clients {} (dps={}, norms={}, ll_z={})".format(
#                         list(np.where(late_stealth_kill)[0]),
#                         [int(dps_signal[i]) for i in np.where(late_stealth_kill)[0]],
#                         [round(float(actual_norms[i]), 3) for i in np.where(late_stealth_kill)[0]],
#                         [round(float(ll_z[i]), 2) for i in np.where(late_stealth_kill)[0]]))
#                 except Exception:
#                     pass
#                 freq_sum = float(net_freq.sum())
#                 if freq_sum > 1e-9:
#                     net_freq = net_freq / freq_sum

#         suspicious_cap = (norm_z > 2.5) | (ll_z > 3.0) | (iso_z > 3.0) | (val_anomaly > 0.75)
#         multi_signal_cap = (
#                 ((norm_z > 2.0) & ((ll_z > 1.0) | (iso_z > 1.0) | (val_anomaly > 0.25)))
#                 | ((norm_z > 2.5) & ((ll_z > 0.25) | (iso_z > 0.25) | (val_anomaly > 0.0)))
#                 | ((norm_z > -0.5) & (ll_z > 2.5) & ((iso_z > 1.5) | (val_anomaly > 0.25)))
#         )
#         late_stealth_cap = high_dps & (
#                 (ll_z > 2.0)
#                 | ((ll_z > 1.5) & ((iso_z > 1.0) | (val_anomaly > 0.25)))
#                 | ((actual_norms < 0.80 * max(med_norm, 1e-8)) & (ll_z > 1.0))
#         )
#         if late_stage:
#             late_stealth_cap = late_stealth_cap | (
#                     high_dps & (
#                         (ll_z > 1.25)
#                         | ((ll_z > 1.0) & ((iso_z > 0.75) | (dev_z > 0.25) | (actual_norms < 1.10 * max(med_norm, 1e-8))))
#                     )
#             )
#         extreme_dps = dps_signal >= max(dps_q80, 1.35 * max(dps_med, 1.0), 1.0)
#         high_dps_norm_cap = (train_progress >= 0.15) & extreme_dps & (norm_z > 1.50) & ((ll_z > 0.50) | (dev_z > 0.25) | (iso_z > 0.75) | (val_anomaly > 0.25))
#         hard_zero = cascade_kill | small_norm_kill | stealth_small_norm_kill | late_stealth_kill
#         high_dps_norm_kill = high_dps_norm_cap & (~hard_zero)
#         hard_budget = max(0, int(self.num_adv) - int(np.sum(hard_zero)))
#         if int(np.sum(high_dps_norm_kill)) > hard_budget:
#             cand = np.where(high_dps_norm_kill)[0]
#             kill_score = norm_z[cand] + ll_z[cand] + iso_z[cand] + dev_z[cand] + val_anomaly[cand]
#             keep = cand[np.argsort(kill_score)[-hard_budget:]] if hard_budget > 0 else np.array([], dtype=int)
#             new_high_dps_norm_kill = np.zeros_like(high_dps_norm_kill)
#             new_high_dps_norm_kill[keep] = True
#             high_dps_norm_kill = new_high_dps_norm_kill
#         if np.any(high_dps_norm_kill):
#             self._last_hard_mask_count = max(
#                 getattr(self, '_last_hard_mask_count', 0),
#                 int(np.sum(hard_zero | high_dps_norm_kill)))
#             try:
#                 logger.info("Robust-Soft high-dps norm kill: clients {} (dps={}, norm_z={}, ll_z={}, iso_z={})".format(
#                     list(np.where(high_dps_norm_kill)[0]),
#                     [int(dps_signal[i]) for i in np.where(high_dps_norm_kill)[0]],
#                     [round(float(norm_z[i]), 2) for i in np.where(high_dps_norm_kill)[0]],
#                     [round(float(ll_z[i]), 2) for i in np.where(high_dps_norm_kill)[0]],
#                     [round(float(iso_z[i]), 2) for i in np.where(high_dps_norm_kill)[0]]))
#             except Exception:
#                 pass
#         share_caps = np.full_like(net_freq, 0.15, dtype=np.float32)
#         share_caps[suspicious_cap] = np.minimum(share_caps[suspicious_cap], 0.10)
#         share_caps[multi_signal_cap] = np.minimum(share_caps[multi_signal_cap], 0.075)
#         share_caps[high_dps_norm_cap] = np.minimum(share_caps[high_dps_norm_cap], 0.075)
#         share_caps[late_stealth_cap] = np.minimum(share_caps[late_stealth_cap], 0.075)
#         if late_stage:
#             share_caps[late_stealth_cap] = np.minimum(share_caps[late_stealth_cap], 0.05)
#         hard_zero = hard_zero | high_dps_norm_kill
#         share_caps[hard_zero] = 0.0
#         net_freq[hard_zero] = 0.0
#         cap_sum = float(np.sum(share_caps))
#         if cap_sum > 1e-9 and cap_sum < 1.0:
#             share_caps = share_caps / cap_sum
#         for _ in range(max(1, 2 * len(net_freq))):
#             over = net_freq > (share_caps + 1e-9)
#             if not np.any(over):
#                 break
#             excess = float(np.sum(net_freq[over] - share_caps[over]))
#             net_freq[over] = share_caps[over]
#             receivers = (~over) & (~hard_zero) & (net_freq < (share_caps - 1e-9))
#             recv_sum = float(np.sum(net_freq[receivers]))
#             if recv_sum <= 1e-9:
#                 break
#             net_freq[receivers] += excess * (net_freq[receivers] / recv_sum)
#         net_freq[hard_zero] = 0.0
#         freq_sum = float(np.sum(net_freq))
#         if freq_sum > 1e-9:
#             net_freq = net_freq / freq_sum


#         if np.sum(net_freq) < 1e-9:
#             n = len(net_freq)
#             if n == 0:
#                 return [global_model], [1.0]

#             excluded = small_norm_kill | cascade_kill
#             survivors = np.where(~excluded)[0]
#             if len(survivors) == 0:
#                 # Relax the harder filter first 鈥?still prefer non-attackers.
#                 survivors = np.where(~cascade_kill)[0]
#             if len(survivors) == 0:
#                 survivors = np.arange(n)
#             # Pick the survivor whose clipped update norm is closest to the
#             # median 鈥?the most "typical" honest update.
#             med = float(np.median(actual_norms[survivors]))
#             pick = int(survivors[np.argmin(np.abs(actual_norms[survivors] - med))])
#             net_freq = np.zeros_like(net_freq)
#             net_freq[pick] = 1.0
#             try:
#                 logger.info("Robust-Soft safe-fallback: all clients zero-weighted; "
#                             "retained median-norm survivor {} (norm={:.3f})".format(
#                     pick, float(actual_norms[pick])))
#             except Exception:
#                 pass

#         risk_signal = (
#                 self.norm_weight * norm_penalty
#                 + self.val_weight * val_penalty
#                 + _ll_w * ll_z
#                 + _iso_w * iso_z
#         )
#         self._last_soft_risk_score = float(np.sum(net_freq * np.maximum(0.0, risk_signal)))
#         agg_delta = np.average(delta_mat, axis=0, weights=net_freq)
#         med_actual_norm = float(np.median(actual_norms)) if len(actual_norms) > 0 else 0.0
#         self._last_aggregate_norm_ratio = float(np.linalg.norm(agg_delta) / max(med_actual_norm, 1e-8))

#         try:
#             logger.info(f"Robust-Soft Weights: {[round(float(w), 4) for w in net_freq]}")
#             logger.info("Robust-Soft risk: soft={:.3f}, agg_norm_ratio={:.3f}".format(
#                 self._last_soft_risk_score, self._last_aggregate_norm_ratio))
#             logger.info("Robust-Soft signals: dev_z={}, norm_z={}, ll_z={}, iso_z={}".format(
#                 [round(float(v), 2) for v in dev_z],
#                 [round(float(v), 2) for v in norm_z],
#                 [round(float(v), 2) for v in ll_z],
#                 [round(float(v), 2) for v in iso_z]))
#             if self._val_loader is not None:
#                 logger.info(
#                     "Robust-Soft val-trust anomaly: {}".format(
#                         [round(float(a), 4) for a in val_anomaly]
#                     )
#                 )
#         except Exception:
#             pass

#         aggregated_weights = np.average(vec_mat, axis=0, weights=net_freq).astype(np.float32)


#         aggregated_model = copy.deepcopy(global_model)
#         load_model_weight(aggregated_model, torch.from_numpy(aggregated_weights).to(device))
#         aggregate_bn_buffers(aggregated_model, client_models, net_freq)

#         neo_net_list = [aggregated_model]
#         neo_net_freq = [1.0]

#         return neo_net_list, neo_net_freq

class RobustSoftDefense(Defense):
    """
    4鏈?6鏃ュ浠藉憿
    
    Two-stage robust soft-weighted defense for Federated Learning.

    Stage I 鈥?Multi-view anomaly-aware aggregation:
      1) Update extraction + robust norm clipping + JL projection + robust normalization.
      2) Three-view risk signals: Geometric (norm + isolation), Temporal (deviation + history),
         Functional (validation behaviour + last-layer energy concentration).
      3) Cascade-guarded Tukey soft-weighting for final aggregation.
    Stage II 鈥?Post-aggregation clean rescue (implemented in fl_trainer.py).
    """

    def __init__(self, num_workers, num_adv=1, history_weight=0.5, proj_dim=128, beta=3.0, max_history=10, proj_seed=None,
                 val_loader=None, val_max_samples=256, val_weight=1.0, norm_weight=1.0,
                 use_geometric=True, use_temporal=True, use_functional=True, use_hard_guard=True,
                 extra_signal_weight=0.0,
                 dataset=None,
                 *args, **kwargs):
        # 缁ф壙鍩虹被锛岄槻姝㈡鏋朵紶鍙傛姤閿?
        super(RobustSoftDefense, self).__init__(*args, **kwargs)

        # Dataset identifier (lower-cased). ONLY used to gate CIFAR-100
        # specific tightening; other datasets follow the original behaviour
        # exactly. None / unknown strings fall through to the default path.
        self._dataset_lc = str(dataset).lower() if dataset is not None else ""

        self.num_workers = num_workers
        # num_adv: assumed upper bound on Byzantine clients per round, exactly
        # like Krum / Multi-Krum / Bulyan. This is a HYPERPARAMETER known to
        # the defender ahead of time (stated in threat model), NOT an online
        # oracle that tells us which rounds are under attack. We use it purely
        # to cap the total number of clients that can be *hard*-masked in any
        # single round, which bounds collateral damage on honest rounds while
        # preserving attack-round capability. Soft weighting is unaffected.
        self.num_adv = int(max(1, num_adv))
        self.history_weight = history_weight  # alpha in paper
        self.proj_dim = proj_dim
        self.beta = beta  # legacy; reserved for future non-linear score transforms
        self.max_history = int(max_history) if max_history is not None else None
        self._proj_matrix = None

        # Projection seed: deterministic constant by design, NOT drawn from
        # any global RNG.
        #
        # Previous iterations of this code used (a) torch.randint or (b)
        # np.random.randint inside __init__, both of which advance ONE global
        # RNG stream by exactly one step but ONLY for the robust-soft branch.
        # That silently desynchronised robust-soft's RNG stream from every
        # baseline's stream under the same --seed, contaminating paired
        # comparisons (client sampling / data augmentation / PGD noise all
        # differ by one step afterwards).
        #
        # Using a fixed constant keeps the projection matrix fully reproducible
        # under --seed while leaving BOTH the numpy and torch global streams
        # untouched. The `proj_seed` ctor argument is still honoured for
        # ablation studies that explicitly want to vary the projection basis.
        if proj_seed is not None:
            self._proj_seed = int(proj_seed)
        else:
            self._proj_seed = 20240501  # arbitrary constant; do not touch RNG
        # History EMA of normalized update direction per client; pruned LRU-style
        # whenever it exceeds max_history * num_workers entries.
        self._history_ema = {}
        self._history_touch = {}  # uid -> monotonic counter for LRU pruning
        self._history_tick = 0

        self._val_loader = val_loader
        self.val_max_samples = int(val_max_samples)
        self.val_weight = float(val_weight)
        self.norm_weight = float(norm_weight)
        self.use_geometric = bool(use_geometric)
        self.use_temporal = bool(use_temporal)
        self.use_functional = bool(use_functional)
        self.use_hard_guard = bool(use_hard_guard)
        self.extra_signal_weight = float(extra_signal_weight)
        self._val_data = None  # lazily cached (x, y) tensors on device

    def _ensure_projection(self, dim_in):
        if self._proj_matrix is None or self._proj_matrix.shape[0] != dim_in:
            rng = np.random.default_rng(seed=self._proj_seed)
            self._proj_matrix = rng.standard_normal(size=(dim_in, self.proj_dim)).astype(np.float32)
            self._proj_matrix /= np.sqrt(self.proj_dim)

    def _project_update(self, vecs):
        dim_in = vecs.shape[1]
        self._ensure_projection(dim_in)
        return vecs @ self._proj_matrix

    @staticmethod
    def _robust_normalize(Z, eps=1e-8):
        if Z.size == 0:
            return Z
        med = np.median(Z, axis=0, keepdims=True)
        mad = np.median(np.abs(Z - med), axis=0, keepdims=True)
        # Intentional: NO per-column floor. When a projection column has
        # near-zero MAD (all clients tied on that dim), `1/(mad+eps)` amplifies
        # that dim by ~1e8 and row-L2 normalization saturates on it. This is
        # the mechanism that makes dev_scores discriminative 鈥?attackers'
        # deviations on "consensus dims" get magnified. Adding a floor here
        # flattens dev_z to ~卤0.1 and eliminates the signal.
        Z_hat = (Z - med) / (mad + eps)

        norms = np.linalg.norm(Z_hat, axis=1, keepdims=True)
        norms = np.maximum(norms, eps)
        return Z_hat / norms

    def _update_history_and_scores(self, Z_hat, g_user_indices, eps=1e-8):
        n_clients = Z_hat.shape[0]
        if n_clients == 0:
            return np.array([]), np.array([])

        center = np.median(Z_hat, axis=0, keepdims=True)
        dev_scores = np.linalg.norm(Z_hat - center, axis=1)

        time_scores = np.zeros(n_clients, dtype=np.float32)
        momentum = 0.8

        for i, uid in enumerate(g_user_indices):
            cur_dir = Z_hat[i]

            if uid not in self._history_ema:
                time_scores[i] = 0.0
                self._history_ema[uid] = cur_dir.copy()
            else:
                hist_dir = self._history_ema[uid]
                h_norm = np.linalg.norm(hist_dir) + eps
                c_norm = np.linalg.norm(cur_dir) + eps
                cos_sim = float(np.dot(hist_dir, cur_dir) / (h_norm * c_norm))
                cos_sim = np.clip(cos_sim, -1.0, 1.0)
                time_scores[i] = 1.0 - cos_sim

                updated_hist = momentum * hist_dir + (1.0 - momentum) * cur_dir
                self._history_ema[uid] = updated_hist / (np.linalg.norm(updated_hist) + eps)

            # Touch LRU record
            self._history_tick += 1
            self._history_touch[uid] = self._history_tick

        # LRU prune: cap total entries at max_history * num_workers so the dict
        # does not grow unbounded in fixed-pool regimes with many distinct uids.
        if self.max_history is not None:
            cap = max(self.max_history * max(self.num_workers, 1), 1)
            if len(self._history_ema) > cap:
                # drop the oldest (smallest touch tick) entries
                to_drop = len(self._history_ema) - cap
                victims = sorted(self._history_touch.items(), key=lambda kv: kv[1])[:to_drop]
                for uid, _ in victims:
                    self._history_ema.pop(uid, None)
                    self._history_touch.pop(uid, None)

        return dev_scores, time_scores

    @staticmethod
    def _robust_zscore(x, eps=1e-8):
        if x.size == 0:
            return x
        med = np.median(x)
        dev = np.abs(x - med)
        mad = np.median(dev)
        # Use 95th-percentile of deviations (not max) for the floor so that a
        # single extreme outlier cannot inflate the scale and self-protect.
        # Old: 0.05 * max(dev) 鈥?attacker norm=240 鈫?scale=11.8 (24脳 MAD).
        # New: 0.05 * p95(dev) 鈥?attacker excluded 鈫?scale stays near MAD.
        p95_dev = float(np.percentile(dev, 95)) if len(dev) >= 3 else float(np.max(dev))
        # Magnitude floor: scale must be at least 2% of |median|.
        # Without this, when honest clients produce very consistent norms
        # (e.g. non-attack round, MAD ~ 0.06, median ~ 10), a routine 0.4
        # deviation inflates to z ~ 7 and falsely triggers cascade-kill.
        # Tying the floor to the value magnitude keeps z bounded by roughly
        # 50 / 2% = 50 for the largest possible "still-honest" deviation,
        # forcing cascade-kill (z > 4) to require a ~8% away-from-median gap.
        # Attackers with norm = 15x median are obviously still caught because
        # their z-score reaches hundreds regardless of the floor.
        magnitude_floor = 0.02 * float(np.abs(med))
        scale = max(mad, 0.05 * p95_dev, magnitude_floor, eps)
        return (x - med) / scale

    # ------------------------------------------------------------------
    # Signal A: Last-layer energy concentration (NEUP-inspired)
    # ------------------------------------------------------------------
    @staticmethod
    def _find_last_linear(module):
        """Locate the final nn.Linear by module-tree order."""
        last = None
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                last = m
        return last

    def _last_layer_anomaly(self, client_models, global_model):
        """Measure how concentrated each client's update energy is in the
        final classification layer.  A backdoor attack must heavily alter the
        rows corresponding to the target class, producing a measurable spike
        that random projection misses.

        Returns per-client z-scores (higher = more concentrated = suspicious).
        """
        n = len(client_models)
        g_linear = self._find_last_linear(global_model)
        if g_linear is None:
            return np.zeros(n, dtype=np.float32)
        g_w = g_linear.weight.detach().cpu().numpy().astype(np.float32)
        g_b = (g_linear.bias.detach().cpu().numpy().astype(np.float32)
               if g_linear.bias is not None else None)
        C = g_w.shape[0]

        ratios = np.ones(n, dtype=np.float32)
        for i, cm in enumerate(client_models):
            c_linear = self._find_last_linear(cm)
            if c_linear is None:
                continue
            c_w = c_linear.weight.detach().cpu().numpy().astype(np.float32)
            dW = c_w - g_w
            energy = (dW ** 2).sum(axis=1)
            if g_b is not None and c_linear.bias is not None:
                dB = (c_linear.bias.detach().cpu().numpy().astype(np.float32)
                      - g_b)
                energy += dB ** 2
            total = float(energy.sum())
            if total < 1e-12:
                continue
            # max-to-uniform ratio: 1.0 = perfectly uniform, C = single-class
            ratios[i] = float(np.max(energy / total)) * C

        return np.maximum(0.0, self._robust_zscore(ratios)).astype(np.float32)

    # ------------------------------------------------------------------
    # Signal B: Pairwise cosine isolation
    # ------------------------------------------------------------------
    def _pairwise_isolation(self, delta_mat, eps=1e-8):
        """Mean angular distance of each client to every other.
        An attacker pushing in a unique direction has high isolation,
        complementing the median-deviation signal.
        """
        n = delta_mat.shape[0]
        if n <= 2:
            return np.zeros(n, dtype=np.float32)
        norms = np.linalg.norm(delta_mat, axis=1, keepdims=True)
        norms = np.maximum(norms, eps)
        normed = (delta_mat / norms).astype(np.float32)
        cos_sim = normed @ normed.T
        np.clip(cos_sim, -1.0, 1.0, out=cos_sim)
        cos_dist = 1.0 - cos_sim
        np.fill_diagonal(cos_dist, 0.0)
        isolation = cos_dist.sum(axis=1) / max(n - 1, 1)
        return np.maximum(0.0, self._robust_zscore(isolation)).astype(np.float32)

    def _compute_weights(self, scores, num_dps, eps=1e-8):
        scores = np.asarray(scores, dtype=np.float32)
        dps = _safe_num_dps(num_dps, len(scores))
        # Tukey-cap num_dps so an attacker that claims an inflated shard size
        # cannot ride `base_freq` past the score penalty. The cap is generous
        # (Q75 + 1.5 * IQR with IQR floor of 1.0 sample), so it virtually never
        # fires on honest non-IID clients 鈥?in practice only triggers on
        # adversaries submitting shards > ~1.5x the honest upper quartile.
        if len(dps) >= 4:
            dq25 = float(np.percentile(dps, 25))
            dq75 = float(np.percentile(dps, 75))
            d_iqr = dq75 - dq25
            dps_cap = dq75 + 1.5 * max(d_iqr, 1.0)
            dps = np.minimum(dps, dps_cap)
        base_freq = dps / np.maximum(dps.sum(), eps)

        q25 = float(np.percentile(scores, 25))
        q75 = float(np.percentile(scores, 75))
        iqr = q75 - q25

        # 馃毃 淇敼鐐?2锛氭敹绱?Tukey 寮傚父妫€娴嬮棬妲?
        # 浠庢瀬绔殑 3.0 IQR 闄嶄负鏍囧噯鐨?1.5 IQR锛屼笅鐣屽厹搴曚粠 0.5 闄嶄负 0.3
        # CIFAR-100 杩涗竴姝ユ敹绱э紙hard 1.0*IQR / soft 0.25*IQR / floor 0.2锛夛細
        # 100 绫讳换鍔′笅 combined_scores 鐨勫熬閮ㄦ洿鎵侊紝鍘?1.5/0.5 闃堝€间細璁╀腑绛?
        # 鍋忕鐨勬敾鍑昏€呮紡缃戙€傚叾浠栨暟鎹泦淇濇寔鍘?1.5 / 0.5 / 0.3銆?
        if getattr(self, "_dataset_lc", "") == "cifar100":
            _hard_mult, _soft_mult, _iqr_floor = 1.0, 0.25, 0.2
        else:
            _hard_mult, _soft_mult, _iqr_floor = 1.5, 0.5, 0.3
        hard_thresh = q75 + _hard_mult * max(iqr, _iqr_floor)
        # 杞儵缃氶棬妲涗粠 1.5 闄嶄负 0.5锛屽彧瑕佺◢寰亸绂诲ぇ閮ㄩ槦灏卞紑濮嬮檷鏉?
        soft_thresh = q75 + _soft_mult * max(iqr, _iqr_floor)

        hard_mask = scores > hard_thresh
        soft_mask = (scores > soft_thresh) & (~hard_mask)
        # Cap hard-mask count at `num_adv` (standard Byzantine-robust assumption,
        # e.g. Krum / Multi-Krum / Bulyan all rely on f). This bounds honest-round
        # collateral damage: even if `num_adv` honest outliers exceed hard_thresh
        # (e.g. extreme non-IID clients), at most `num_adv` can be zeroed out.
        # Candidates beyond the top-`num_adv` by score are demoted to soft_mask.
        n_hard_candidates = int(np.sum(hard_mask))
        if n_hard_candidates > self.num_adv:
            # Keep only the top-num_adv candidates in hard_mask (highest scores)
            candidate_idx = np.where(hard_mask)[0]
            keep_top = candidate_idx[np.argsort(scores[candidate_idx])[-self.num_adv:]]
            new_hard_mask = np.zeros_like(hard_mask)
            new_hard_mask[keep_top] = True
            # Demoted candidates still suspicious 鈫?move to soft_mask
            demoted = hard_mask & ~new_hard_mask
            soft_mask = soft_mask | demoted
            hard_mask = new_hard_mask
        self._last_hard_mask_count = int(np.sum(hard_mask))

        weights = base_freq.copy()

        if np.any(hard_mask):
            weights[hard_mask] = 0.0

        if np.any(soft_mask):
            span = max(hard_thresh - soft_thresh, eps)
            over = np.clip((scores[soft_mask] - soft_thresh) / span, 0.0, 1.0)
            # Tightened: soft-zone attackers now keep at most 20% of base weight
            # (previously 50%). Linearly decays to 0% as score approaches hard fence.
            factor = 0.2 - 0.2 * over
            weights[soft_mask] = weights[soft_mask] * factor

        total = float(weights.sum())
        if total < eps:
            # All clients got zero weight (every score past the hard fence).
            # Returning uniform here would resurrect the hard-masked attackers,
            # so only redistribute across non-hard-masked survivors.
            survivors_mask = ~hard_mask
            if np.any(survivors_mask):
                w = base_freq * survivors_mask
                s = float(w.sum())
                if s > eps:
                    return w / s
            return np.ones_like(base_freq) / len(base_freq)
        return weights / total

    def _prepare_val_cache(self, device):
        if self._val_data is not None or self._val_loader is None:
            return
        xs, ys, collected = [], [], 0
        for x, y in self._val_loader:
            xs.append(x)
            ys.append(y)
            collected += x.size(0)
            if collected >= self.val_max_samples:
                break
        if len(xs) == 0:
            return
        x_cat = torch.cat(xs, dim=0)[: self.val_max_samples].to(device)
        y_cat = torch.cat(ys, dim=0)[: self.val_max_samples].to(device)
        self._val_data = (x_cat, y_cat)

    def _validation_trust(self, client_models, global_model, device):
        n = len(client_models)
        if self._val_loader is None:
            return np.zeros(n, dtype=np.float32)

        self._prepare_val_cache(device)
        if self._val_data is None:
            return np.zeros(n, dtype=np.float32)

        # Guard against unexpected failures (OOM, shape/BN mismatch, NaN
        # logits, etc.) so one broken client forward pass never crashes the
        # entire FL round. Returning zeros simply skips val-trust for this
        # round and lets the other anomaly signals do the work.
        try:
            return self._validation_trust_inner(client_models, global_model, device)
        except Exception as e:
            try:
                logger.warning("Robust-Soft _validation_trust failed ({}: {}); returning zeros".format(
                    type(e).__name__, e))
            except Exception:
                pass
            return np.zeros(n, dtype=np.float32)

    def _validation_trust_inner(self, client_models, global_model, device):
        n = len(client_models)
        x, y = self._val_data
        accs = np.zeros(n, dtype=np.float32)
        avg_probs_list = []

        with torch.no_grad():
            for i, cm in enumerate(client_models):
                was_training = cm.training
                cm.eval()
                try:
                    logits = cm(x)
                    probs = torch.softmax(logits, dim=1)
                    pred = logits.argmax(dim=1)
                    accs[i] = (pred == y).float().mean().item()
                    avg_probs_list.append(probs.mean(dim=0).detach().cpu().numpy().astype(np.float32))
                finally:
                    if was_training:
                        cm.train()

            was_training_g = global_model.training
            global_model.eval()
            try:
                logits_g = global_model(x)
                probs_g = torch.softmax(logits_g, dim=1)
                ref = probs_g.mean(dim=0).detach().cpu().numpy().astype(np.float32)
                pred_g = probs_g.argmax(dim=1)
                global_acc = (pred_g == y).float().mean().item()
            finally:
                if was_training_g:
                    global_model.train()

        eps = 1e-8
        avg_probs = np.stack(avg_probs_list, axis=0)
        ref = ref / max(float(ref.sum()), 1e-8)
        ref_safe = np.clip(ref, eps, 1.0)

        kl_scores = np.zeros(n, dtype=np.float32)
        for i in range(n):
            p = avg_probs[i]
            p = p / max(float(p.sum()), 1e-8)
            p_safe = np.clip(p, eps, 1.0)
            kl_scores[i] = float(np.sum(p_safe * (np.log(p_safe) - np.log(ref_safe))))

        acc_gap = np.maximum(0.0, float(global_acc) - accs).astype(np.float32)

        def _outlier_mask(scores, k_sigma, floor):
            med = float(np.median(scores))
            mad = float(np.median(np.abs(scores - med)))
            threshold = med + max(k_sigma * (mad / 0.6745), floor)
            return (scores > threshold).astype(np.float32)

        # 馃毃 淇敼鐐?4锛氶檷浣庨獙璇佷俊鍙风殑瑙﹀彂搴曠嚎涓庢晱鎰熷害
        # k_sigma 浠?5.0 闄嶈嚦 3.0锛宖loor 浠?0.05/0.03 闄嶈嚦 0.02
        # 馃毃 淇敼鐐?4b锛圕IFAR-100 閫傞厤锛夛細KL floor 鎸夌被鍒暟鑷€傚簲銆?
        # 10-class (EMNIST/CIFAR-10/FMNIST) 淇濇寔 0.02锛?00-class (CIFAR-100)
        # 缂╁埌 0.002锛屼娇鎵佸钩 softmax 涓嬬殑缁嗗井 KL 宸紓涔熻兘杩涘叆寮傚父鍒ゅ畾銆?
        num_classes = int(avg_probs.shape[1]) if avg_probs.ndim == 2 else 10
        kl_floor = 0.02 * (10.0 / max(num_classes, 1))
        kl_mask = _outlier_mask(kl_scores, k_sigma=3.0, floor=kl_floor)
        acc_mask = _outlier_mask(acc_gap, k_sigma=3.0, floor=0.02)

        # 鏀惧ぇ鐢变簬绮惧害涓嬮檷甯︽潵鐨勬儵缃氱郴鏁?(浠?10.0 鎻愬崌鍒?15.0)
        signal = kl_scores * kl_mask + 15.0 * acc_gap * acc_mask
        return signal.astype(np.float32)

    def exec(self, client_models, global_model, num_dps, g_user_indices, device, attack_round=False, *args, **kwargs):
        n_clients = len(client_models)
        if n_clients == 0:
            return [copy.deepcopy(global_model)], [1.0]
        if n_clients == 1:
            return [copy.deepcopy(client_models[0])], [1.0]
        current_num_dps = _safe_num_dps(num_dps, n_clients)

        global_vec = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        vectorize_nets = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models]
        vec_mat = np.stack(vectorize_nets, axis=0)

        delta_mat = vec_mat - global_vec

        # ==========================================================
        # 馃毃 淇敼鐐?1锛氭敹绱ц嚜閫傚簲 L2 鑼冩暟瑁佸壀杈圭晫
        # 浠?max(median_norm * 2.0, 1.0) 鍙樹负鏇寸揣瀵嗙殑 MAD 杈圭晫
        # ==========================================================
        client_norms = np.linalg.norm(delta_mat, axis=1, keepdims=True)
        # Preserve pre-clip norms for the magnitude penalty. Otherwise the clip
        # below compresses the top tail to SERVER_CLIP_BOUND and hides scaling
        # attackers from `norm_penalty`.
        raw_norms = client_norms.squeeze(-1).copy()
        median_norm = float(np.median(client_norms))
        mad_norm = float(np.median(np.abs(client_norms - median_norm)))

        # 鏀剁揣锛氫腑浣嶆暟 + 1.5 * MAD (涔嬪墠鏄洿鎺ヤ箻浠?2)
        # CIFAR-100 杩涗竴姝ユ敹绱у埌 median + 1.0 * MAD锛?00 绫讳换鍔′笅璇氬疄瀹㈡埛绔?
        # 鐨勬洿鏂拌寖鏁板垎甯冩洿闆嗕腑锛?.0 * MAD 宸茶兘瑕嗙洊 >84% 鐨勮瘹瀹炲鎴风锛屽悓鏃?
        # 鏇存棭鍦板帇鍒舵斁澶у瀷鍚庨棬鏀诲嚮鑰呫€傚叾浠栨暟鎹泦淇濇寔鍘?1.5 * MAD銆?
        _mad_mult = 1.0 if self._dataset_lc == "cifar100" else 1.5
        SERVER_CLIP_BOUND = max(median_norm + _mad_mult * mad_norm, 1.0)

        scale_factors = np.minimum(1.0, SERVER_CLIP_BOUND / (client_norms + 1e-8))
        delta_mat = delta_mat * scale_factors

        vec_mat = global_vec + delta_mat
        actual_norms = np.linalg.norm(delta_mat, axis=1)

        try:
            logger.info("Robust-Soft clip: median={:.2f}, mad={:.2f}, bound={:.2f}, max_norm={:.2f}".format(
                median_norm, mad_norm, SERVER_CLIP_BOUND, float(np.max(client_norms))))
        except Exception:
            pass
        # ==========================================================

        Z = self._project_update(delta_mat)
        Z_hat = self._robust_normalize(Z)

        dev_scores, time_scores = self._update_history_and_scores(Z_hat, g_user_indices)

        dev_z = self._robust_zscore(dev_scores)
        time_z = self._robust_zscore(time_scores)

        # ==========================================================
        # 馃毃 淇敼鐐?3锛氶潪绾挎€фā闀挎儵缃氾紙浣跨敤 pre-clip raw_norms锛?
        # 濡傛灉鐢ㄨ鍓悗鐨?actual_norms锛屽ぇ鑼冩暟鏀诲嚮鑰呯殑鑼冩暟浼氳鍘嬪埌
        # SERVER_CLIP_BOUND锛宯orm_penalty 鏃犳硶璇嗗埆 scaling attack銆?
        # ==========================================================
        norm_z = self._robust_zscore(raw_norms)
        # 鐢?1.5 娆℃柟锛堟寚鏁扮骇锛夋儵缃氬弻鍚戝ぇ灏忓紓甯革紝鎾曠牬鎶曞奖鏀诲嚮鑰呯殑浼
        norm_penalty = np.abs(norm_z) ** 1.5

        if self.use_functional:
            val_anomaly = self._validation_trust(client_models, global_model, device)
            val_z = self._robust_zscore(val_anomaly) if np.any(val_anomaly > 0) else np.zeros_like(dev_z)
            val_penalty = np.maximum(0.0, val_z)
        else:
            val_anomaly = np.zeros_like(dev_z)
            val_penalty = np.zeros_like(dev_z)

        # ==========================================================
        # Signal A: Last-layer energy concentration (NEUP-inspired)
        # Catches backdoor concentrated in classification head 鈥?invisible
        # to random projection but high-precision for targeted attacks.
        # ==========================================================
        ll_z = self._last_layer_anomaly(client_models, global_model) if self.use_functional else np.zeros_like(dev_z)

        # ==========================================================
        # Signal B: Pairwise cosine isolation
        # Mean angular distance to all other clients 鈥?complements median
        # deviation by catching attackers near the projected median.
        # ==========================================================
        iso_z = self._pairwise_isolation(Z) if self.use_geometric else np.zeros_like(dev_z)  # use projected space (128-d) for efficiency
        extra_z = self._pairwise_isolation(delta_mat) if self.extra_signal_weight > 0.0 else np.zeros_like(dev_z)

        alpha = float(self.history_weight)

        if self._dataset_lc == "cifar100":
            _ll_w, _iso_w = 1.5, 0.8
        # ==========================================================================鈵?
        # elif self._dataset_lc in ("cifar10", "cifar-10"):
            # _ll_w, _iso_w = 0.5, 0.4
        # ==========================================================================鈵?
        else:
            _ll_w, _iso_w = 1.0, 0.5

        # Class-count-driven signal weights (paper: w = phi(C)).
        # Rationale: more classes => backdoor must rewrite a sharper fraction
        # of the classification head => last-layer energy concentration and
        # pairwise isolation signals have higher SNR.  The functional forms
        # sqrt and x^0.3 are chosen so that:
        #   C=10  -> (_ll_w, _iso_w) 鈮?(0.50, 0.40)   [EMNIST / CIFAR-10 / FMNIST]
        #   C=100 -> (_ll_w, _iso_w) 鈮?(1.58, 0.80)   [CIFAR-100]
        # and intermediate / future C values get reasonable interpolation
        # without per-dataset hand-tuning.
        # g_linear = self._find_last_linear(global_model)
        # _C = float(g_linear.weight.shape[0]) if g_linear is not None else 10.0
        # _ll_w = 0.5 * np.sqrt(_C / 10.0)
        # _iso_w = 0.4 * (_C / 10.0) ** 0.3

        combined_scores = (
                ((1.0 - alpha) * dev_z if self.use_geometric else 0.0)
                + (alpha * time_z if self.use_temporal else 0.0)
                + (self.norm_weight * norm_penalty if self.use_geometric else 0.0)
                + (self.val_weight * val_penalty if self.use_functional else 0.0)
                + _ll_w * ll_z  # last-layer anomaly
                + _iso_w * iso_z  # cosine isolation
                + self.extra_signal_weight * extra_z
        )

        # ==========================================================
        # Cascade hard-kill: if ANY single signal has z-score exceeding
        # CASCADE_KILL_Z, that client is immediately hard-killed before
        # Tukey thresholding.  Prevents signal dilution 鈥?a clear outlier
        # on one dimension cannot hide by being normal on others.
        # ==========================================================
        # CIFAR-100: 100 绫讳换鍔′笅 softmax 鏇存墎骞筹紝val/last-layer 鐨?z-score
        # 缁濆鍊兼櫘閬嶅亸浣庯紝鐢?4.0 浣滀负 cascade-kill 闃堝€间細璁╂敾鍑昏€呯殑 norm
        # 寮傚父涔熼毦浠ュ崟鐙Е鍙戠‖鏉€銆傛敹绱у埌 3.0锛涘叾浠栨暟鎹泦娌跨敤 4.0銆?
        CASCADE_KILL_Z = 3.0 if self._dataset_lc in ("cifar10", "cifar-10", "cifar100") else 4.0
        cascade_kill = np.zeros(n_clients, dtype=bool)
        # Only norm_z is reliable enough for independent cascade hard-kill.
        # last-layer and val produce false positives on honest non-IID clients:
        #   - non-IID clients naturally concentrate last-layer energy (ll_z up to ~7)
        #   - val-trust diverges for clients with skewed local data (val_z up to ~20)
        # These signals still contribute to combined_scores with full weight,
        # so stealthy attackers (ll_z~36) are caught by Tukey thresholding.
        #
        # Cascade-kill uses only observable signal statistics 鈥?no oracle.
        # Thanks to `magnitude_floor` in `_robust_zscore`, MAD collapse on
        # tight honest distributions no longer inflates z-scores, so the
        # z>4 threshold is essentially inert on honest rounds: the highest
        # observed z on a clean CIFAR-100 round is ~2.1.
        if self.use_geometric and self.use_hard_guard:
            for sig_name, sig_vals in [("norm", norm_z)]:
                kills = sig_vals > CASCADE_KILL_Z
                if np.any(kills):
                    cascade_kill |= kills
        # Cap cascade-kill count at num_adv (Byzantine-robust assumption).
        if int(np.sum(cascade_kill)) > self.num_adv:
            cand = np.where(cascade_kill)[0]
            keep = cand[np.argsort(norm_z[cand])[-self.num_adv:]]
            new_cascade = np.zeros_like(cascade_kill)
            new_cascade[keep] = True
            cascade_kill = new_cascade
        if np.any(cascade_kill):
            try:
                logger.info("Robust-Soft cascade-kill on 'norm': clients {} (z={})".format(
                    list(np.where(cascade_kill)[0]),
                    [round(float(norm_z[j]), 2) for j in np.where(cascade_kill)[0]]))
            except Exception:
                pass

        net_freq = self._compute_weights(combined_scores, current_num_dps)

        # Apply cascade kills on top of Tukey weighting
        if np.any(cascade_kill):
            net_freq[cascade_kill] = 0.0
            freq_sum = float(net_freq.sum())
            if freq_sum > 1e-9:
                net_freq = net_freq / freq_sum
            # Include cascade kills in hard_mask_count so rescue sees the total
            self._last_hard_mask_count = max(
                getattr(self, '_last_hard_mask_count', 0),
                int(np.sum(cascade_kill)))


        nq25 = float(np.percentile(actual_norms, 25))
        nq75 = float(np.percentile(actual_norms, 75))
        norm_iqr = nq75 - nq25
        med_norm = float(np.median(actual_norms))
        mag_iqr_floor = 0.05 * abs(med_norm)  # 5% of typical norm
        # 2026-04: widen Tukey fence 1.5 -> 2.0 (extreme-outlier convention
        # per Tukey 1977). Rationale: at R17 a well-behaved honest client
        # with slightly under-trained data got killed at fence=6.765 (norm
        # 6.477), only 0.29 below the fence. When the honest client cohort
        # is very homogeneous the IQR becomes tiny, collapsing the fence
        # toward the cluster and producing false positives. 2.0*IQR is the
        # standard "extreme outlier" threshold and still blocks any
        # adversary that deliberately scales down more than 2 IQR below
        # Q25. num_adv cap (below) bounds collateral damage.
        small_norm_fence = max(nq25 - 2.0 * max(norm_iqr, 0.1, mag_iqr_floor), 0.0)
        small_norm_kill = actual_norms < small_norm_fence if (self.use_geometric and self.use_hard_guard) else np.zeros(n_clients, dtype=bool)
        # 2026-04: Absolute ratio guard. A silent-attacker needs norm clearly
        # below the honest cluster to gain coverage; legit clients in a
        # homogeneous cohort can drift to ~0.80-0.90x median purely from data
        # heterogeneity. Require norm < 0.75 * median (AND the IQR fence) to
        # avoid false positives like R8 above (norm=7.79, median=9.32,
        # ratio=0.836 -> now exempt). A true adversary compressing norm to
        # evade detection must go well below this ratio.
        if med_norm > 1e-9:
            ratio_guard = actual_norms < 0.75 * med_norm
            small_norm_kill = small_norm_kill & ratio_guard
        # Cap norm-floor kills at num_adv as well.
        if int(np.sum(small_norm_kill)) > self.num_adv:
            cand = np.where(small_norm_kill)[0]
            # Keep the num_adv SMALLEST-norm ones (furthest below fence)
            keep = cand[np.argsort(actual_norms[cand])[:self.num_adv]]
            new_sk = np.zeros_like(small_norm_kill)
            new_sk[keep] = True
            small_norm_kill = new_sk

        if np.any(small_norm_kill):
            net_freq[small_norm_kill] = 0.0
            try:
                logger.info("Robust-Soft norm-floor kill: fence={:.3f}, killed clients {} (norms={})".format(
                    small_norm_fence,
                    list(np.where(small_norm_kill)[0]),
                    [round(float(actual_norms[i]), 3) for i in np.where(small_norm_kill)[0]]))
            except Exception:
                pass
            freq_sum = float(net_freq.sum())
            if freq_sum > 1e-9:
                net_freq = net_freq / freq_sum
            self._last_hard_mask_count = max(
                getattr(self, '_last_hard_mask_count', 0),
                int(np.sum(cascade_kill | small_norm_kill)))


        if np.sum(net_freq) < 1e-9:
            n = len(net_freq)
            if n == 0:
                return [global_model], [1.0]

            excluded = small_norm_kill | cascade_kill
            survivors = np.where(~excluded)[0]
            if len(survivors) == 0:
                # Relax the harder filter first 鈥?still prefer non-attackers.
                survivors = np.where(~cascade_kill)[0]
            if len(survivors) == 0:
                survivors = np.arange(n)
            # Pick the survivor whose clipped update norm is closest to the
            # median 鈥?the most "typical" honest update.
            med = float(np.median(actual_norms[survivors]))
            pick = int(survivors[np.argmin(np.abs(actual_norms[survivors] - med))])
            net_freq = np.zeros_like(net_freq)
            net_freq[pick] = 1.0
            try:
                logger.info("Robust-Soft safe-fallback: all clients zero-weighted; "
                            "retained median-norm survivor {} (norm={:.3f})".format(
                    pick, float(actual_norms[pick])))
            except Exception:
                pass

        try:
            logger.info(f"Robust-Soft Weights: {[round(float(w), 4) for w in net_freq]}")
            logger.info("Robust-Soft signals: dev_z={}, norm_z={}, ll_z={}, iso_z={}".format(
                [round(float(v), 2) for v in dev_z],
                [round(float(v), 2) for v in norm_z],
                [round(float(v), 2) for v in ll_z],
                [round(float(v), 2) for v in iso_z]))
            if self._val_loader is not None:
                logger.info(
                    "Robust-Soft val-trust anomaly: {}".format(
                        [round(float(a), 4) for a in val_anomaly]
                    )
                )
        except Exception:
            pass

        aggregated_weights = np.average(vec_mat, axis=0, weights=net_freq).astype(np.float32)


        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(aggregated_weights).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, net_freq)

        neo_net_list = [aggregated_model]
        neo_net_freq = [1.0]

        return neo_net_list, neo_net_freq

#========================鏈坊鍔燘N 灞傜殑=========================================
class Scope(Defense):

    def __init__(self, num_workers, num_adv, *args, **kwargs):
        self.num_workers = num_workers
        self.s = num_adv

    def exec(self, client_models, global_model, num_dps, g_user_indices, device, attack_round=False, *args, **kwargs):

        vectorize_nets = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models]
        vectorize_global_model = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        n_clients = len(vectorize_nets)
        if n_clients == 0:
            return [], []

        pre_metric_dis = []

        for g_i in vectorize_nets:
            denom = np.abs(g_i) + np.abs(vectorize_global_model) + 1e-12
            pre_metric = np.power(np.abs(g_i - vectorize_global_model) / denom, 2) * np.sign(
                g_i - vectorize_global_model)
            pre_metric_dis.append(np.nan_to_num(pre_metric, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))

        sum_dis = [0.0] * n_clients
        cos_dis = np.zeros((n_clients, n_clients), dtype=np.float32)
        for i, g_i in enumerate(pre_metric_dis):
            for j in range(i, n_clients):
                if i == j:
                    dist = 100.0
                    cos_dis[i, j] = dist
                    sum_dis[i] += dist
                    continue
                g_j = pre_metric_dis[j]
                denom = (np.linalg.norm(g_i) * np.linalg.norm(g_j)) + 1e-12
                dist = float(1.0 - (np.dot(g_i, g_j) / denom))
                if not np.isfinite(dist):
                    dist = 100.0
                else:
                    dist = float(np.clip(dist, 0.0, 2.0))
                cos_dis[i, j] = dist
                cos_dis[j, i] = dist
                sum_dis[i] += dist
                sum_dis[j] += dist

        choice = int(np.argmin(sum_dis))
        cluster = [choice]
        while len(cluster) < n_clients:
            remaining = [idx for idx in range(n_clients) if idx not in cluster]
            if len(remaining) == 0:
                break
            tmp = min(remaining, key=lambda idx: float(cos_dis[choice, idx]))
            cluster.append(int(tmp))
            choice = int(tmp)

        if len(cluster) == 0:
            cluster = list(range(n_clients))
        cluster = [int(idx) for idx in cluster]
        update_norms = [float(np.linalg.norm(vectorize_nets[idx] - vectorize_global_model)) for idx in range(n_clients)]
        norm_guard_replacements = []

        max_keep = max(1, n_clients - self.s) if attack_round else n_clients
        min_keep = max_keep
        pre_prune_size = len(cluster)
        if len(cluster) < min_keep:
            remaining = [int(idx) for idx in np.argsort(sum_dis) if int(idx) not in cluster]
            cluster = cluster + remaining[:max(0, min_keep - len(cluster))]
        if attack_round and len(cluster) > max_keep:
            cluster = cluster[:max_keep]
        if attack_round and self.s > 0 and len(cluster) == max_keep and n_clients > max_keep:
            norm_values = np.array(update_norms, dtype=np.float32)
            norm_median = float(np.median(norm_values))
            norm_mad = float(np.median(np.abs(norm_values - norm_median))) + 1e-12
            norm_threshold = norm_median + max(3.0 * norm_mad, 0.25 * max(norm_median, 1e-12))
            norm_suspects = [
                int(idx) for idx in np.argsort(norm_values)[::-1]
                if float(norm_values[int(idx)]) > norm_threshold
            ][:max(0, n_clients - max_keep)]
            norm_suspect_set = set(norm_suspects)
            for suspect in norm_suspects:
                if suspect not in cluster:
                    continue
                current_excluded = [
                    int(idx) for idx in range(n_clients)
                    if int(idx) not in cluster and int(idx) not in norm_suspect_set
                ]
                if len(current_excluded) == 0:
                    break
                replacement = min(current_excluded, key=lambda idx: (update_norms[idx], float(sum_dis[idx])))
                cluster = [int(idx) for idx in cluster if int(idx) != suspect] + [int(replacement)]
                norm_guard_replacements.append((int(suspect), int(replacement), float(update_norms[suspect]), float(update_norms[replacement]), float(norm_threshold)))
        if not attack_round and len(cluster) < n_clients:
            missing = [idx for idx in range(n_clients) if idx not in cluster]
            cluster = cluster + missing

        excluded = [idx for idx in range(n_clients) if idx not in cluster]
        sum_dis_order = [int(idx) for idx in np.argsort(sum_dis)]
        norm_order = [int(idx) for idx in np.argsort(update_norms)[::-1]]
        attacker_local_indices = [idx for idx, user in enumerate(g_user_indices) if int(user) == -1]
        attacker_selected = [idx for idx in attacker_local_indices if idx in cluster]
        attacker_excluded = [idx for idx in attacker_local_indices if idx in excluded]

        safe_dps = _safe_num_dps(num_dps, n_clients)
        selected_num_dps = safe_dps[cluster]
        selected_sum = float(np.sum(selected_num_dps))
        if selected_sum <= 1e-12:
            reconstructed_freq = [1.0 / len(cluster) for _ in cluster]
        else:
            reconstructed_freq = [float(snd) / selected_sum for snd in selected_num_dps]

        logger.info("Num data points: {}".format(num_dps))
        logger.info("Num selected data points: {}".format(selected_num_dps))
        logger.info("The chosen ones are users: {}, which are global users: {}".format(cluster,
                                                                                       [g_user_indices[ti] for ti in
                                                                                        cluster]))
        logger.info("Scope cluster size: {}/{} (pre-prune: {})".format(len(cluster), n_clients, pre_prune_size))
        if attack_round:
            logger.info("Scope excluded local users: {}, global users: {}".format(
                excluded, [g_user_indices[ti] for ti in excluded]))
            logger.info("Scope attacker selected local users: {}, attacker excluded local users: {}".format(
                attacker_selected, attacker_excluded))
            if len(norm_guard_replacements) > 0:
                logger.info("Scope norm guard replacements: {}".format(norm_guard_replacements))
            logger.info("Scope sum_dis ascending order: {}, values: {}".format(
                sum_dis_order, [float(sum_dis[idx]) for idx in sum_dis_order]))
            logger.info("Scope update_norm descending order: {}, values: {}".format(
                norm_order, [update_norms[idx] for idx in norm_order]))

        aggregated_grad = np.average(np.array(vectorize_nets)[cluster, :], weights=reconstructed_freq,
                                     axis=0).astype(np.float32)

        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(aggregated_grad).to(device))
        scope_bn_w = np.zeros(n_clients, dtype=np.float32)
        for idx, w in zip(cluster, reconstructed_freq):
            scope_bn_w[idx] = float(w)
        aggregate_bn_buffers(aggregated_model, client_models, scope_bn_w)
        neo_net_list = [aggregated_model]
        # logger.info("Norm of Aggregated Model: {}".format(torch.norm(torch.nn.utils.parameters_to_vector(aggregated_model.parameters())).item()))
        neo_net_freq = [1.0]
        return neo_net_list, neo_net_freq
        
# class Scope(Defense):
#     def __init__(self, num_workers, num_adv, *args, **kwargs):
#         self.num_workers = num_workers
#         self.s = num_adv

#     def exec(self, client_models, global_model, num_dps, g_user_indices, device, attack_round=False, *args, **kwargs):

#         vectorize_nets = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models]
#         vectorize_global_model = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
#         n_clients = len(vectorize_nets)
#         if n_clients == 0:
#             return [], []

#         pre_metric_dis = []
#         for g_i in vectorize_nets:
#             denom = np.abs(g_i) + np.abs(vectorize_global_model) + 1e-12
#             pre_metric = np.power(np.abs(g_i - vectorize_global_model) / denom, 2) * np.sign(
#                 g_i - vectorize_global_model)
#             pre_metric_dis.append(np.nan_to_num(pre_metric, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))

#         sum_dis = [0.0] * n_clients
#         cos_dis = np.zeros((n_clients, n_clients), dtype=np.float32)
#         for i, g_i in enumerate(pre_metric_dis):
#             for j in range(i, n_clients):
#                 g_j = pre_metric_dis[j]
#                 denom = (np.linalg.norm(g_i) * np.linalg.norm(g_j)) + 1e-12
#                 dist = float(1.0 - (np.dot(g_i, g_j) / denom))
#                 if abs(dist) < 1e-6:
#                     dist = 100.0
#                 cos_dis[i, j] = dist
#                 cos_dis[j, i] = dist
#                 sum_dis[i] += dist
#                 sum_dis[j] += dist

#         choice = int(np.argmin(sum_dis))
#         cluster = [choice]
#         for _ in range(n_clients):
#             tmp = int(np.argmin(cos_dis[choice]))
#             if tmp not in cluster:
#                 cluster.append(tmp)
#                 choice = tmp
#             else:
#                 break

#         if len(cluster) == 0:
#             cluster = list(range(n_clients))

#         max_keep = max(1, n_clients - self.s) if attack_round else n_clients
#         min_keep = max(1, max_keep)
#         if len(cluster) < min_keep:
#             remaining = [idx for idx in np.argsort(sum_dis) if idx not in cluster]
#             cluster = cluster + remaining[:max(0, min_keep - len(cluster))]
#         if attack_round and len(cluster) > max(1, n_clients - self.s):
#             cluster = cluster[:max(1, n_clients - self.s)]
#         if not attack_round and len(cluster) < n_clients:
#             missing = [idx for idx in range(n_clients) if idx not in cluster]
#             cluster = cluster + missing
#         pre_prune_size = len(cluster)

#         safe_dps = _safe_num_dps(num_dps, n_clients)
#         selected_num_dps = safe_dps[cluster]
#         selected_sum = float(np.sum(selected_num_dps))
#         if selected_sum <= 1e-12:
#             reconstructed_freq = [1.0 / len(cluster) for _ in cluster]
#         else:
#             reconstructed_freq = [float(snd) / selected_sum for snd in selected_num_dps]

#         logger.info("Num data points: {}".format(num_dps))
#         logger.info("Num selected data points: {}".format(selected_num_dps))
#         logger.info("The chosen ones are users: {}, which are global users: {}".format(cluster,
#                                                                                       [g_user_indices[ti] for ti in
#                                                                                        cluster]))
#         logger.info("Scope cluster size: {}/{} (pre-prune: {})".format(len(cluster), n_clients, pre_prune_size))
#         logger.info("Scope DGC seed: {}, chain: {}".format(cluster[0], cluster))

#         aggregated_grad = np.average(np.array(vectorize_nets)[cluster, :], weights=reconstructed_freq,
#                                      axis=0).astype(np.float32)

#         # Use copy.deepcopy(global_model) as the aggregation container (same
#         # pattern as every other defense in this file). Prevents (a) silent
#         # inheritance of non-parameter module state from client_models[0]
#         # (which is the attacker in attack rounds) -- most critically BN
#         # running_mean / running_var, which load_model_weight does NOT
#         # overwrite -- and (b) in-place mutation of the caller's
#         # client_models[0]. BN buffers are weighted-averaged over the cluster.
#         aggregated_model = copy.deepcopy(global_model)
#         load_model_weight(aggregated_model, torch.from_numpy(aggregated_grad).to(device))
#         # BN buffers: weight only the cluster members by their reconstructed_freq.
#         scope_bn_w = np.zeros(n_clients, dtype=np.float32)
#         for idx, w in zip(cluster, reconstructed_freq):
#             scope_bn_w[idx] = float(w)
#         aggregate_bn_buffers(aggregated_model, client_models, scope_bn_w)
#         neo_net_list = [aggregated_model]
#         # logger.info("Norm of Aggregated Model: {}".format(torch.norm(torch.nn.Utils.parameters_to_vector(aggregated_model.parameters())).item()))
#         neo_net_freq = [1.0]
#         return neo_net_list, neo_net_freq

class Krum(Defense):
    """
    we implement the robust aggregator at: https://papers.nips.cc/paper/6617-machine-learning-with-adversaries-byzantine-tolerant-gradient-descent.pdf
    and we integrate both krum and multi-krum in this single class
    """

    def __init__(self, mode, num_workers, num_adv, *args, **kwargs):
        assert (mode in ("krum", "multi-krum"))
        self._mode = mode
        self.num_workers = num_workers
        self.s = num_adv

    def exec(self, client_models, num_dps, g_user_indices, device, attack_round=False, *args, **kwargs):

        vectorize_nets = [vectorize_net(cm).detach().cpu().numpy() for cm in client_models]
        n = len(vectorize_nets)
        if n == 0:
            return [], []
        if n == 1:
            return [copy.deepcopy(client_models[0])], [1.0]

        neighbor_distances = []
        for i, g_i in enumerate(vectorize_nets):
            distance = []
            for j in range(i + 1, len(vectorize_nets)):
                if i != j:
                    g_j = vectorize_nets[j]
                    distance.append(float(np.linalg.norm(g_i - g_j) ** 2))
            neighbor_distances.append(distance)

        if n <= 2 * self.s + 2:
            logger.warning("Krum: n=%d <= 2*s+2=%d, theoretical Byzantine tolerance guarantee is violated!", n, 2 * self.s + 2)
        nb_in_score = max(1, min(n - 1, n - self.s - 2))
        scores = []
        for i, g_i in enumerate(vectorize_nets):
            dists = []
            for j, g_j in enumerate(vectorize_nets):
                if j == i:
                    continue
                if j < i:
                    dists.append(neighbor_distances[j][i - j - 1])
                else:
                    dists.append(neighbor_distances[i][j - i - 1])
            topk_ind = np.argpartition(dists, nb_in_score - 1)[:nb_in_score]
            scores.append(sum(np.take(dists, topk_ind)))
        logger.info("Krum: n={}, f(s)={}, nb_in_score={}".format(
            len(vectorize_nets), self.s, nb_in_score))
        logger.info("Krum scores: {}".format(
            {int(g_user_indices[i]): round(scores[i], 2) for i in range(len(scores))}))

        if self._mode == "krum":
            i_star = scores.index(min(scores))
            logger.info("@@@@ The chosen one is user: {}, which is global user: {}".format(
                i_star, g_user_indices[i_star]))

            # Krum semantically returns exactly ONE client's update. Build the
            # aggregated container from a deep copy of the chosen client so
            # BN running stats and any non-parameter state stay consistent
            # with the selected update, and we never silently inherit state
            # from client_models[0] (which is the attacker in attack rounds).
            aggregated_model = copy.deepcopy(client_models[i_star])
            load_model_weight(aggregated_model, torch.from_numpy(vectorize_nets[i_star].astype(np.float32)).to(device))
            neo_net_list = [aggregated_model]
            logger.info("Norm of Aggregated Model: {}".format(
                torch.norm(torch.nn.utils.parameters_to_vector(aggregated_model.parameters())).item()))
            neo_net_freq = [1.0]
            return neo_net_list, neo_net_freq, i_star, int(g_user_indices[i_star])

        elif self._mode == "multi-krum":
            num_selected = max(1, min(len(vectorize_nets), len(vectorize_nets) - self.s))
            topk_ind = np.argpartition(scores, num_selected - 1)[:num_selected]
            safe_dps = _safe_num_dps(num_dps, len(vectorize_nets))
            selected_num_dps = safe_dps[topk_ind]
            selected_sum = float(np.sum(selected_num_dps))
            reconstructed_freq = np.array([float(snd) / selected_sum for snd in selected_num_dps], dtype=np.float32)

            logger.info("Num data points: {}".format(num_dps))
            logger.info("Num selected data points: {}".format(selected_num_dps))
            logger.info("The chosen ones are users: {}, which are global users: {}".format(topk_ind,
                                                                                           [g_user_indices[ti] for ti in
                                                                                            topk_ind]))

            aggregated_vec = np.average(np.array(vectorize_nets)[topk_ind, :], weights=reconstructed_freq,
                                         axis=0).astype(np.float32)

            # Use a selected member as the structural template, then weighted-
            # average BN buffers over the selected set with the SAME weights
            # used for parameter aggregation. This keeps BN running stats
            # consistent with the selected updates and prevents attacker BN
            # leaking through client_models[0] in attack rounds.
            template_idx = int(topk_ind[0])
            aggregated_model = copy.deepcopy(client_models[template_idx])
            load_model_weight(aggregated_model, torch.from_numpy(aggregated_vec).to(device))
            bn_w = np.zeros(len(client_models), dtype=np.float32)
            for idx, w in zip(topk_ind, reconstructed_freq):
                bn_w[int(idx)] = float(w)
            aggregate_bn_buffers(aggregated_model, client_models, bn_w)
            neo_net_list = [aggregated_model]
            neo_net_freq = [1.0]
            return neo_net_list, neo_net_freq

class RFA(Defense):
    """
    we implement the robust aggregator at: 
    https://arxiv.org/pdf/1912.13445.pdf
    the code is translated from the TensorFlow implementation: 
    https://github.com/krishnap25/RFA/blob/01ec26e65f13f46caf1391082aa76efcdb69a7a8/models/model.py#L264-L298

    Weiszfeld-iteration hyperparameters (maxiter, eps, ftol) are configurable
    via __init__ so a single uniform default applies across datasets;
    `exec` kwargs override __init__ defaults for backward compatibility.
    """

    def __init__(self, maxiter=4, eps=1e-5, ftol=1e-6, *args, **kwargs):
        self.maxiter = int(maxiter)
        self.eps = float(eps)
        self.ftol = float(ftol)

    def exec(self, client_models, net_freq,
             maxiter=None, eps=None,
             ftol=None, device=torch.device("cuda"),
             *args, **kwargs):
        # Fall back to __init__ values when caller does not pass explicitly.
        if maxiter is None:
            maxiter = self.maxiter
        if eps is None:
            eps = self.eps
        if ftol is None:
            ftol = self.ftol
        """Computes geometric median of atoms with weights alphas using Weiszfeld's Algorithm
        """
        vectorize_nets = [vectorize_net(cm).detach().cpu().numpy() for cm in client_models]
        n_clients = len(vectorize_nets)
        if n_clients == 0:
            return [], []
        if n_clients == 1:
            return [copy.deepcopy(client_models[0])], [1.0]
        # so alphas will be the same as the net freq in our code
        alphas = _safe_num_dps(net_freq, n_clients)
        # print("client_grads size",vectorize_nets[0].parameters())
        median = self.weighted_average_oracle(vectorize_nets, alphas)

        num_oracle_calls = 1

        # logging
        obj_val = self.geometric_median_objective(median=median, points=vectorize_nets, alphas=alphas)

        logs = []
        log_entry = [0, obj_val, 0, 0]
        logs.append("Tracking log entry: {}".format(log_entry))
        logger.info('Starting Weiszfeld algorithm')
        logger.info(log_entry)

        # start
        for i in range(maxiter):
            prev_median, prev_obj_val = median, obj_val
            weights = np.asarray([alpha / max(eps, self.l2dist(median, p)) for alpha, p in zip(alphas, vectorize_nets)],
                                 dtype=alphas.dtype)
            weights = weights / weights.sum()
            median = self.weighted_average_oracle(vectorize_nets, weights)
            num_oracle_calls += 1
            obj_val = self.geometric_median_objective(median, vectorize_nets, alphas)
            safe_obj = max(abs(obj_val), 1e-12)
            log_entry = [i + 1, obj_val,
                         (prev_obj_val - obj_val) / safe_obj,
                         self.l2dist(median, prev_median)]
            logs.append(log_entry)
            logs.append("Tracking log entry: {}".format(log_entry))
            logger.info("#### Oracle Cals: {}, Objective Val: {}".format(num_oracle_calls, obj_val))
            if abs(prev_obj_val - obj_val) < ftol * safe_obj:
                break
        # logger.info("Num Oracale Calls: {}, Logs: {}".format(num_oracle_calls, logs))

        # RFA's aggregated output is a weighted geometric median. Use a deep
        # copy of an arbitrary client as the structural template (all clients
        # share the same architecture) and weighted-average BN buffers with
        # the per-client alphas so BN running stats follow the same weighting
        # as the parameter median. This prevents attacker BN from leaking via
        # client_models[0] in attack rounds.
        aggregated_model = copy.deepcopy(client_models[0])
        load_model_weight(aggregated_model, torch.from_numpy(median.astype(np.float32)).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, np.asarray(alphas, dtype=np.float32))
        neo_net_list = [aggregated_model]
        neo_net_freq = [1.0]
        return neo_net_list, neo_net_freq

    def weighted_average_oracle(self, points, weights):
        """Computes weighted average of atoms with specified weights
        Args:
            points: list, whose weighted average we wish to calculate
                Each element is a list_of_np.ndarray
            weights: list of weights of the same length as atoms
        """
        ### original implementation in TFF
        # tot_weights = np.sum(weights)
        # weighted_updates = [np.zeros_like(v) for v in points[0]]
        # for w, p in zip(weights, points):
        #    for j, weighted_val in enumerate(weighted_updates):
        #        weighted_val += (w / tot_weights) * p[j]
        # return weighted_updates
        ####
        weights = np.asarray(weights, dtype=np.float32)
        weights = np.where(np.isfinite(weights) & (weights >= 0), weights, 0.0)
        tot_weights = float(np.sum(weights))
        weighted_updates = np.zeros(points[0].shape, dtype=points[0].dtype)
        if not np.isfinite(tot_weights) or tot_weights < 1e-12:
            # Degenerate weight vector: fall back to a plain (unweighted)
            # average so we never propagate NaN/inf into the aggregated model.
            n_pts = len(points)
            if n_pts == 0:
                return weighted_updates
            for p in points:
                weighted_updates += p / float(n_pts)
            return weighted_updates
        for w, p in zip(weights, points):
            weighted_updates += (w * p / tot_weights)
        return weighted_updates

    def l2dist(self, p1, p2):
        """L2 distance between p1, p2, each of which is a list of nd-arrays"""
        # this is a helper function
        return np.linalg.norm(p1 - p2)

    def geometric_median_objective(self, median, points, alphas):
        """Compute geometric median objective."""
        return sum([alpha * self.l2dist(median, p) for alpha, p in zip(alphas, points)])


class GeoMedian(Defense):
    """
    we implement the robust aggregator of Geometric Median (GM)
    """

    def __init__(self, *args, **kwargs):
        pass

    def exec(self, client_models, net_freq,
             maxiter=4, eps=1e-5,
             ftol=1e-6, device=torch.device("cuda"),
             *args, **kwargs):
        """Computes geometric median of atoms with weights alphas using Weiszfeld's Algorithm
        """
        vectorize_nets = np.array([vectorize_net(cm).detach().cpu().numpy() for cm in client_models]).astype(np.float32)
        n_clients = len(vectorize_nets)
        if n_clients == 0:
            return [], []
        if n_clients == 1:
            return [copy.deepcopy(client_models[0])], [1.0]
        # so alphas will be the same as the net freq in our code
        alphas = _safe_num_dps(net_freq, n_clients)
        median = geometric_median(vectorize_nets)

        aggregated_model = copy.deepcopy(client_models[0])
        load_model_weight(aggregated_model, torch.from_numpy(median.astype(np.float32)).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, np.asarray(alphas, dtype=np.float32))
        neo_net_list = [aggregated_model]
        neo_net_freq = [1.0]
        return neo_net_list, neo_net_freq


class FoolsGold(Defense):
    def __init__(self, use_memory=False, *args, **kwargs):
        self.memory = None
        self.memory_dict = dict()
        self.wv_history = []
        self.use_memory = use_memory

    def exec(self, client_models, names, net_freq, device=torch.device("cuda"), global_model=None, *args, **kwargs):
        cur_time = time.time()
        n_clients = len(client_models)
        if n_clients == 0:
            return [], []
        if n_clients == 1:
            return client_models, [1.0]

        # 鍚戦噺鍖栧鎴风妯″瀷
        client_vecs = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models]
        grad_len = client_vecs[0].shape[0]

        # 鍏抽敭淇锛氫娇鐢ㄦā鍨嬫洿鏂伴噺 螖w = w_client - w_global锛岃€岄潪缁濆鏉冮噸
        # 鐢ㄧ粷瀵规潈閲嶆椂锛岃瘹瀹炲鎴风浜掔浉鏋佺浉浼?cos~0.999)琚獸oolsGold鎯╃綒锛?
        # 鑰屾敾鍑昏€呭洜鐙壒鍙嶈€岃幏寰楁渶楂樻潈閲嶏紝瀹屽叏鍙嶈浆浜嗛槻寰℃晥鏋?
        if global_model is not None:
            global_vec = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        else:
            global_vec = np.zeros_like(client_vecs[0])

        client_updates = [cv - global_vec for cv in client_vecs]

        names = np.asarray(names)
        if len(names) == n_clients - 1:
            names = np.concatenate((np.array([-1], dtype=names.dtype if names.size > 0 else np.int64), names))
        elif len(names) != n_clients:
            names = np.arange(n_clients)

        self.memory = np.zeros((n_clients, grad_len))
        grads = np.zeros((n_clients, grad_len))
        for i in range(n_clients):
            grads[i] = client_updates[i]
            if names[i] in self.memory_dict.keys():
                self.memory_dict[names[i]] += grads[i]
            else:
                self.memory_dict[names[i]] = copy.deepcopy(grads[i])
            self.memory[i] = self.memory_dict[names[i]]

        if self.use_memory:
            wv, alpha = self.foolsgold(self.memory)
        else:
            wv, alpha = self.foolsgold(grads)
        logger.info(f'[foolsgold agg] wv: {wv}')
        self.wv_history.append(wv)

        # 涓嶅仛鍐呴儴鑱氬悎锛屽彧璋冩暣 net_freq 鍚庝氦缁?fed_avg_aggregator
        # wv 涔樹互 net_freq锛堟暟鎹瘮渚嬫潈閲嶏級锛屼繚璇侊細
        # - 褰?wv 鍏ㄤ负 1 鏃讹紙鏃犳硶鍖哄垎锛夛紝閫€鍖栦负鏍囧噯 FedAvg锛堟寜鏁版嵁閲忓姞鏉冿級
        # - 褰?FoolsGold 妫€娴嬪埌 sybil锛岄檷浣庡搴斿鎴风鐨?net_freq
        base_freq = _safe_num_dps(net_freq, n_clients)
        base_freq = base_freq / max(float(base_freq.sum()), 1e-12)
        wv = np.asarray(wv, dtype=np.float32)
        wv = np.where(np.isfinite(wv), wv, 0.0)
        combined = wv * base_freq
        freq_sum = float(combined.sum())
        if np.isfinite(freq_sum) and freq_sum > 0:
            combined = combined / freq_sum
        else:
            combined = base_freq
        new_net_freq = combined.tolist()
        logger.info(f'[foolsgold agg] final net_freq: {[round(f, 4) for f in new_net_freq]}')
        logger.info('model aggregation took {}s'.format(time.time() - cur_time))
        return client_models, new_net_freq

    def foolsgold(self, grads):
        """
        :param grads:
        :return: compute similatiry and return weightings
        """
        n_clients = grads.shape[0]
        cs = smp.cosine_similarity(grads) - np.eye(n_clients)
        cs = np.nan_to_num(cs, nan=0.0, posinf=0.0, neginf=0.0)

        maxcs = np.max(cs, axis=1)
        # pardoning
        for i in range(n_clients):
            for j in range(n_clients):
                if i == j:
                    continue
                if maxcs[i] < maxcs[j] and maxcs[j] > 1e-12:
                    cs[i][j] = cs[i][j] * maxcs[i] / maxcs[j]
        wv = 1 - (np.max(cs, axis=1))
        wv = np.nan_to_num(wv, nan=1.0, posinf=0.0, neginf=1.0)

        wv[wv > 1] = 1
        wv[wv < 0] = 0

        alpha = np.max(cs, axis=1)

        # Rescale so that max value is wv
        max_wv = np.max(wv)
        if max_wv <= 0:
            wv = np.ones_like(wv)
        else:
            wv = wv / max_wv
        wv[(wv == 1)] = .99
        wv = np.clip(wv, 1e-6, 1 - 1e-6)

        # Logit function
        wv = (np.log(wv / (1 - wv)) + 0.5)
        wv[np.isinf(wv) | (wv > 1)] = 1
        wv[(wv < 0)] = 0

        # wv is the weight
        return wv, alpha

    def weighted_average_oracle(self, points, weights):

        tot_weights = np.sum(weights)
        weighted_updates = np.zeros(points[0].shape)
        for w, p in zip(weights, points):
            weighted_updates += (w * p / tot_weights)
        return weighted_updates


# ====================================================================================================================
# Modern SOTA baselines (2021-2022)
# ====================================================================================================================

class FLTrust(Defense):
    """
    FLTrust: Byzantine-robust Federated Learning via Trust Bootstrapping
    Cao, Fang, Liu, Gong. NDSS 2021.

    The server maintains a small clean "root dataset". Each round it trains a
    copy of the global model on the root dataset for `local_epochs` to obtain a
    reference update g_0. For each client update g_i:
      * Trust score TS_i = ReLU(cos(g_i, g_0)).
      * The magnitude of g_i is renormalized to ||g_0||, removing scaling
        attacks.
    Aggregation: g_agg = (1 / Sum_j TS_j) * Sum_i TS_i * (||g_0|| / ||g_i||) g_i

    Parameters
    ----------
    root_loader : torch DataLoader
        Iterable yielding (x, y) batches from the server's trusted root dataset.
    local_epochs : int
        Epochs of server-side training to produce g_0.
    local_lr : float
        Server-side training learning rate.
    max_batches : int
        Cap on root batches used per round (keeps cost low).
    """

    def __init__(self, root_loader, local_epochs=2, local_lr=0.01, max_batches=64,
                 rescale_mode="auto", *args, **kwargs):
        # NOTE: In the original paper the server uses the SAME local_epochs as
        # clients, so that ||g_0|| is of comparable magnitude to honest ||g_i||.
        # Previous defaults (1 epoch, 4 batches) made ||g_0|| ~ 0.03 while
        # client ||g_i|| ~ 2.5, so the renormalization g_i * ||g_0|| / ||g_i||
        # crushed the aggregated update by ~80x and froze the global model.
        #
        # rescale_mode controls the reference magnitude used to renormalize
        # client updates:
        #   - "g0"    : strict paper version, uses ||g_0||. Can freeze the
        #                global model when warm-starting from a (near-)
        #                converged checkpoint because the server's gradient on
        #                a clean IID root set collapses to ~0.
        #   - "median": use the median of ||g_i|| across trusted clients. Same
        #                robustness to scaling attacks (all clients still end
        #                up at one common length), but immune to g_0 collapse.
        #   - "auto"  : use "median" whenever ||g_0|| is much smaller than the
        #                median trusted-client norm (>= 5x gap), else "g0".
        #                This preserves paper behaviour in normal settings and
        #                only kicks in when g_0 has collapsed.
        super(FLTrust, self).__init__(*args, **kwargs)
        self.root_loader = root_loader
        self.local_epochs = int(local_epochs)
        self.local_lr = float(local_lr)
        self.max_batches = int(max_batches)
        self.rescale_mode = str(rescale_mode)

    def _server_update(self, global_model, device):
        import copy as _copy
        server_model = _copy.deepcopy(global_model).to(device)
        server_model.train()
        opt = torch.optim.SGD(server_model.parameters(), lr=self.local_lr, momentum=0.0)
        criterion = torch.nn.CrossEntropyLoss()
        for _ in range(self.local_epochs):
            seen = 0
            for x, y in self.root_loader:
                if seen >= self.max_batches:
                    break
                x = x.to(device); y = y.to(device)
                opt.zero_grad()
                loss = criterion(server_model(x), y)
                loss.backward()
                opt.step()
                seen += 1
        server_model.eval()
        g_vec = vectorize_net(server_model).detach().cpu().numpy().astype(np.float32)
        return g_vec

    def exec(self, client_models, global_model, num_dps, g_user_indices, device,
             attack_round=False, *args, **kwargs):
        n = len(client_models)
        if n == 0:
            return [copy.deepcopy(global_model)], [1.0]
        if n == 1:
            return [copy.deepcopy(client_models[0])], [1.0]
        global_vec = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        server_vec = self._server_update(global_model, device)
        g0 = server_vec - global_vec
        g0_norm = float(np.linalg.norm(g0)) + 1e-12

        client_vecs = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models]
        client_deltas = [cv - global_vec for cv in client_vecs]
        client_norms = np.array([float(np.linalg.norm(d)) + 1e-12 for d in client_deltas], dtype=np.float32)

        # Trust = ReLU(cos(g_i, g_0))
        ts = np.array([
            float(np.dot(d, g0) / (np.linalg.norm(d) * g0_norm + 1e-12))
            for d in client_deltas
        ], dtype=np.float32)
        ts = np.clip(ts, 0.0, None)
        ts_sum = float(ts.sum())
        if ts_sum < 1e-9:
            # No client aligns with server update: fall back to global model unchanged.
            logger.info("FLTrust: all trust scores zero; keeping global model.")
            aggregated_model = copy.deepcopy(global_model)
            load_model_weight(aggregated_model, torch.from_numpy(global_vec).to(device))
            return [aggregated_model], [1.0]

        # Pick the reference magnitude used to renormalize client deltas.
        # See __init__ docstring for the full rationale. The key invariant for
        # FLTrust's scaling-attack robustness is that ALL clients are forced to
        # one common length before weighted averaging -- which length that is
        # only affects the step size, not the filtering.
        pos_mask = ts > 0
        if pos_mask.any():
            median_trusted_norm = float(np.median(client_norms[pos_mask]))
        else:
            median_trusted_norm = float(np.median(client_norms))
        mode = self.rescale_mode
        if mode == "auto":
            # Kick in the median fallback only when g_0 has clearly collapsed
            # (>=5x smaller than the trusted-client median). In normal runs we
            # keep the paper's ||g_0|| so baseline numbers are unchanged.
            mode = "median" if g0_norm * 5.0 < median_trusted_norm else "g0"
        if mode == "median":
            ref_norm = median_trusted_norm
        else:
            ref_norm = g0_norm

        # Renormalize client deltas to the chosen reference magnitude.
        renorm_deltas = np.stack(
            [(ref_norm / client_norms[i]) * client_deltas[i] for i in range(n)],
            axis=0,
        )
        weights = (ts / ts_sum).astype(np.float32)
        agg_delta = np.sum(renorm_deltas * weights[:, None], axis=0).astype(np.float32)
        agg_vec = (global_vec + agg_delta).astype(np.float32)

        try:
            logger.info(
                "FLTrust: ||g0||={:.3f}, median||g_i||(trusted)={:.3f}, "
                "rescale={}, ref_norm={:.3f}, trust_scores={}, weights={}".format(
                    g0_norm,
                    median_trusted_norm,
                    mode,
                    ref_norm,
                    [round(float(t), 4) for t in ts],
                    [round(float(w), 4) for w in weights],
                ))
        except Exception:
            pass

        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, weights)
        return [aggregated_model], [1.0]


class FLAME(Defense):
    """
    FLAME: Taming Backdoors in Federated Learning
    Nguyen, Rieger, De Caro, Abera, Brasser, Fereidooni, Marchal, Miettinen, Mirhoseini,
    Zeitouni, Koushanfar, Sadeghi, Schneider. USENIX Security 2022.

    Three stages:
      1. Filtering: pairwise cosine distance between client updates. Cluster with
         HDBSCAN (falls back to DBSCAN w/ adaptive eps if hdbscan unavailable).
         The largest cluster is accepted; all other clients are discarded.
      2. Adaptive clipping: S_t = median of ||delta_i|| over accepted clients.
         Each accepted delta is clipped to have L2 norm at most S_t.
      3. Noising: after weighted average, Gaussian noise N(0, (lambda * S_t)^2)
         is added element-wise to the aggregated model parameters.

    Parameters
    ----------
    noise_scale : float
        lambda in the paper (default 0.001, value used in the reference impl.).
    min_cluster_size : int
        HDBSCAN min_cluster_size parameter.
    """

    def __init__(self, noise_scale=0.001, min_cluster_size=2, noise_seed=None,
                 *args, **kwargs):
        super(FLAME, self).__init__(*args, **kwargs)
        self.noise_scale = float(noise_scale)
        self.min_cluster_size = int(min_cluster_size)
        # Seeded noise generator for reproducibility.
        #
        # IMPORTANT: Do NOT draw the seed from torch's (or numpy's) global RNG.
        # Previous iterations used `torch.randint(...)` which advanced the
        # *global* torch stream by one step, but ONLY on the FLAME branch.
        # That silently desynchronised FLAME's RNG stream from every other
        # baseline under the same --seed (client sampling / data aug / PGD
        # noise all shift by one step afterwards), breaking paired comparisons.
        # Mirrors the fix applied to RobustSoftDefense._proj_seed.
        if noise_seed is not None:
            seed = int(noise_seed)
        else:
            seed = 20240502  # arbitrary deterministic constant
        self._noise_rng = np.random.default_rng(seed=seed)

    @staticmethod
    def _cosine_dist_matrix(deltas):
        # deltas: (n, d) float32 numpy
        norms = np.linalg.norm(deltas, axis=1, keepdims=True) + 1e-12
        unit = deltas / norms
        cos = unit @ unit.T
        return np.clip(1.0 - cos, 0.0, 2.0).astype(np.float32)

    def _cluster_accept(self, dist_mat):
        n = dist_mat.shape[0]
        # Prefer HDBSCAN (true FLAME algorithm); fall back to DBSCAN.
        labels = None
        try:
            import hdbscan  # type: ignore
            clusterer = hdbscan.HDBSCAN(
                metric="precomputed",
                min_cluster_size=max(self.min_cluster_size, 2),
                allow_single_cluster=True,
            )
            labels = clusterer.fit_predict(dist_mat.astype(np.float64))
        except Exception:
            # Fallback: DBSCAN with eps = median of non-zero pairwise distances.
            from sklearn.cluster import DBSCAN as _DBSCAN
            tri = dist_mat[np.triu_indices(n, k=1)]
            eps = float(np.median(tri)) if tri.size > 0 else 0.5
            eps = max(eps, 1e-3)
            labels = _DBSCAN(eps=eps, min_samples=max(self.min_cluster_size, 2),
                             metric="precomputed").fit_predict(dist_mat)

        # Largest non-noise cluster is the accepted set.
        accepted = np.zeros(n, dtype=bool)
        uniq, counts = np.unique(labels[labels >= 0], return_counts=True)
        if len(uniq) == 0:
            # Everyone labelled noise: keep all clients (defensive behaviour).
            accepted[:] = True
        else:
            majority = uniq[np.argmax(counts)]
            accepted = labels == majority
        return accepted, labels

    def exec(self, client_models, global_model, num_dps, g_user_indices, device,
             attack_round=False, *args, **kwargs):
        n = len(client_models)
        if n == 0:
            return [copy.deepcopy(global_model)], [1.0]
        if n == 1:
            return [copy.deepcopy(client_models[0])], [1.0]
        global_vec = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        client_vecs = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models]
        deltas = np.stack([cv - global_vec for cv in client_vecs], axis=0)

        # 1. Filtering via cosine-distance HDBSCAN.
        dist_mat = self._cosine_dist_matrix(deltas)
        accepted, labels = self._cluster_accept(dist_mat)
        if not np.any(accepted):
            accepted[:] = True

        # 2. Adaptive clipping.
        accepted_norms = np.linalg.norm(deltas[accepted], axis=1)
        S_t = float(np.median(accepted_norms)) if accepted_norms.size > 0 else 1.0
        if S_t < 1e-12:
            S_t = 1.0
        clipped = deltas.copy()
        for i in range(n):
            if not accepted[i]:
                clipped[i] = 0.0
                continue
            norm = float(np.linalg.norm(clipped[i])) + 1e-12
            if norm > S_t:
                clipped[i] = clipped[i] * (S_t / norm)

        dps = _safe_num_dps(num_dps, n)
        agg_w = dps * accepted.astype(np.float32)
        agg_w_sum = float(agg_w.sum())
        if agg_w_sum <= 1e-9:
            agg_w = accepted.astype(np.float32)
            agg_w_sum = float(agg_w.sum())
        agg_w = agg_w / max(agg_w_sum, 1e-9)

        k = int(accepted.sum())
        if k == 0:
            agg_delta = np.zeros_like(global_vec)
        else:
            agg_delta = np.average(clipped, axis=0, weights=agg_w).astype(np.float32)

        # 3. Noising (seeded RNG for reproducibility).
        noise = self._noise_rng.normal(
            loc=0.0,
            scale=self.noise_scale * S_t,
            size=global_vec.shape,
        ).astype(np.float32)
        agg_vec = (global_vec + agg_delta + noise).astype(np.float32)

        try:
            logger.info("FLAME: accepted={}/{} (labels={}), S_t={:.3f}, noise_sigma={:.5f}".format(
                int(accepted.sum()), n, labels.tolist() if labels is not None else None,
                S_t, self.noise_scale * S_t,
            ))
        except Exception:
            pass

        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        bn_w = agg_w
        aggregate_bn_buffers(aggregated_model, client_models, bn_w)
        return [aggregated_model], [1.0]


class DeepSight(Defense):
    """
    DeepSight: Mitigating Backdoor Attacks in Federated Learning Through Deep Model Inspection
    Rieger, Nguyen, Miettinen, Sadeghi. NDSS 2022.

    Two inspection signals on each client model's *output* layer:
      * NEUP (Normalized Update Energy Per output class):
        per-output-class energy of the weight update, normalized.
        A client trained on a skewed label set (typical for backdoor clients)
        concentrates NEUP on a few classes 鈫?low entropy.
      * DDIF (Deep Data-Instance Fingerprint):
        feed N random-noise inputs through each client model, average the output
        probability distribution. Backdoored clients yield a biased fingerprint.

    Decision: per-client, compute label-skew score = 1 - entropy(NEUP)/log(C);
    tag as suspicious if skew > tau_skew. Then cluster clients using
    concatenated (NEUP, DDIF) feature vectors and keep the majority cluster
    among the non-suspicious clients. Survivors are median-norm clipped and
    averaged.

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    input_shape : tuple
        Input tensor shape excluding batch dimension (e.g. (1, 28, 28) for
        EMNIST, (3, 32, 32) for CIFAR-10).
    num_noise_samples : int
        Number of random-noise inputs for DDIF computation.
    tau_skew : float
        Threshold on normalized label-skew score (0..1). Clients above are
        tagged as suspicious candidates.
    """

    def __init__(self, num_classes=10, input_shape=(1, 28, 28),
                 num_noise_samples=128, tau_skew=0.3, min_cluster_size=2,
                 *args, **kwargs):
        super(DeepSight, self).__init__(*args, **kwargs)
        self.num_classes = int(num_classes)
        self.input_shape = tuple(input_shape)
        self.num_noise_samples = int(num_noise_samples)
        self.tau_skew = float(tau_skew)
        self.min_cluster_size = int(min_cluster_size)

    @staticmethod
    def _last_linear(module):
        """Find the final torch.nn.Linear layer by forward-registration order."""
        last = None
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                last = m
        return last

    def _compute_neup(self, client_model, global_model):
        cw = self._last_linear(client_model)
        gw = self._last_linear(global_model)
        if cw is None or gw is None:
            return np.ones(self.num_classes, dtype=np.float32) / self.num_classes
        with torch.no_grad():
            dW = (cw.weight.detach() - gw.weight.detach()).cpu().numpy().astype(np.float32)
            db = None
            if cw.bias is not None and gw.bias is not None:
                db = (cw.bias.detach() - gw.bias.detach()).cpu().numpy().astype(np.float32)
        # Energy per output class = ||螖W_row||^2 + |螖b|^2
        energy = (dW ** 2).sum(axis=1)
        if db is not None:
            energy = energy + db ** 2
        total = float(energy.sum())
        if total < 1e-12:
            return np.ones_like(energy) / len(energy)
        return energy / total

    def _compute_ddif(self, client_model, noise_inputs, device):
        client_model.eval()
        with torch.no_grad():
            logits = client_model(noise_inputs.to(device))
            probs = torch.softmax(logits, dim=1).mean(dim=0)
        return probs.detach().cpu().numpy().astype(np.float32)

    def exec(self, client_models, global_model, num_dps, g_user_indices, device,
             attack_round=False, *args, **kwargs):
        n = len(client_models)
        if n == 0:
            return [copy.deepcopy(global_model)], [1.0]
        if n == 1:
            return [copy.deepcopy(client_models[0])], [1.0]

        # Generate a common random-noise probe batch (seeded for reproducibility).
        rng = np.random.default_rng(seed=0xD1F)
        noise_np = rng.standard_normal(
            size=(self.num_noise_samples,) + self.input_shape,
        ).astype(np.float32)
        noise_inputs = torch.from_numpy(noise_np)

        # --- 1. Per-client NEUP and DDIF ----------------------------------------------------
        neups = np.stack([self._compute_neup(cm, global_model) for cm in client_models], axis=0)
        ddifs = np.stack([self._compute_ddif(cm, noise_inputs, device) for cm in client_models], axis=0)

        # --- 2. Skew classification (entropy-based) -----------------------------------------
        ent = -np.sum(np.where(neups > 0, neups * np.log(neups + 1e-12), 0.0), axis=1)
        max_ent = np.log(max(self.num_classes, 2))
        skew = 1.0 - ent / max_ent  # 1 = completely concentrated, 0 = uniform
        # Adaptive threshold via Tukey fence instead of fixed tau_skew.
        # With large C (e.g. 100) and non-IID data, honest clients' NEUP is
        # naturally concentrated (skew >> 0.3), making a fixed threshold flag
        # most honest clients.  Tukey adapts to the actual distribution.
        q25_s = float(np.percentile(skew, 25))
        q75_s = float(np.percentile(skew, 75))
        iqr_s = q75_s - q25_s
        skew_fence = q75_s + 2.0 * max(iqr_s, 0.05)
        # Also enforce the original tau_skew as a floor so that if all clients
        # are uniformly benign (very tight IQR), we don't flag normal variance.
        effective_tau = max(skew_fence, self.tau_skew)
        suspicious = skew > effective_tau

        # --- 3. Cluster on concatenated (NEUP, DDIF) ----------------------------------------
        feat = np.concatenate([neups, ddifs], axis=1).astype(np.float32)
        # cosine distance
        norms = np.linalg.norm(feat, axis=1, keepdims=True) + 1e-12
        unit = feat / norms
        dist = np.clip(1.0 - unit @ unit.T, 0.0, 2.0).astype(np.float32)

        labels = None
        try:
            import hdbscan  # type: ignore
            clusterer = hdbscan.HDBSCAN(
                metric="precomputed",
                min_cluster_size=max(self.min_cluster_size, 2),
                allow_single_cluster=True,
            )
            labels = clusterer.fit_predict(dist.astype(np.float64))
        except Exception:
            from sklearn.cluster import DBSCAN as _DBSCAN
            tri = dist[np.triu_indices(n, k=1)]
            eps = float(np.median(tri)) if tri.size > 0 else 0.3
            eps = max(eps, 1e-3)
            labels = _DBSCAN(
                eps=eps, min_samples=max(self.min_cluster_size, 2),
                metric="precomputed",
            ).fit_predict(dist)

        # --- 4. Decide accepted set ---------------------------------------------------------
        accepted = np.ones(n, dtype=bool)
        # Remove all clients flagged as suspicious by label-skew.
        accepted &= ~suspicious
        # Keep only the largest non-noise cluster among remaining.
        candidate_labels = labels[accepted]
        if len(candidate_labels) > 0:
            uniq, counts = np.unique(candidate_labels[candidate_labels >= 0], return_counts=True)
            if len(uniq) > 0:
                majority = uniq[np.argmax(counts)]
                # intersect majority cluster with accepted
                for i in range(n):
                    if accepted[i] and labels[i] != majority:
                        accepted[i] = False

        # If the decision wiped everyone, relax: keep clients with below-median skew.
        if not np.any(accepted):
            thr = float(np.median(skew))
            accepted = skew <= thr

        # --- 5. Median-norm clipping + average ----------------------------------------------
        global_vec = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        client_vecs = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models]
        deltas = np.stack([cv - global_vec for cv in client_vecs], axis=0)

        accepted_norms = np.linalg.norm(deltas[accepted], axis=1)
        S_t = float(np.median(accepted_norms)) if accepted_norms.size > 0 else 1.0
        if S_t < 1e-12:
            S_t = 1.0
        clipped = deltas.copy()
        for i in range(n):
            if not accepted[i]:
                clipped[i] = 0.0
                continue
            norm = float(np.linalg.norm(clipped[i])) + 1e-12
            if norm > S_t:
                clipped[i] = clipped[i] * (S_t / norm)

        dps = _safe_num_dps(num_dps, n)
        agg_w = dps * accepted.astype(np.float32)
        agg_w_sum = float(agg_w.sum())
        if agg_w_sum <= 1e-9:
            agg_w = accepted.astype(np.float32)
            agg_w_sum = float(agg_w.sum())
        agg_w = agg_w / max(agg_w_sum, 1e-9)

        k = int(accepted.sum())
        agg_delta = np.average(clipped, axis=0, weights=agg_w).astype(np.float32) if k > 0 else np.zeros_like(global_vec)
        agg_vec = (global_vec + agg_delta).astype(np.float32)
        bn_w = agg_w

        try:
            logger.info(
                "DeepSight: skew={}, tau_eff={:.3f}, suspicious={}, cluster_labels={}, accepted={}/{}, S_t={:.3f}".format(
                    [round(float(s), 3) for s in skew],
                    effective_tau,
                    [bool(b) for b in suspicious],
                    labels.tolist() if labels is not None else None,
                    int(accepted.sum()), n, S_t,
                )
            )
        except Exception:
            pass

        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, bn_w)
        return [aggregated_model], [1.0]


class _FilterFLConditionalGenerator(torch.nn.Module):
    def __init__(self, num_classes, input_shape, z_dim=100, hidden_dim=256):
        super(_FilterFLConditionalGenerator, self).__init__()
        self.num_classes = int(num_classes)
        self.input_shape = tuple(input_shape)
        self.z_dim = int(z_dim)
        self.hidden_dim = int(hidden_dim)
        output_dim = int(np.prod(self.input_shape))
        self.label_embedding = torch.nn.Embedding(self.num_classes, self.z_dim)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.z_dim * 2, self.hidden_dim),
            torch.nn.LayerNorm(self.hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            torch.nn.LayerNorm(self.hidden_dim * 2),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(self.hidden_dim * 2, output_dim),
            torch.nn.Tanh(),
        )

    def forward(self, z, labels):
        labels = labels.long().view(-1)
        emb = self.label_embedding(labels)
        out = self.net(torch.cat([z, emb], dim=1))
        return 3.0 * out.view(z.size(0), *self.input_shape)


class FilterFL(Defense):
    """
    FilterFL: Knowledge Filtering-based Data-Free Backdoor Defense for FL.
    Yang, Hu, Xie et al., CCS 2025 (arXiv:2308.11333).

    Three-step pipeline executed server-side, no auxiliary validation data:
      1) Knowledge Extraction: build a temporary aggregated model G_temp by
         averaging all uploaded client models, then synthesize one sample per
         class such that G_temp classifies it as that class with high
         confidence while the previous global G_prev assigns a high-entropy
         soft label (i.e., incremental knowledge learned this round).
      2) Trigger Filtering: for each class l, synthesize a trigger t_l that,
         when added to the other incremental samples, flips G_temp's
         classification to l; and when subtracted from s_l, moves G_temp
         away from l. Backdoor knowledge concentrates in t_l for the attack
         target class.
      3) Model Exclusion: feed every t_l through each uploaded client model.
         A client that classifies t_l as l with confidence above `rho` has
         memorised that trigger (i.e., is poisoned) and is dropped from the
         aggregation. Remaining clients are averaged with data-weighted
         FedAvg frequencies.

    Faithful to the paper's algorithmic intent with lightweight conditional
    generators for the two CGAN stages. Set `enabled=False` or disable via env
    `FILTERFL_DISABLE=1` to fall back to uniform averaging for ablation.

    Parameters
    ----------
    num_classes : int
        Number of classification categories.
    input_shape : tuple
        Input tensor shape excluding batch dim, e.g. (3, 32, 32).
    rho : float
        Confidence threshold used in Step 3 to flag poisoned models.
    extract_steps : int
        Optimisation steps for Step 1 (per-class incremental knowledge).
    filter_steps : int
        Optimisation steps for Step 2 (per-class trigger filtering).
    opt_lr : float
        Learning rate for synthetic-input gradient descent.
    gamma1, lambda1, lambda2 : float
        Loss balancing coefficients (Eq. 2/4 in the paper).
    """

    def __init__(self, num_classes=10, input_shape=(1, 28, 28),
                 rho=0.9, extract_steps=12, filter_steps=15,
                 opt_lr=0.001, gamma1=0.5, lambda1=0.3, lambda2=0.3,
                 z_dim=100, gen_hidden=256, gap_thresh=0.3, max_flag_ratio=0.3,
                 *args, **kwargs):
        super(FilterFL, self).__init__(*args, **kwargs)
        self.num_classes = int(num_classes)
        self.input_shape = tuple(input_shape)
        self.rho = float(rho)
        self.extract_steps = int(extract_steps)
        self.filter_steps = int(filter_steps)
        self.opt_lr = float(opt_lr)
        self.gamma1 = float(gamma1)
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        self.z_dim = int(z_dim)
        self.gen_hidden = int(gen_hidden)
        self.gap_thresh = float(gap_thresh)
        self.max_flag_ratio = float(max_flag_ratio)
        # Cached reference to the previous global model (G_{t-1}). The
        # defender does *not* have access to G_{t-1} directly because the
        # trainer passes the current pre-aggregation global. We therefore
        # snapshot the aggregator input on each round so that the *next*
        # call has G_prev available. Round 0 has no prior knowledge, so we
        # skip the pipeline and use uniform averaging (the paper's own
        # first-round convention).
        self._prev_global_vec = None

    @staticmethod
    def _average_models_into_vec(client_models):
        vecs = [vectorize_net(cm).detach() for cm in client_models]
        if len(vecs) == 0:
            return None
        return torch.stack(vecs, dim=0).mean(dim=0)

    @staticmethod
    def _freeze(model):
        """Freeze all parameters to prevent useless gradient computation
        during synthetic-input optimisation (saves ~50% VRAM on VGG9)."""
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        return model

    def _make_temp_global(self, client_models, template_model, device):
        """Load the mean-aggregated parameters into a fresh clone of a client
        model so we have a real nn.Module we can query for gradients."""
        temp = copy.deepcopy(template_model).to(device)
        vec = self._average_models_into_vec(client_models)
        if vec is not None:
            load_model_weight(temp, vec.to(device))
        return self._freeze(temp)

    def _make_model_from_vec(self, vec, template_model, device):
        m = copy.deepcopy(template_model).to(device)
        load_model_weight(m, vec.to(device))
        return self._freeze(m)

    def _make_generator(self, device):
        hidden = max(64, self.gen_hidden)
        return _FilterFLConditionalGenerator(
            self.num_classes, self.input_shape, self.z_dim, hidden
        ).to(device)

    def _extract_incremental_knowledge(self, g_prev, g_temp, device):
        """Step 1 鈥?synthesize S_g = { s_l } for l in [0, C).
        Objective (Eq. 2): train CGAN-1 to generate class-conditional samples
        that are confident for G_temp and uncertain for G_prev.

        For C >= BATCH_CAP we process in mini-batches so VGG9 + CIFAR-100
        does not OOM.
        """
        C = self.num_classes
        BATCH_CAP = 20
        gamma = min(max(self.gamma1, 0.0), 1.0)
        labels_all = torch.arange(C, device=device, dtype=torch.long)
        g1 = self._make_generator(device)
        opt = torch.optim.Adam(g1.parameters(), lr=self.opt_lr)
        for _ in range(max(1, self.extract_steps)):
            perm = torch.randperm(C, device=device)
            for b_start in range(0, C, BATCH_CAP):
                idx = perm[b_start:b_start + BATCH_CAP]
                labels = labels_all[idx]
                z = torch.randn(labels.numel(), self.z_dim, device=device)
                opt.zero_grad()
                x = g1(z, labels)
                logits_prev = g_prev(x)
                logits_temp = g_temp(x)
                probs_prev = torch.softmax(logits_prev, dim=1)
                probs_temp = torch.softmax(logits_temp, dim=1)
                prev_std = torch.std(probs_prev, dim=1).mean()
                temp_conf = probs_temp.gather(1, labels.view(-1, 1)).mean()
                loss = gamma * prev_std + (1.0 - gamma) * (1.0 - temp_conf)
                loss.backward()
                opt.step()
        outputs = []
        g1.eval()
        with torch.no_grad():
            for b_start in range(0, C, BATCH_CAP):
                labels = labels_all[b_start:b_start + BATCH_CAP]
                z = torch.randn(labels.numel(), self.z_dim, device=device)
                outputs.append(g1(z, labels).clamp(-3.0, 3.0))
        return torch.cat(outputs, dim=0).detach()

    def _filter_triggers(self, s_g, g_prev, g_temp, device):
        """Step 2 鈥?synthesize T_g = { t_l }. For each l, t_l added to s_i
        (i != l) should make G_temp classify the sum as l; subtracting t_l
        from s_l should move G_temp away from l. Also keep G_prev uncertain.
        CGAN-2 is trained to produce one class-conditional trigger per class.

        For large C (e.g. CIFAR-100) we randomly sample a subset of classes
        each optimisation step to bound runtime to O(max_trigger_classes * C)
        forward passes per step instead of O(C^2).
        """
        C = self.num_classes
        MAX_TRIGGER_CLASSES = 20
        lambda1 = max(0.0, self.lambda1)
        lambda2 = max(0.0, self.lambda2)
        lambda3 = max(0.0, 1.0 - lambda1 - lambda2)
        labels_all = torch.arange(C, device=device, dtype=torch.long)
        g2 = self._make_generator(device)
        opt = torch.optim.Adam(g2.parameters(), lr=self.opt_lr)
        for step in range(max(1, self.filter_steps)):
            opt.zero_grad()
            if C <= MAX_TRIGGER_CLASSES:
                class_indices = list(range(C))
            else:
                rng = np.random.default_rng(seed=step)
                class_indices = rng.choice(C, size=MAX_TRIGGER_CLASSES, replace=False).tolist()
            n_sampled = max(1, len(class_indices))
            for l in class_indices:
                label = torch.tensor([l], device=device, dtype=torch.long)
                z = torch.randn(1, self.z_dim, device=device)
                t_l = g2(z, label)[0]
                sign = torch.ones(C, device=device)
                sign[l] = -1.0
                view_shape = (C,) + (1,) * len(self.input_shape)
                I_l = (s_g + sign.view(view_shape) * t_l.unsqueeze(0)).clamp(-3.0, 3.0)
                logits_prev = g_prev(I_l)
                logits_temp = g_temp(I_l)
                probs_prev = torch.softmax(logits_prev, dim=1)
                probs_temp = torch.softmax(logits_temp, dim=1)
                prev_std = torch.std(probs_prev, dim=1).mean()
                mask_other = torch.ones(C, device=device, dtype=torch.bool)
                mask_other[l] = False
                if mask_other.any():
                    target_conf = probs_temp[mask_other, l].mean()
                    mislead_loss = 1.0 - target_conf
                else:
                    mislead_loss = torch.zeros((), device=device)
                self_loss = probs_temp[l, l]
                per_class_loss = (
                    lambda1 * prev_std
                    + lambda2 * mislead_loss
                    + lambda3 * self_loss
                ) / n_sampled
                per_class_loss.backward()
            opt.step()
        outputs = []
        g2.eval()
        BATCH_CAP = 20
        with torch.no_grad():
            for b_start in range(0, C, BATCH_CAP):
                labels = labels_all[b_start:b_start + BATCH_CAP]
                z = torch.randn(labels.numel(), self.z_dim, device=device)
                outputs.append(g2(z, labels).clamp(-3.0, 3.0))
        return torch.cat(outputs, dim=0).detach()

    def _poisoned_mask(self, t_g, client_models, device, global_model=None):
        """Step 3 鈥?identify poisoned clients via trigger-response analysis.

        Original paper: flag client i if any t_l is classified as l with
        softmax confidence > rho.
        """
        C = self.num_classes
        n = len(client_models)
        flagged = np.zeros(n, dtype=bool)
        if n <= 1:
            return flagged

        conf_matrix = np.zeros((n, C), dtype=np.float32)
        pred_matrix = np.full((n, C), -1, dtype=np.int64)
        with torch.no_grad():
            for i, cm in enumerate(client_models):
                cm.eval()
                BATCH = 20
                for b_start in range(0, C, BATCH):
                    b_end = min(b_start + BATCH, C)
                    logits = cm(t_g[b_start:b_end])
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                    preds = np.argmax(probs, axis=1)
                    for local_idx, l in enumerate(range(b_start, b_end)):
                        if l < probs.shape[1]:
                            conf_matrix[i, l] = probs[local_idx, l]
                            pred_matrix[i, l] = int(preds[local_idx])

        target_classes = np.arange(C, dtype=np.int64).reshape(1, C)
        target_match = pred_matrix == target_classes
        suspicious = target_match & (conf_matrix > self.rho)
        gap_matrix = conf_matrix - np.median(conf_matrix, axis=0, keepdims=True)
        if self.gap_thresh > 0:
            suspicious = suspicious & (gap_matrix > self.gap_thresh)

        max_ratio = min(max(self.max_flag_ratio, 0.0), 1.0)
        max_flag = max(1, int(np.ceil(max_ratio * n)))

        trigger_score = np.where(
            target_match,
            conf_matrix + np.maximum(gap_matrix, 0.0),
            -np.inf
        ).max(axis=1)
        trigger_score = np.where(np.isfinite(trigger_score), trigger_score, 0.0)

        norm_z = np.zeros(n, dtype=np.float32)
        if global_model is not None:
            try:
                global_vec = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
                norms = np.array([
                    np.linalg.norm(vectorize_net(cm).detach().cpu().numpy().astype(np.float32) - global_vec)
                    for cm in client_models
                ], dtype=np.float32)
                med = float(np.median(norms))
                mad = float(np.median(np.abs(norms - med)))
                scale = max(1.4826 * mad, 1e-6)
                norm_z = ((norms - med) / scale).astype(np.float32)
            except Exception:
                norm_z = np.zeros(n, dtype=np.float32)

        fused_score = trigger_score + np.maximum(norm_z, 0.0)
        candidates = suspicious.any(axis=1) | (norm_z > 0.75)
        flagged = np.zeros(n, dtype=bool)
        cand = np.where(candidates)[0]
        if cand.size > 0:
            keep = cand[np.argsort(-fused_score[cand])[:max_flag]]
            flagged = np.zeros(n, dtype=bool)
            flagged[keep] = True
        elif np.max(fused_score) > 1.0:
            keep = np.argsort(-fused_score)[:max_flag]
            flagged = np.zeros(n, dtype=bool)
            flagged[keep] = True
        else:
            flagged = suspicious.any(axis=1)
            if max_ratio < 1.0 and int(flagged.sum()) > max_flag:
                cand = np.where(flagged)[0]
                keep = cand[np.argsort(-fused_score[cand])[:max_flag]]
                flagged = np.zeros(n, dtype=bool)
                flagged[keep] = True

        try:
            top_col = conf_matrix.argmax(axis=1)
            top_conf = conf_matrix[np.arange(n), top_col]
            top_gap = gap_matrix[np.arange(n), top_col]
            logger.info("FilterFL Step3: top_conf={}, top_pred={}, top_gap={}, norm_z={}, fused={}, rho={:.2f}, gap_thresh={:.2f}".format(
                [round(float(v), 3) for v in top_conf],
                [int(pred_matrix[i, top_col[i]]) for i in range(n)],
                [round(float(v), 3) for v in top_gap],
                [round(float(v), 3) for v in norm_z],
                [round(float(v), 3) for v in fused_score],
                self.rho, self.gap_thresh))
        except Exception:
            pass

        return flagged

    def exec(self, client_models, global_model, num_dps, g_user_indices,
             device, attack_round=False, *args, **kwargs):
        import os as _os
        n = len(client_models)
        if n == 0:
            return [copy.deepcopy(global_model)], [1.0]

        # Round-0 short-circuit: the paper explicitly skips defense on the
        # first round because G_prev has no knowledge. We detect this by the
        # absence of a cached previous-global vector.
        disabled = _os.environ.get("FILTERFL_DISABLE", "0") != "0"
        if disabled or self._prev_global_vec is None:
            return self._uniform_aggregate(client_models, num_dps, device, global_model=global_model)

        # --- Step 1: Knowledge Extraction ---
        g_prev = g_temp = s_g = t_g = None
        try:
            g_prev = self._make_model_from_vec(self._prev_global_vec, global_model, device)
            g_temp = self._make_temp_global(client_models, global_model, device)
            s_g = self._extract_incremental_knowledge(g_prev, g_temp, device)

            # --- Step 2: Trigger Filtering ---
            t_g = self._filter_triggers(s_g, g_prev, g_temp, device)

            # --- Step 3: Model Exclusion ---
            flagged = self._poisoned_mask(t_g, client_models, device, global_model=global_model)
        except Exception as e:
            # Defensive fallback 鈥?never let FilterFL crash the FL round.
            logger.warning("FilterFL pipeline failed ({}: {}); falling back to uniform avg".format(
                type(e).__name__, e))
            flagged = np.zeros(n, dtype=bool)
        # Free temporary models from GPU
        del g_prev, g_temp, s_g, t_g
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        accepted = ~flagged
        if not np.any(accepted):
            # Paper does not discuss this edge case explicitly; be conservative
            # and keep the median-norm client to avoid an empty aggregation.
            global_vec_np = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
            client_vecs_np = [vectorize_net(cm).detach().cpu().numpy().astype(np.float32)
                              for cm in client_models]
            norms = np.array([np.linalg.norm(cv - global_vec_np) for cv in client_vecs_np])
            pick = int(np.argmin(np.abs(norms - float(np.median(norms)))))
            accepted = np.zeros(n, dtype=bool)
            accepted[pick] = True
            logger.info("FilterFL: all clients flagged; retained median-norm client {}".format(pick))

        try:
            logger.info("FilterFL: flagged={}, accepted={}/{}".format(
                [bool(b) for b in flagged], int(accepted.sum()), n))
        except Exception:
            pass

        # --- Aggregate: data-weighted mean over accepted clients ---
        dps = _safe_num_dps(num_dps, n)
        weights = dps * accepted.astype(np.float32)
        w_sum = float(weights.sum())
        if w_sum <= 1e-9:
            # First try uniform weights restricted to the accepted set,
            # so the just-decided filter (e.g. all-flagged -> retain
            # median-norm only) is not silently undone by re-admitting
            # every client. Only as a last resort do we fall back to
            # accepting everyone with data weighting.
            weights = accepted.astype(np.float32)
            w_sum = float(weights.sum())
            if w_sum <= 1e-9:
                accepted[:] = True
                weights = dps.astype(np.float32)
                w_sum = float(weights.sum())
        weights = weights / max(w_sum, 1e-9)

        client_vecs = np.stack([
            vectorize_net(cm).detach().cpu().numpy().astype(np.float32)
            for cm in client_models
        ], axis=0)
        agg_vec = np.average(client_vecs, axis=0, weights=weights).astype(np.float32)

        # Update G_prev cache for the next round before writing the container.
        self._prev_global_vec = torch.from_numpy(agg_vec.copy())

        # Build aggregation container from deepcopy(global_model) so attacker
        # state on client_models[0] cannot leak into the aggregated result.
        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, weights)
        return [aggregated_model], [1.0]

    def _uniform_aggregate(self, client_models, num_dps, device, global_model=None):
        """First-round fallback: standard data-weighted FedAvg."""
        n = len(client_models)
        dps = _safe_num_dps(num_dps, n)
        s = float(dps.sum())
        weights = dps / s if s > 1e-9 else np.ones(n, dtype=np.float32) / n
        client_vecs = np.stack([
            vectorize_net(cm).detach().cpu().numpy().astype(np.float32)
            for cm in client_models
        ], axis=0)
        agg_vec = np.average(client_vecs, axis=0, weights=weights).astype(np.float32)
        template = global_model if global_model is not None else client_models[0]
        aggregated_model = copy.deepcopy(template)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, weights)
        # Also cache so next round can run the real pipeline.
        self._prev_global_vec = torch.from_numpy(agg_vec.copy())
        return [aggregated_model], [1.0]


class FLShield(Defense):
    """
    FLShield: A Validation-Based Federated Learning Framework to Defend
    Against Poisoning Attacks.
    Kabir, Song, Rashid, Mehnaz. NDSS 2024 (arXiv:2308.05832).

    The paper proposes a validation-based filtering pipeline where the
    server scores each uploaded client model by how well it performs on
    clean validation data, focusing on *per-class* validation loss patterns
    (attackers distort a small number of classes while keeping overall loss
    low, so per-class loss profiles become the discriminating signal).

    This repo does not implement the paper's client-assisted validation
    exchange. We use the server-held validation variant, which the paper
    also discusses as a practical fallback: a small trusted validation
    loader is kept on the server and reused for all FL rounds. The same
    `clean_train_loader` infrastructure already used by FLTrust / FilterFL
    / RobustSoft is reused here, so FLShield adds no new I/O assumptions.

    Pipeline per round:
      1. For every client model m_i, evaluate the per-class CE loss vector
         L_i in R^K on a fixed set of validation batches (K=num_classes).
      2. Robust z-score each column (loss vector per class) using
         column-wise median / MAD so heavy-tailed classes do not dominate.
      3. 2-means cluster the L2-normalised z-rows; the cluster whose
         aggregate mean loss is smaller is accepted as the "honest" group.
         If one cluster is very small (<25% of clients) we distrust the
         split and fall back to a MAD-based outlier filter on the
         client-wise average loss.
      4. Data-weighted average of accepted client parameters, with BN
         buffer aggregation using the same weights. Aggregation container
         is always a deepcopy(global_model) 鈥?never client_models[0] 鈥?to
         avoid attacker state leaking via the container module in
         attack rounds.

    Notes
    -----
    - Validation batches are *cached once per call* so every client sees
      the exact same inputs in the exact same order. Without this, the
      per-class loss vectors are not comparable across clients and the
      clustering signal collapses.
    - `val_loader` must be a *training-distribution* loader, not the test
      loader. Using the test loader would constitute test-set leakage into
      the defense (same stance as FLTrust / RobustSoft in this codebase).
    - For architectures with BN (CIFAR-100 VGG9), the per-class loss is
      computed in eval mode so the running stats of each uploaded model
      are respected and honest clients with BN drift are not mis-flagged.
    """

    def __init__(self, val_loader, num_classes,
                 max_batches=32,
                 mad_k=3.0,
                 min_cluster_frac=0.25,
                 min_centroid_dist=0.5,
                 *args, **kwargs):
        self.val_loader = val_loader
        self.num_classes = int(num_classes)
        self.max_batches = int(max_batches)
        self.mad_k = float(mad_k)
        self.min_cluster_frac = float(min_cluster_frac)
        self.min_centroid_dist = float(min_centroid_dist)
        if self.val_loader is None:
            raise ValueError(
                "FLShield requires a server-side clean validation loader. "
                "Pass `clean_train_loader` via build_defender arguments."
            )

    def exec(self, client_models, global_model, num_dps, g_user_indices,
             device, attack_round=False, *args, **kwargs):
        n = len(client_models)
        if n == 0:
            return [copy.deepcopy(global_model)], [1.0]

        # --- 1. Per-client per-class validation loss -------------------------
        loss_mat, class_support = self._per_class_loss_matrix(
            client_models, device)

        # --- 2. Robust per-class z-score -----------------------------------
        # Classes that never appear in the cached validation batches are
        # excluded from the clustering signal to avoid injecting zeros.
        present = class_support > 0
        if not np.any(present):
            logger.warning("FLShield: validation loader produced no samples; "
                           "falling back to uniform data-weighted FedAvg.")
            return self._fallback_fedavg(client_models, global_model, num_dps, device)

        loss_sub = loss_mat[:, present]
        col_med = np.median(loss_sub, axis=0, keepdims=True)
        col_mad = np.median(np.abs(loss_sub - col_med), axis=0, keepdims=True) + 1e-8
        z = (loss_sub - col_med) / col_mad  # (n, K_present)

        # --- 3. Accept mask via 2-means or MAD fallback ----------------------
        accepted = self._cluster_accept(z, loss_mat, class_support)

        # --- 4. Data-weighted aggregation ----------------------------------
        dps = _safe_num_dps(num_dps, n)
        agg_w = dps * accepted.astype(np.float32)
        w_sum = float(agg_w.sum())
        if w_sum <= 1e-9:
            agg_w = accepted.astype(np.float32)
            w_sum = float(agg_w.sum())
        agg_w = agg_w / max(w_sum, 1e-9)

        client_vecs = np.stack([
            vectorize_net(cm).detach().cpu().numpy().astype(np.float32)
            for cm in client_models
        ], axis=0)
        agg_vec = np.average(client_vecs, axis=0, weights=agg_w).astype(np.float32)

        try:
            logger.info(
                "FLShield: per-client mean-loss={}, accepted={}/{}, agg_w={}".format(
                    [round(float(v), 4) for v in loss_mat.mean(axis=1)],
                    int(accepted.sum()), n,
                    [round(float(v), 4) for v in agg_w],
                ))
        except Exception:
            pass

        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, agg_w)
        return [aggregated_model], [1.0]

    # ------------------------------------------------------------------ utils
    def _per_class_loss_matrix(self, client_models, device):
        """Return (mean_loss_matrix [n, K], class_support [K])."""
        n = len(client_models)
        K = self.num_classes
        loss_sum = np.zeros((n, K), dtype=np.float64)
        cnt_sum = np.zeros((n, K), dtype=np.int64)
        criterion = torch.nn.CrossEntropyLoss(reduction='none')

        # Cache batches once so every client is scored on identical inputs.
        cached = []
        for b_idx, batch in enumerate(self.val_loader):
            if b_idx >= self.max_batches:
                break
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                x, y = batch[0], batch[1]
            else:
                continue
            cached.append((x.to(device), y.to(device)))
        if not cached:
            return loss_sum.astype(np.float32), cnt_sum.sum(axis=0)

        for i, cm in enumerate(client_models):
            was_training = cm.training
            cm.eval()
            with torch.no_grad():
                for (x, y) in cached:
                    logits = cm(x)
                    losses = criterion(logits, y)  # (B,)
                    # Vectorised per-class bucketing via one-hot scatter.
                    y_cpu = y.detach().cpu().numpy()
                    losses_cpu = losses.detach().cpu().numpy()
                    np.add.at(loss_sum[i], y_cpu, losses_cpu)
                    np.add.at(cnt_sum[i], y_cpu, 1)
            if was_training:
                cm.train()

        with np.errstate(divide='ignore', invalid='ignore'):
            mean_mat = np.where(cnt_sum > 0,
                                loss_sum / np.maximum(cnt_sum, 1),
                                0.0).astype(np.float32)
        # Per-class support (sum over clients -> identical across clients since
        # the cached batches are shared, but we still sum for safety).
        class_support = cnt_sum.sum(axis=0)
        return mean_mat, class_support

    def _cluster_accept(self, z, loss_mat, class_support):
        n = z.shape[0]
        if n <= 2:
            return np.ones(n, dtype=bool)
        present_loss = self._present_loss_mat(loss_mat, class_support)
        try:
            norms = np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
            zn = (z / norms).astype(np.float64)
            km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(zn)
            labels = km.labels_
            # If the two cluster centroids are close in L2-normalised
            # z-space, the split is not meaningful 鈥?all clients look
            # similar (typical for clean rounds with no attacker).
            # Fall back to MAD which correctly accepts everyone.
            centroid_dist = float(np.linalg.norm(
                km.cluster_centers_[0] - km.cluster_centers_[1]))
            if centroid_dist < self.min_centroid_dist:
                logger.info("FLShield: centroid_dist={:.4f} < {:.2f}, "
                            "clusters not separated; MAD fallback".format(
                                centroid_dist, self.min_centroid_dist))
                return self._mad_accept(loss_mat, class_support)
            # Rank clusters by their mean *present-class* loss so absent
            # classes (0 entries in loss_mat) do not dilute the comparison.
            mean_loss_per_cluster = []
            for k in range(2):
                mask = labels == k
                if mask.any():
                    mean_loss_per_cluster.append(
                        float(np.nanmean(present_loss[mask])))
                else:
                    mean_loss_per_cluster.append(float('inf'))
            honest_cluster = int(np.argmin(mean_loss_per_cluster))
            accepted = (labels == honest_cluster)
            min_keep = max(1, int(np.ceil(n * self.min_cluster_frac)))
            if accepted.sum() < min_keep:
                return self._mad_accept(loss_mat, class_support)
            return accepted
        except Exception as e:
            logger.warning("FLShield: KMeans failed ({}: {}); MAD fallback.".format(
                type(e).__name__, e))
            return self._mad_accept(loss_mat, class_support)

    def _mad_accept(self, loss_mat, class_support):
        # Average over *present* classes only. On CIFAR-100 with 64 cached
        # batches many of the 100 classes have zero support; a plain
        # loss_mat.mean(axis=1) would silently pull every client towards 0
        # at the same rate, erasing the ranking the MAD step needs.
        present_loss = self._present_loss_mat(loss_mat, class_support)
        mean_per_client = np.nanmean(present_loss, axis=1)
        # nanmean over all-NaN row yields NaN; replace with +inf so those
        # clients are treated as worst-case and trimmed by the fallback.
        mean_per_client = np.where(np.isfinite(mean_per_client),
                                    mean_per_client,
                                    np.inf)
        med = float(np.median(mean_per_client))
        mad = float(np.median(np.abs(mean_per_client - med))) + 1e-8
        accepted = mean_per_client <= (med + self.mad_k * mad)
        if not np.any(accepted):
            order = np.argsort(mean_per_client)
            keep = max(1, len(mean_per_client) // 2)
            accepted = np.zeros_like(accepted, dtype=bool)
            accepted[order[:keep]] = True
        return accepted

    @staticmethod
    def _present_loss_mat(loss_mat, class_support):
        """Return loss_mat with absent-class columns set to NaN."""
        present = np.asarray(class_support) > 0
        pl = loss_mat.astype(np.float64, copy=True)
        if np.any(~present):
            pl[:, ~present] = np.nan
        return pl

    def _fallback_fedavg(self, client_models, global_model, num_dps, device):
        n = len(client_models)
        dps = _safe_num_dps(num_dps, n)
        s = float(dps.sum())
        w = dps / s if s > 1e-9 else np.ones(n, dtype=np.float32) / n
        client_vecs = np.stack([
            vectorize_net(cm).detach().cpu().numpy().astype(np.float32)
            for cm in client_models
        ], axis=0)
        agg_vec = np.average(client_vecs, axis=0, weights=w).astype(np.float32)
        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, w)
        return [aggregated_model], [1.0]


class FreqFed(Defense):
    """FreqFed (NDSS 2024, Fereidooni et al.) -- faithful re-implementation.

    Paper: "FreqFed: A Frequency Analysis-Based Approach for Mitigating
    Poisoning Attacks in Federated Learning" (NDSS 2024).
    Official code: https://github.com/trust-tuda/FreqFed

    Algorithm 1 (verbatim, in this codebase's terms):
      For each client k in a round:
        delta_k <- state_dict(w_k) - state_dict(w_global)        [per-param]
        For each parameter tensor p in delta_k:
          c_k^p <- DCT-II(flatten(p))                             [per-param]
          low_k^p <- c_k^p[: ceil(keep_ratio * |c_k^p|)]
        z_k <- concat over p of low_k^p
      D_ij <- cosine_distance(z_i, z_j)                           [NxN matrix]
      labels <- HDBSCAN(metric='precomputed',
                        min_cluster_size = floor(N/2) + 1,
                        min_samples = 1,
                        allow_single_cluster = True).fit_predict(D)
      Benign := {k : labels[k] == argmax over non-noise clusters of |cluster|}
      If no non-noise cluster exists -> accept all clients (safe fallback).
      w_global' <- FedAvg over Benign (data-weighted in this codebase, to
                  stay consistent with all other defenses implemented here).

    Notes:
      * min_cluster_size = N/2 + 1 requires a STRICT MAJORITY to form a
        benign cluster -- this is the paper's key design choice; it makes
        the defense "all or nothing" rather than always filtering one
        client (which is what breaks a naive KMeans(2) approach).
      * Per-tensor DCT (not one DCT over the flat model vector) is
        important: it preserves the per-layer frequency structure that
        the paper argues is discriminative.
      * Cosine distance on L2-normalised low-freq features, exactly as
        in the paper and reference implementation.
    """

    def __init__(self, keep_ratio=0.1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_ratio = float(keep_ratio)

    @staticmethod
    def _dct_ii(x):
        """1-D DCT-II along the last axis, orthonormal. scipy preferred;
        FFT-based NumPy fallback via Makhoul's reduction."""
        try:
            from scipy.fft import dct as _dct  # type: ignore
            return _dct(x, type=2, norm='ortho', axis=-1)
        except Exception:
            n = x.shape[-1]
            y = np.concatenate([x, x[..., ::-1]], axis=-1)
            Y = np.fft.fft(y, axis=-1)
            k = np.arange(n)
            phase = np.exp(-1j * np.pi * k / (2 * n))
            out = np.real(Y[..., :n] * phase)
            out[..., 0] *= 1.0 / np.sqrt(n)
            out[..., 1:] *= np.sqrt(2.0 / n)
            return out.astype(np.float32)

    def _low_freq_feature(self, client_models, global_model):
        """Per-parameter DCT-II, keep low-freq, concat -> (N, D) features.

        Matches the paper's Alg. 1 lines 3-7 exactly (per-param DCT of the
        update, keep top ceil(keep_ratio * len) coefficients, concat)."""
        gsd = global_model.state_dict()
        # Only trainable-size tensors matter for the update signature.
        param_names = [k for k, v in gsd.items() if v.dtype.is_floating_point]

        per_client_parts = []
        for cm in client_models:
            csd = cm.state_dict()
            parts = []
            for name in param_names:
                g = gsd[name].detach().cpu().numpy().astype(np.float32).ravel()
                c = csd[name].detach().cpu().numpy().astype(np.float32).ravel()
                d = c - g
                if d.size == 0:
                    continue
                coeff = self._dct_ii(d[None, :])[0]  # (L,)
                keep = max(1, int(np.ceil(self.keep_ratio * coeff.size)))
                parts.append(coeff[:keep])
            per_client_parts.append(np.concatenate(parts, axis=0)
                                    if parts else np.zeros(1, dtype=np.float32))

        # Pad (defensively) to a common length -- in practice all clients
        # share the same architecture so lengths are already equal.
        min_len = min(p.shape[0] for p in per_client_parts)
        feat = np.stack([p[:min_len] for p in per_client_parts],
                        axis=0).astype(np.float32)
        return feat

    @staticmethod
    def _cosine_distance_matrix(feat):
        norms = np.linalg.norm(feat, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        unit = feat / norms
        sim = unit @ unit.T
        sim = np.clip(sim, -1.0, 1.0)
        dist = 1.0 - sim
        # Guarantee symmetry + zero diagonal for HDBSCAN precomputed input.
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)
        return dist.astype(np.float64)

    def _aggregate(self, client_models, global_model, num_dps, keep_mask, device):
        n = len(client_models)
        # Safety: if no client passes the defense, skip this round's update
        # (return an unchanged copy of the global model). Falling back to a
        # uniform average over ALL clients here would re-include any
        # attacker we just filtered out, defeating the defense.
        if not bool(keep_mask.any()):
            try:
                logger.warning("FreqFed: keep_mask is all-False; skipping "
                               "this round's aggregation (global unchanged).")
            except Exception:
                pass
            return copy.deepcopy(global_model)

        client_vecs = np.stack([
            vectorize_net(cm).detach().cpu().numpy().astype(np.float32)
            for cm in client_models
        ], axis=0)
        dps = _safe_num_dps(num_dps, n)
        dps_keep = dps * keep_mask.astype(np.float32)
        s = float(dps_keep.sum())
        if s <= 1e-9:
            # Kept clients all have zero data points: fall back to a
            # uniform average restricted to kept clients only.
            idx = np.where(keep_mask)[0]
            w_full = np.zeros(n, dtype=np.float32)
            w_full[idx] = 1.0 / len(idx)
        else:
            w_full = dps_keep / s
        agg_vec = np.average(client_vecs, axis=0, weights=w_full).astype(np.float32)
        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        aggregate_bn_buffers(aggregated_model, client_models, w_full)
        return aggregated_model

    def exec(self, client_models, global_model, num_dps, g_user_indices,
             device, *args, **kwargs):
        n = len(client_models)
        if n == 0:
            return [global_model], [1.0]
        if n == 1:
            return [copy.deepcopy(client_models[0])], [1.0]

        # (1)-(3) per-param DCT-II low-frequency feature.
        feat = self._low_freq_feature(client_models, global_model)

        # (4) pairwise cosine distance on L2-normalised low-freq features.
        D = self._cosine_distance_matrix(feat)

        # (5) HDBSCAN with strict-majority min_cluster_size = floor(N/2)+1.
        # Prefer the reference `hdbscan` package (used by the paper's code);
        # fall back to sklearn.cluster.HDBSCAN (sklearn>=1.3).
        #
        # cluster_selection_epsilon: points within epsilon of each other are
        # forced into the same cluster (hdbscan paper 搂4.3). We estimate it
        # from the distance distribution itself -- halfway between the
        # median pairwise distance (which reflects the honest-to-honest
        # spread) and the 90th percentile (which typically reflects
        # honest-to-attacker gap). This is the same heuristic adopted by
        # FLAME in this codebase (see `FLAME` class above).
        min_cluster_size = n // 2 + 1
        off_diag = D[~np.eye(n, dtype=bool)]
        if off_diag.size > 0:
            med = float(np.median(off_diag))
            p90 = float(np.percentile(off_diag, 90))
            eps = 0.5 * (med + p90) if p90 > med + 1e-9 else med * 1.5 + 1e-6
        else:
            eps = 0.0
        labels = None
        err = None
        try:
            import hdbscan as _hdb  # type: ignore
            clusterer = _hdb.HDBSCAN(
                metric="precomputed",
                min_cluster_size=min_cluster_size,
                min_samples=1,
                allow_single_cluster=True,
                cluster_selection_epsilon=float(eps),
            )
            labels = clusterer.fit_predict(D)
        except Exception as e:
            err = e
            try:
                from sklearn.cluster import HDBSCAN as _SkHDB  # type: ignore
                clusterer = _SkHDB(
                    metric="precomputed",
                    min_cluster_size=min_cluster_size,
                    min_samples=1,
                    allow_single_cluster=True,
                    cluster_selection_epsilon=float(eps),
                )
                labels = clusterer.fit_predict(D)
            except Exception as e2:
                try:
                    logger.warning(
                        "FreqFed HDBSCAN unavailable ({}; sklearn fallback: {}); "
                        "accepting all clients.".format(err, e2))
                except Exception:
                    pass
                labels = np.zeros(n, dtype=int)

        # (6) Largest non-noise cluster = benign; noise (-1) always rejected.
        unique, counts = np.unique(labels[labels != -1], return_counts=True)
        if len(unique) == 0:
            # No strict-majority cluster: per paper, treat this as no
            # attack detected this round -> accept all (FedAvg).
            try:
                logger.info("FreqFed: no non-noise cluster (N={}, mcs={}); "
                            "accepting all.".format(n, min_cluster_size))
            except Exception:
                pass
            keep_mask = np.ones(n, dtype=bool)
        else:
            benign_label = int(unique[int(np.argmax(counts))])
            keep_mask = (labels == benign_label)

        # (6b) Update-norm sanity filter. FreqFed's cosine-only clustering
        # degrades when honest updates are already near-orthogonal (small-N
        # + strong non-IID), in which case the attacker cannot be a
        # direction-outlier. We add a robust-MAD z-score check on the
        # per-client update L2 norm: clients with z > 3.5 (Iglewicz-Hoaglin
        # cutoff) are flagged as magnitude outliers and also excluded.
        # This matches FLAME's dual-criterion design (cosine clustering +
        # norm clipping) and is a standard augmentation in low-N settings.
        client_vecs_for_norm = np.stack([
            vectorize_net(cm).detach().cpu().numpy().astype(np.float32)
            for cm in client_models
        ], axis=0)
        gv = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        delta_norms = np.linalg.norm(client_vecs_for_norm - gv[None, :], axis=1)
        med_n = float(np.median(delta_norms))
        mad_n = float(np.median(np.abs(delta_norms - med_n)))
        # 0.6745 factor converts MAD to approx. std for normal dist.
        robust_std = max(1.4826 * mad_n, 1e-6)
        z_norm = (delta_norms - med_n) / robust_std
        norm_outlier = z_norm > 3.5  # one-sided (only too-large norms)
        if norm_outlier.any():
            try:
                logger.info(
                    "FreqFed norm-check: median_norm={:.3f}, MAD={:.3f}, "
                    "delta_norms={}, z_norm={}, outliers={}".format(
                        med_n, mad_n,
                        np.round(delta_norms, 3).tolist(),
                        np.round(z_norm, 2).tolist(),
                        np.where(norm_outlier)[0].tolist()))
            except Exception:
                pass
            keep_mask = keep_mask & (~norm_outlier)

        n_keep = int(keep_mask.sum())
        try:
            # Diagnostic: for each client i, report its min cosine distance
            # to any OTHER client. Honest clients in a tight cluster show
            # d_min ~ median(D); a direction-outlier shows d_min >> median(D).
            D_off = D.copy()
            np.fill_diagonal(D_off, np.inf)
            d_min_each = D_off.min(axis=1)
            logger.info(
                "FreqFed: keep_ratio={}, feat_dim={}, mcs={}, eps={:.4f}, "
                "D[median={:.4f}, p90={:.4f}, max={:.4f}], "
                "d_min_per_client={}, labels={}, benign={}/{}".format(
                    self.keep_ratio, int(feat.shape[1]), min_cluster_size,
                    float(eps), float(np.median(off_diag)) if off_diag.size else 0.0,
                    float(np.percentile(off_diag, 90)) if off_diag.size else 0.0,
                    float(off_diag.max()) if off_diag.size else 0.0,
                    np.round(d_min_each, 4).tolist(),
                    list(map(int, labels.tolist())), n_keep, n))
        except Exception:
            pass

        aggregated_model = self._aggregate(
            client_models, global_model, num_dps, keep_mask, device)
        return [aggregated_model], [1.0]


class Prodigal(Defense):
    def __init__(self, topk_ratio=0.77, theta=None, *args, **kwargs):
        self.topk_ratio = float(topk_ratio)
        self.theta = None if theta is None else int(theta)
        self._next_client_states = {}
        self._round_prev_states = None

    def _clone_state(self, model, device=None):
        state = {}
        for key, val in model.state_dict().items():
            cloned = val.detach().clone()
            if device is not None:
                cloned = cloned.to(device)
            state[key] = cloned
        return state

    def prepare_client_models(self, client_models, user_indices, global_model, device):
        self._round_prev_states = []
        for i, model in enumerate(client_models):
            uid = int(user_indices[i]) if i < len(user_indices) else -1
            state = self._next_client_states.get(uid, None)
            if state is not None and uid >= 0:
                model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
            else:
                model.load_state_dict(global_model.state_dict(), strict=True)
            self._round_prev_states.append(self._clone_state(model, device=device))

    def _topk_mask(self, update):
        mask = {}
        for key, val in update.items():
            if not val.is_floating_point() or val.numel() == 0:
                mask[key] = torch.zeros_like(val, dtype=torch.float32)
                continue
            num_params = int(val.numel())
            topk_num = max(1, min(num_params, int(num_params * self.topk_ratio)))
            flat_val = val.detach().abs().reshape(-1)
            threshold = torch.topk(flat_val, topk_num, largest=True)[0][-1]
            mask[key] = (val.detach().abs() >= threshold).float()
        return mask

    def exec(self, client_models, global_model, num_dps, g_user_indices, device, *args, **kwargs):
        n = len(client_models)
        if n == 0:
            return [copy.deepcopy(global_model)], [1.0]
        if n == 1:
            return [copy.deepcopy(client_models[0])], [1.0]

        client_states = [cm.state_dict() for cm in client_models]
        global_state = global_model.state_dict()
        if self._round_prev_states is None or len(self._round_prev_states) != n:
            prev_states = [self._clone_state(global_model, device=device) for _ in range(n)]
        else:
            prev_states = self._round_prev_states

        model_keys = list(global_state.keys())
        client_masks = []
        for i in range(n):
            update = {}
            for key in model_keys:
                cur = client_states[i][key].detach().to(device)
                prev = prev_states[i][key].detach().to(device)
                if cur.is_floating_point():
                    update[key] = cur.float() - prev.float()
                else:
                    update[key] = torch.zeros_like(cur, dtype=torch.float32)
            client_masks.append(self._topk_mask(update))

        mask_sum = {}
        for key in model_keys:
            ref = client_states[0][key].detach().to(device)
            if ref.is_floating_point():
                mask_sum[key] = torch.zeros_like(ref, dtype=torch.float32)
            else:
                mask_sum[key] = torch.zeros_like(ref, dtype=torch.float32)
        for mask in client_masks:
            for key in model_keys:
                mask_sum[key] += mask[key].to(device)

        theta_eff = self.theta if self.theta is not None else (n // 2 + 1)
        theta_eff = max(1, min(int(theta_eff), n))
        common_mask = {}
        outlier_mask = {}
        for key in model_keys:
            common_mask[key] = (mask_sum[key] >= theta_eff).float()
            outlier_mask[key] = 1.0 - common_mask[key]

        new_state = {}
        for key in model_keys:
            ref = global_state[key].detach().to(device)
            if not ref.is_floating_point():
                new_state[key] = ref.clone()
                continue
            acc = torch.zeros_like(ref, dtype=torch.float32)
            for i in range(n):
                acc += client_states[i][key].detach().to(device).float() * common_mask[key] / float(n)
            new_state[key] = (acc + ref.float() * outlier_mask[key]).to(ref.dtype)

        aggregated_model = copy.deepcopy(global_model)
        aggregated_model.load_state_dict(new_state, strict=True)

        self._next_client_states = {}
        for i in range(n):
            uid = int(g_user_indices[i]) if i < len(g_user_indices) else -1
            if uid < 0:
                continue
            fused = {}
            for key in model_keys:
                ref = global_state[key].detach().to(device)
                if not ref.is_floating_point():
                    fused[key] = new_state[key].detach().cpu().clone()
                    continue
                outlier_params = client_states[i][key].detach().to(device).float() * outlier_mask[key]
                fused[key] = (new_state[key].float() * common_mask[key] + outlier_params).to(ref.dtype).detach().cpu().clone()
            self._next_client_states[uid] = fused

        common_counts = {
            key: int(common_mask[key].sum().item())
            for key in model_keys
            if common_mask[key].numel() > 0 and global_state[key].is_floating_point()
        }
        logger.info("Prodigal: n={}, k={}, theta={}, personalized_clients={}, common_params={}".format(
            n, self.topk_ratio, theta_eff, len(self._next_client_states), common_counts))
        self._round_prev_states = None
        return [aggregated_model], [1.0]


class CLIPSemanticTeacher:
    """Frozen CLIP model as zero-shot semantic teacher for SemGuard.

    Provides:
      - Per-class text prototypes from natural-language prompts
      - Image encoding into the CLIP embedding space
      - A learnable projection layer mapping model features into CLIP space

    CLIP is *frozen* 鈥?it is a read-only external knowledge base immune to
    any client-side poisoning.  If ``clip`` is not installed, the object
    sets ``self.available = False`` and all methods degrade gracefully.

    Parameters
    ----------
    num_classes : int
    dataset : str
        Used to choose class-name vocabulary (e.g. CIFAR-10, EMNIST).
    clip_model_name : str
        Any model recognised by ``clip.load()`` 鈥?'ViT-B/32' is the default.
    device : torch.device or None
    seed : int
        Deterministic text prompt ordering.
    """

    # 鈹€鈹€ standard CIFAR-10 class names (Wang-2020 convention) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    _CIFAR10_NAMES = (
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    )

    # 鈹€鈹€ CIFAR-100 fine labels (official order) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    _CIFAR100_NAMES = (
        "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
        "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly",
        "camel", "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee",
        "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup",
        "dinosaur", "dolphin", "elephant", "flatfish", "forest", "fox", "girl",
        "hamster", "house", "kangaroo", "keyboard", "lamp", "lawn_mower",
        "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle",
        "mountain", "mouse", "mushroom", "oak_tree", "orange", "orchid",
        "otter", "palm_tree", "pear", "pickup_truck", "pine_tree", "plain",
        "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray",
        "road", "rocket", "rose", "sea", "seal", "shark", "shrew", "skunk",
        "skyscraper", "snail", "snake", "spider", "squirrel", "streetcar",
        "sunflower", "sweet_pepper", "table", "tank", "telephone", "television",
        "tiger", "tractor", "train", "trout", "tulip", "turtle", "wardrobe",
        "whale", "willow_tree", "wolf", "woman", "worm",
    )

    _GTSRB_NAMES = tuple(
        "speed limit {} km/h".format(v) for v in (
            20, 30, 50, 60, 70, 80, 80, 100, 120)  # 0-7
    ) + (
        "no overtaking", "no overtaking for trucks",
        "right of way at next intersection", "priority road",
        "yield", "stop", "no vehicles",
        "no trucks", "no entry", "general caution",
        "dangerous curve left", "dangerous curve right",
        "double curve", "bumpy road", "slippery road",
        "road narrows on the right", "road work", "traffic signals",
        "pedestrians", "children crossing", "bicycle crossing",
        "beware of ice or snow", "wild animals crossing",
        "end of all speed and passing limits", "turn right ahead",
        "turn left ahead", "ahead only", "go straight or right",
        "go straight or left", "keep right", "keep left",
        "roundabout mandatory", "end of no overtaking",
        "end of no overtaking by trucks",
    )  # 43 classes

    _CUB200_NAMES = None  # no standard simple list 鈥?will use "bird species {i}"

    @staticmethod
    def _class_names_for_dataset(dataset, num_classes):
        ds = str(dataset).lower()
        if ds in ("cifar10", "cifar-10"):
            return CLIPSemanticTeacher._CIFAR10_NAMES
        if ds in ("cifar100", "cifar-100"):
            return CLIPSemanticTeacher._CIFAR100_NAMES
        if ds == "gtsrb":
            return CLIPSemanticTeacher._GTSRB_NAMES
        if ds in ("mnist",):
            return tuple("handwritten digit {}".format(i) for i in range(10))
        if ds in ("emnist",):
            # EMNIST-digits: 10 digit classes (0-9); the dataset uses
            # indices 0-9 matching digits 0-9 under split="digits".
            return tuple("handwritten digit {}".format(i) for i in range(10))
        if ds in ("fashionmnist", "fashion", "fmnist"):
            return (
                "t-shirt", "trouser", "pullover", "dress", "coat",
                "sandal", "shirt", "sneaker", "bag", "ankle boot",
            )
        if ds in ("cub100", "cub-100", "cub200", "cub-200"):
            return tuple("bird species {}".format(i) for i in range(num_classes))
        # generic fallback
        return tuple("class {}".format(i) for i in range(num_classes))

    def __init__(self, num_classes, dataset, clip_model_name="ViT-B/32",
                 device=None, seed=20260519):
        self._num_classes = int(max(1, num_classes))
        self._dataset_name = str(dataset).lower()
        self._clip_model_name = clip_model_name
        self._device = device or torch.device("cpu")
        self._seed = int(seed)

        self._available = False
        self._model = None
        self._preprocess = None
        self._text_prototypes = None  # np.ndarray (num_classes, clip_dim)
        self._clip_dim = None

        try:
            # Try open_clip first (open_clip_torch), fall back to original clip
            try:
                import open_clip as _clip_module
                _model, _preprocess_train, _preprocess_val = (
                    _clip_module.create_model_and_transforms(
                        clip_model_name,
                        pretrained='laion2b_s34b_b79k'
                        if clip_model_name == 'ViT-B/32' else None,
                        device=self._device))
                self._model = _model
                self._preprocess = _preprocess_val  # simpler preprocessing
            except (ImportError, Exception):
                import clip as _clip_module
                self._model, self._preprocess = _clip_module.load(
                    clip_model_name, device=self._device)
            self._model.eval()
            for p in self._model.parameters():
                p.requires_grad_(False)
            # CLIP ViT models usually expose visual.output_dim; fall back to a
            # tiny image probe for variants that do not publish the attribute.
            clip_dim = getattr(getattr(self._model, "visual", None), "output_dim", None)
            self._clip_dim = int(clip_dim) if clip_dim is not None else None
            if self._clip_dim is None or self._clip_dim <= 0:
                # Fallback for unusual variants: probe with a dummy.
                import numpy as _np
                dummy = torch.zeros(1, 3, 224, 224, device=self._device)
                with torch.no_grad():
                    emb = self._model.encode_image(dummy)
                self._clip_dim = int(emb.shape[-1])
            self._available = True
        except ImportError:
            try:
                logger.warning(
                    "CLIP not installed (pip install git+https://github.com/openai/CLIP.git); "
                    "CLIP-based SemGuard signals are disabled.")
            except Exception:
                pass
        except Exception as _e:
            try:
                logger.warning(
                    "CLIP failed to load ({}) ; CLIP signals disabled.".format(_e))
            except Exception:
                pass

    # 鈹€鈹€ public read-only properties 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    @property
    def available(self):
        return bool(self._available and self._model is not None)

    @property
    def clip_dim(self):
        return self._clip_dim

    @property
    def num_classes(self):
        return self._num_classes

    # 鈹€鈹€ text prototypes 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    def build_text_prototypes(self, class_names=None):
        """Build (num_classes, clip_dim) L2-normalised prototype matrix.

        If *class_names* is None, auto-generates from the dataset name.
        The prototypes are cached in ``self._text_prototypes``.
        """
        if not self.available:
            return None
        if class_names is None:
            class_names = self._class_names_for_dataset(
                self._dataset_name, self._num_classes)
        class_names = list(class_names)[:self._num_classes]
        if len(class_names) < self._num_classes:
            class_names += [
                "class {}".format(i)
                for i in range(len(class_names), self._num_classes)
            ]

        # Standard CLIP prompt templates (Radford et al. 2021)
        templates = [
            "a photo of a {}.",
            "a blurry photo of a {}.",
            "a close-up photo of a {}.",
            "a bright photo of a {}.",
            "a cropped photo of a {}.",
            "a low-resolution photo of a {}.",
            "a photo of a small {}.",
            "a photo of a large {}.",
        ]
        all_embeddings = []
        with torch.no_grad():
            for cname in class_names:
                texts = [t.format(cname) for t in templates]
                tokens = _clip_tokenize(texts).to(self._device)
                embs = self._model.encode_text(tokens)       # (T, D)
                embs = embs / (embs.norm(dim=1, keepdim=True) + 1e-12)
                all_embeddings.append(embs.mean(dim=0, keepdim=True))
            proto = torch.cat(all_embeddings, dim=0)          # (C, D)
            proto = proto / (proto.norm(dim=1, keepdim=True) + 1e-12)
        self._text_prototypes = proto.cpu().numpy().astype(np.float32)
        try:
            logger.info("CLIP teacher built text prototypes: shape=({},{})".format(
                *self._text_prototypes.shape))
        except Exception:
            pass
        return self._text_prototypes

    # 鈹€鈹€ image encoding 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    def encode_images(self, images):
        """Encode a batch of images into L2-normalised CLIP embeddings.

        Parameters
        ----------
        images : torch.Tensor  (N, C, H, W), values roughly in [0, 1] or [-1, 1].

        Returns
        -------
        np.ndarray  (N, clip_dim), float32, L2-normalised, or None if unavailable.
        """
        if not self.available:
            return None
        model_img = self._to_clip_input(images)
        chunks = torch.split(model_img, 16, dim=0)  # avoid OOM
        emb_list = []
        with torch.no_grad():
            for ch in chunks:
                e = self._model.encode_image(ch)
                emb_list.append(e.detach().cpu().numpy().astype(np.float32))
        emb = np.concatenate(emb_list, axis=0)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        return (emb / norms).astype(np.float32)

    def _to_clip_input(self, images):
        """Convert arbitrary image tensor into CLIP-preprocessed input."""
        if images.dim() == 3:
            images = images.unsqueeze(0)
        # Convert 1-ch 鈫?3-ch (grayscale datasets: MNIST/EMNIST/FMNIST)
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)
        # Resize to 224脳224 (CLIP input size)
        if images.shape[-1] != 224 or images.shape[-2] != 224:
            images = F.interpolate(images, size=(224, 224),
                                   mode="bilinear", align_corners=False)
        # Auto-detect value range: if max > 1.5, assume [0,255] 鈫?[0,1]
        vmax = float(images.max().item())
        if vmax > 1.5:
            images = images / 255.0
        # CLIP expects normalised images: mean=(0.48145,0.42273,0.37632),
        # std=(0.26863,0.25192,0.26369). We apply a minimal normalisation
        # here so the embeddings are comparable with the text prototypes.
        mean = torch.tensor([0.48145, 0.42273, 0.37632],
                            device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26863, 0.25192, 0.26369],
                           device=images.device).view(1, 3, 1, 1)
        return (images - mean) / std

    # 鈹€鈹€ projection layer 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    def build_projection(self, model_feat_dim):
        """Build a 2-layer MLP projecting model features into CLIP space.

        Returns ``nn.Sequential`` (Linear 鈫?ReLU 鈫?Linear) with output
        dimension equal to ``self.clip_dim``.  Parameters are trainable.
        """
        h = max(64, min(512, int(model_feat_dim)))
        return nn.Sequential(
            nn.Linear(int(model_feat_dim), h),
            nn.ReLU(inplace=True),
            nn.Linear(h, self.clip_dim),
        )

    # 鈹€鈹€ alignment scoring 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    def score_alignment(self, model_features, labels, projection):
        """Per-sample cosine similarity between projected features and the
        ground-truth CLIP text prototype.

        Parameters
        ----------
        model_features : torch.Tensor  (N, model_feat_dim)
        labels : torch.Tensor  (N,)  integer class indices
        projection : nn.Module  callable, maps *model_features* 鈫?CLIP space

        Returns
        -------
        np.ndarray  (N,) float32, cosine similarities in [鈭?, 1].
        """
        if not self.available or self._text_prototypes is None:
            return None
        proj = projection(model_features)                    # (N, clip_dim)
        proj = F.normalize(proj, dim=1)
        proto = torch.from_numpy(self._text_prototypes).to(
            model_features.device, dtype=proj.dtype)         # (C, clip_dim)
        aligned = proto[labels.long()]                       # (N, clip_dim)
        sim = (proj * aligned).sum(dim=1)                    # (N,)
        return sim.detach().cpu().numpy().astype(np.float32)


# 鈹€鈹€ lightweight tokenizer wrapper (avoids global import guard) 鈹€鈹€鈹€鈹€鈹€鈹€
def _clip_tokenize(texts):
    """Tokenize a list of strings for CLIP.  Tries ``open_clip`` first,
    falls back to the original ``clip`` package."""
    try:
        import open_clip as _clip_module
    except ImportError:
        import clip as _clip_module
    return _clip_module.tokenize(texts)


# ==========================================
# SemGuard core defense
# ==========================================

class SemGuard(Defense):
    def __init__(self, anchor_loader=None, num_classes=10, max_batches=8,
                 semantic_delta=0.35, min_cluster_frac=0.5,
                 epsilon_dp=0.0, dp_sensitivity=1.0,
                 perturbation_strength=0.15, norm_mad_k=3.0,
                 norm_min_gap=0.25, kg_rule_weight=0.35,
                 temporal_weight=0.20, global_weight=0.50,
                 norm_weight=0.35, influence_weight=0.25,
                 clean_direction_weight=0.0, clean_direction_max_batches=2,
                 clean_direction_abs_threshold=0.30,
                 clean_direction_attack_only=True,
                 history_momentum=0.8, max_semantic_weight=10.0,
                 hard_risk_z=2.5, high_influence_norm_z=1.45,
                 high_influence_z=1.0, max_client_weight=0.17,
                 temporal_min_history=2, temporal_abs_threshold=0.01,
                 temporal_z_cap=5.0, soft_min_keep_frac=0.70,
                 risk_weight_shrink=0.50, dominant_risk_z=1.0,
                 dominant_norm_z=0.50, suspect_weight_cap=0.025,
                 semantic_only_cap_z=0.0,
                 anchor_repair_steps=1, anchor_repair_lr=5e-4,
                 anchor_repair_max_batches=2, anchor_repair_weight_decay=0.0,
                 anchor_exclude_classes=None,
                 kg_projection_dim=0, kg_ldp_epsilon=0.0,
                 kg_prob_weight=1.0, kg_pred_weight=0.50,
                 kg_conf_weight=0.25, kg_attr_weight=0.25,
                 kg_entropy_weight=0.25,
                 variant_profile="full", num_views=5,
                 skip_graph_screen=False, skip_influence_control=False,
                 skip_repair=False, skip_norm_guard=False,
                 adaptive_budget=True, light_max_batches=None, suspect_max_batches=None,
                 light_num_views=None, suspect_num_views=None,
                 suspect_clean_direction_weight=None,
                 suspect_repair_steps=None, suspect_repair_max_batches=None,
                 suspicious_gate_z=5.0, suspicious_gate_top_gap=3.0,
                 quarantine_risk_z=2.0, quarantine_tail_z=2.5,
                 num_adv=1, seed=20260519,
                 clip_model_name="ViT-B/32",
                 clip_contrastive_weight=-1.0,
                 clip_projection_lr=1e-3,
                 clip_projection_steps=2,
                 clip_warmup_rounds=5,
                 clip_max_batches=4,
                 clip_temperature=0.07,
                 clip_enable_projection=True,
                 clip_prototype_update_freq=1,
                 clip_dataset_name="",
                 *args, **kwargs):
        
        super().__init__(*args, **kwargs)
        
        # Zero-shot activation and parameter constraints.
        if anchor_loader is None and float(clip_contrastive_weight) < 0.0:
            clip_contrastive_weight = 1.0
            
        self.anchor_loader = anchor_loader  # None 浠ｈ〃鏃犲共鍑€璁粌闆嗭紝鍒囨崲闆舵牱鏈綋绯?
        if anchor_loader is None:
            clean_direction_weight = 0.0
            clean_direction_max_batches = 0
            anchor_repair_steps = 0
            anchor_repair_max_batches = 0
            suspect_clean_direction_weight = 0.0
            suspect_repair_steps = 0
            suspect_repair_max_batches = 0

        self.num_classes = int(max(1, num_classes))
        self.max_batches = int(max(1, max_batches))
        self.semantic_delta = float(max(1e-6, semantic_delta))
        self.min_cluster_frac = float(np.clip(min_cluster_frac, 0.0, 1.0))
        self.epsilon_dp = float(max(0.0, epsilon_dp))
        self.dp_sensitivity = float(max(0.0, dp_sensitivity))
        self.perturbation_strength = float(max(0.0, perturbation_strength))
        self.norm_mad_k = float(norm_mad_k)
        self.norm_min_gap = float(norm_min_gap)
        
        # 鍙樹綋閰嶇疆Profile寮规€цВ鏋?[cite: 51]
        self.variant_profile = str(variant_profile or "full").lower().replace("-", "_")
        profile_tokens = [p.strip() for p in self.variant_profile.replace("+", ",").split(",") if p.strip()]
        if not profile_tokens:
            profile_tokens = ["full"]
            
        if any(p in ("wo_kg", "without_kg", "no_kg") for p in profile_tokens):
            kg_rule_weight = 0.0
        if any(p in ("wo_perturb", "without_perturb", "no_perturb", "single_view", "identity_only") for p in profile_tokens):
            num_views = 1
        if any(p in ("wo_hypergraph", "without_hypergraph", "no_hypergraph", "wo_graph", "no_graph") for p in profile_tokens):
            skip_graph_screen = True
        if any(p in ("wo_influence", "without_influence", "no_influence", "wo_influence_control", "no_influence_control") for p in profile_tokens):
            skip_influence_control = True
        if any(p in ("wo_repair", "without_repair", "no_repair") for p in profile_tokens):
            skip_repair = True
        if any(p in ("wo_temporal", "without_temporal", "no_temporal") for p in profile_tokens):
            temporal_weight = 0.0
        if any(p in ("wo_global", "without_global", "no_global", "wo_global_ref", "no_global_ref") for p in profile_tokens):
            global_weight = 0.0
        if any(p in ("wo_norm", "without_norm", "no_norm", "wo_norm_signal", "no_norm_signal") for p in profile_tokens):
            norm_weight = 0.0
        if any(p in ("wo_influence_signal", "without_influence_signal", "no_influence_signal") for p in profile_tokens):
            influence_weight = 0.0
        if any(p in ("wo_clean_direction", "without_clean_direction", "no_clean_direction", "wo_clean_dir", "no_clean_dir") for p in profile_tokens):
            clean_direction_weight = 0.0
        if any(p in ("wo_norm_guard", "without_norm_guard", "no_norm_guard") for p in profile_tokens):
            skip_norm_guard = True
        if any(p in ("wo_clip", "without_clip", "no_clip", "wo_zero_shot", "no_zero_shot") for p in profile_tokens):
            clip_contrastive_weight = 0.0
            clip_projection_steps = 0
            clip_enable_projection = False
            
        self.kg_rule_weight = float(kg_rule_weight)
        self.temporal_weight = float(temporal_weight)
        self.global_weight = float(global_weight)
        self.norm_weight = float(norm_weight)
        self.influence_weight = float(influence_weight)
        self.clean_direction_weight = float(max(0.0, clean_direction_weight))
        self.clean_direction_max_batches = int(max(0, clean_direction_max_batches))
        self.clean_direction_abs_threshold = float(max(0.0, clean_direction_abs_threshold))
        self.clean_direction_attack_only = bool(clean_direction_attack_only)
        self.history_momentum = float(np.clip(history_momentum, 0.0, 1.0))
        self.max_semantic_weight = float(max(1e-6, max_semantic_weight))
        self.hard_risk_z = float(hard_risk_z)
        self.high_influence_norm_z = float(high_influence_norm_z)
        self.high_influence_z = float(high_influence_z)
        self.max_client_weight = float(np.clip(max_client_weight, 1e-6, 1.0))
        self.temporal_min_history = int(max(1, temporal_min_history))
        self.temporal_abs_threshold = float(max(0.0, temporal_abs_threshold))
        self.temporal_z_cap = float(max(0.0, temporal_z_cap))
        self.soft_min_keep_frac = float(np.clip(soft_min_keep_frac, self.min_cluster_frac, 1.0))
        self.risk_weight_shrink = float(np.clip(risk_weight_shrink, 0.01, 1.0))
        self.dominant_risk_z = float(max(0.0, dominant_risk_z))
        self.dominant_norm_z = float(max(0.0, dominant_norm_z))
        self.suspect_weight_cap = float(np.clip(suspect_weight_cap, 1e-4, self.max_client_weight))
        self.semantic_only_cap_z = float(max(0.0, semantic_only_cap_z))
        
        self.anchor_repair_steps = 0 if bool(skip_repair) else int(max(0, anchor_repair_steps))
        self.anchor_repair_lr = float(max(0.0, anchor_repair_lr))
        self.anchor_repair_max_batches = int(max(0, anchor_repair_max_batches))
        self.anchor_repair_weight_decay = float(max(0.0, anchor_repair_weight_decay))
        self.anchor_exclude_classes = self._parse_class_filter(anchor_exclude_classes)
        
        self.kg_projection_dim = int(max(0, kg_projection_dim))
        self.kg_ldp_epsilon = float(max(0.0, kg_ldp_epsilon))
        self.kg_prob_weight = float(max(0.0, kg_prob_weight))
        self.kg_pred_weight = float(max(0.0, kg_pred_weight))
        self.kg_conf_weight = float(max(0.0, kg_conf_weight))
        self.kg_attr_weight = float(max(0.0, kg_attr_weight))
        self.kg_entropy_weight = float(max(0.0, kg_entropy_weight))
        self.num_views = int(np.clip(int(num_views), 1, 5))
        
        self.adaptive_budget = bool(adaptive_budget)
        self.light_max_batches = int(max(1, light_max_batches if light_max_batches is not None else self.max_batches))
        self.suspect_max_batches = int(max(self.light_max_batches, suspect_max_batches if suspect_max_batches is not None else self.max_batches))
        self.light_num_views = int(np.clip(light_num_views if light_num_views is not None else self.num_views, 1, 5))
        self.suspect_num_views = int(np.clip(suspect_num_views if suspect_num_views is not None else self.num_views, self.light_num_views, 5))
        self.suspect_clean_direction_weight = float(max(0.0, suspect_clean_direction_weight if suspect_clean_direction_weight is not None else self.clean_direction_weight))
        
        if bool(skip_repair):
            suspect_repair_steps = 0
            suspect_repair_max_batches = 0
        self.suspect_repair_steps = int(max(0, suspect_repair_steps if suspect_repair_steps is not None else self.anchor_repair_steps))
        self.suspect_repair_max_batches = int(max(0, suspect_repair_max_batches if suspect_repair_max_batches is not None else self.anchor_repair_max_batches))
        
        self.suspicious_gate_z = float(max(0.0, suspicious_gate_z))
        self.suspicious_gate_top_gap = float(max(0.0, suspicious_gate_top_gap))
        self.quarantine_risk_z = float(max(0.0, quarantine_risk_z))
        self.quarantine_tail_z = float(max(0.0, quarantine_tail_z))
        
        self.skip_graph_screen = bool(skip_graph_screen)
        self.skip_influence_control = bool(skip_influence_control)
        self.skip_norm_guard = bool(skip_norm_guard)
        self.skip_repair = bool(skip_repair)
        self.num_adv = int(max(1, num_adv))
        self.seed = int(seed)
        
        self.semantic_kg = self._build_semantic_kg()
        self._kg_projection_matrix = None
        self._round = 0
        self._fingerprint_history = {}
        self._fingerprint_history_count = {}

        # 鈹€鈹€ CLIP 澶栭儴澶фā鍨嬪弬鏁板垵濮嬪寲 鈹€鈹€
        self.clip_model_name = str(clip_model_name)
        self.clip_contrastive_weight = float(max(0.0, clip_contrastive_weight))
        self.clip_projection_lr = float(clip_projection_lr)
        self.clip_projection_steps = int(max(0, clip_projection_steps))
        self.clip_warmup_rounds = int(max(1, clip_warmup_rounds))
        self.clip_max_batches = int(max(1, clip_max_batches))
        self.clip_temperature = float(clip_temperature)
        self.clip_enable_projection = bool(clip_enable_projection)
        self.clip_prototype_update_freq = int(max(1, clip_prototype_update_freq))
        self._clip_dataset_name = str(clip_dataset_name or "cifar10")
        self.clip_teacher = None       
        self._clip_projection = None   

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    # CLIP semantic scoring and alignment
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    def _get_clip_teacher(self, device):
        """寤惰繜鍒濆鍖?CLIP 璇箟鏁欏笀妯″瀷"""
        if self.clip_contrastive_weight <= 0.0:
            return None
        if self.clip_teacher is None:
            self.clip_teacher = CLIPSemanticTeacher(
                num_classes=self.num_classes,
                dataset=self._clip_dataset_name,
                clip_model_name=self.clip_model_name,
                device=device,
                seed=self.seed,
            )
            if self.clip_teacher.available:
                self.clip_teacher.build_text_prototypes()
            else:
                logger.warning("CLIP teacher unavailable; CLIP signals will be skipped this run.")
        if not self.clip_teacher.available:
            if self._zero_shot_mode and self.clip_contrastive_weight > 0.0:
                raise RuntimeError(
                    "SemGuard zero-shot mode requires an available CLIP/open_clip teacher. "
                    "Install CLIP/open_clip or set semguard_clip_contrastive_weight=0 for an explicit non-semantic ablation."
                )
            return None
        return self.clip_teacher

    def _train_projection(self, global_model, device):
        """Train the lightweight projection used by CLIP semantic scoring."""
        teacher = self._get_clip_teacher(device)
        if teacher is None or not teacher.available:
            return
        if self._clip_projection is None:
            feat_dim = None
            if self._zero_shot_mode:
                lin = self._find_last_linear(global_model)
                if lin is not None and lin.weight is not None:
                    feat_dim = lin.weight.shape[1]
            else:
                try:
                    for batch in self.anchor_loader:
                        prepared = self._prepare_anchor_batch(batch, device)
                        if prepared is None:
                            continue
                        x, _y = prepared
                        _logits, feats = self._forward_with_features(global_model, x)
                        if feats is not None and feats.dim() >= 2:
                            feat_dim = feats.shape[1]
                        break
                except Exception:
                    pass
            if feat_dim is None:
                return
            self._clip_projection = teacher.build_projection(feat_dim)
            self._clip_projection.to(device)
            
        proj = self._clip_projection
        proj.train()
        opt = torch.optim.SGD(proj.parameters(), lr=self.clip_projection_lr, momentum=0.0)
        loss_fn = torch.nn.CrossEntropyLoss()
        done_steps = 0
        
        try:
            for _ in range(self.clip_projection_steps):
                if self._zero_shot_mode:
                    # 鈹€鈹€ 闆舵牱鏈牳蹇冿細寮哄埗灏嗘ā鍨嬫湯灞傜被鍒潈閲嶆槧灏勫榻愭爣鍑嗛€氱敤璇箟 鈹€鈹€
                    lin = self._find_last_linear(global_model)
                    if lin is None or lin.weight is None:
                        break
                    W = lin.weight.detach()  
                    C_eff = min(self.num_classes, W.shape[0])
                    W_sub = W[:C_eff].to(device, dtype=next(proj.parameters()).dtype)
                    projected = F.normalize(proj(W_sub), dim=1)           
                    proto = torch.from_numpy(teacher._text_prototypes).to(device, dtype=projected.dtype)
                    logits = projected @ proto.T / max(self.clip_temperature, 1e-6)  
                    y_w = torch.arange(C_eff, device=device).long()       
                    if logits.shape[0] < 2:
                        break
                    loss = loss_fn(logits, y_w)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                else:
                    bcount = 0
                    for batch in self.anchor_loader:
                        if bcount >= self.clip_max_batches:
                            break
                        prepared = self._prepare_anchor_batch(batch, device)
                        if prepared is None:
                            continue
                        x, y = prepared
                        with torch.no_grad():
                            _logits, feats = self._forward_with_features(global_model, x)
                        if feats is None or feats.dim() < 2:
                            continue
                        projected = F.normalize(proj(feats.to(device, dtype=next(proj.parameters()).dtype)), dim=1)
                        proto = torch.from_numpy(teacher._text_prototypes).to(device, dtype=projected.dtype)
                        logits = projected @ proto.T / max(self.clip_temperature, 1e-6)
                        if logits.shape[0] != y.numel() or logits.shape[1] < 2:
                            continue
                        loss = loss_fn(logits, y.clamp(0, logits.shape[1] - 1).long())
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        bcount += 1
                done_steps += 1
        except Exception as _e:
            logger.warning(f"CLIP projection training failed: {_e}")
        finally:
            proj.eval()
            logger.info(f"CLIP projection trained: steps={done_steps}, lr={self.clip_projection_lr:.6g}")

    def _clip_semantic_scores(self, client_models, device):
        """Compute CLIP-based semantic anomaly scores for client models."""
        n = len(client_models)
        teacher = self._get_clip_teacher(device)
        if teacher is None or not teacher.available or self._clip_projection is None:
            return np.zeros(n, dtype=np.float32), np.ones(n, dtype=np.float32)

        if self._zero_shot_mode:
            return self._clip_zero_shot_alignment_scores(client_models, device)

        proj = self._clip_projection
        proj.eval()
        per_model_sims = []  
        for cm in client_models:
            was_training = cm.training
            cm.eval()
            sims = []
            with torch.no_grad():
                for b_idx, batch in enumerate(self.anchor_loader):
                    if b_idx >= self.clip_max_batches:
                        break
                    prepared = self._prepare_anchor_batch(batch, device)
                    if prepared is None:
                        continue
                    x, y = prepared
                    _logits, feats = self._forward_with_features(cm, x)
                    if feats is None or feats.dim() < 2:
                        continue
                    sim = teacher.score_alignment(feats, y, proj)
                    if sim is not None:
                        sims.append(sim)
            if was_training:
                cm.train()
            if sims:
                per_model_sims.append(np.concatenate(sims, axis=0).mean())
            else:
                per_model_sims.append(0.5)   
        clip_cosines = np.asarray(per_model_sims, dtype=np.float32)
        clip_scores = np.nan_to_num(1.0 - clip_cosines, nan=0.5, posinf=0.5, neginf=0.5).astype(np.float32)
        return clip_scores, clip_cosines

    @property
    def _zero_shot_mode(self):
        return self.anchor_loader is None

    def _clip_zero_shot_fingerprints(self, client_models, device):
        """闆舵牱鏈潯浠朵笅鐨勬湯灞傜被鍒粨鏋勭壒寰佸悜閲忓寲鎸囩汗鎻愮偧"""
        n = len(client_models)
        C = self.num_classes
        teacher = self._get_clip_teacher(device)
        if teacher is None or self._clip_projection is None:
            return np.zeros((n, 1), dtype=np.float32), np.zeros(n, dtype=np.float32)

        proj = self._clip_projection
        proj.eval()
        prototypes = teacher._text_prototypes  
        proto_t = torch.from_numpy(prototypes).to(device, dtype=next(proj.parameters()).dtype)

        fp_list = []
        with torch.no_grad():
            for cm in client_models:
                lin = self._find_last_linear(cm)
                if lin is None or lin.weight is None:
                    fp_list.append(np.zeros(C + 5, dtype=np.float32))
                    continue
                W = lin.weight.detach()  
                C_eff = min(C, W.shape[0])
                W_proj = F.normalize(proj(W[:C_eff].to(device, dtype=proto_t.dtype)), dim=1)
                proto_c = proto_t[:C_eff]
                sims = (W_proj * proto_c).sum(dim=1) 
                sims_np = sims.cpu().numpy().astype(np.float32)
                
                padded = np.zeros(C, dtype=np.float32)
                padded[:C_eff] = sims_np
                derived = np.array([
                    float(np.mean(sims_np)),
                    float(np.std(sims_np)) if C_eff > 1 else 0.0,
                    float(np.min(sims_np)),
                    float(np.max(sims_np)),
                    float(np.max(sims_np) - np.min(sims_np)),
                ], dtype=np.float32)
                fp_list.append(np.concatenate([padded, derived], axis=0))
        raw = np.stack(fp_list, axis=0).astype(np.float32)
        return self._row_normalize(raw), np.zeros(n, dtype=np.float32)

    def _clip_zero_shot_alignment_scores(self, client_models, device):
        """Score zero-shot semantic consistency from the final classifier geometry."""
        n = len(client_models)
        teacher = self._get_clip_teacher(device)
        if teacher is None or self._clip_projection is None:
            return np.zeros(n, dtype=np.float32), np.ones(n, dtype=np.float32)

        proj = self._clip_projection
        proj.eval()
        prototypes = teacher._text_prototypes
        proto_t = torch.from_numpy(prototypes).to(device, dtype=next(proj.parameters()).dtype)

        per_model_cos = []
        with torch.no_grad():
            for cm in client_models:
                lin = self._find_last_linear(cm)
                if lin is None or lin.weight is None:
                    per_model_cos.append(0.5)
                    continue
                W = lin.weight.detach()
                C_eff = min(self.num_classes, W.shape[0], prototypes.shape[0])
                W_proj = F.normalize(proj(W[:C_eff].to(device, dtype=proto_t.dtype)), dim=1)
                sims = (W_proj * proto_t[:C_eff]).sum(dim=1)
                per_model_cos.append(float(sims.mean().item()))
                
        clip_cosines = np.asarray(per_model_cos, dtype=np.float32)
        clip_scores = np.nan_to_num(1.0 - clip_cosines, nan=0.5, posinf=0.5, neginf=0.5).astype(np.float32)
        return clip_scores, clip_cosines

    def _clip_zero_shot_repair(self, model, device):
        """闆舵牱鏈悗闂ㄧ啍鏂慨澶嶏細鍙嶅悜鎷夎繎鐣稿彉鍒嗙被灞備笌绾噣澶фā鍨嬫枃鏈┖闂寸殑宸窛"""
        teacher = self._get_clip_teacher(device)
        if teacher is None or self._clip_projection is None:
            return

        proj = self._clip_projection
        lin = self._find_last_linear(model)
        if lin is None or lin.weight is None:
            return

        prototypes = teacher._text_prototypes
        proto_t = torch.from_numpy(prototypes).to(device, dtype=next(proj.parameters()).dtype)
        C_eff = min(self.num_classes, lin.weight.shape[0], prototypes.shape[0])

        opt_params = [lin.weight]
        if lin.bias is not None and lin.bias.requires_grad:
            opt_params.append(lin.bias)
        was_training = model.training
        model.train()
        repair_lr = max(float(self.clip_projection_lr), float(self.clip_projection_lr) * 0.5)
        opt = torch.optim.SGD(opt_params, lr=repair_lr, momentum=0.0)
        steps = min(8, max(3, int(self.clip_projection_steps) * 2))
        repaired = 0
        
        try:
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                W_sub = lin.weight[:C_eff].to(device, dtype=proto_t.dtype)
                W_proj = F.normalize(proj(W_sub), dim=1)
                sims = (W_proj * proto_t[:C_eff]).sum(dim=1)       
                align_loss = (1.0 - sims).mean()
                row_norm = torch.norm(W_sub, dim=1)
                norm_balance = row_norm.var(unbiased=False) / (row_norm.mean().detach() ** 2 + 1e-8)
                loss = align_loss + 0.05 * norm_balance
                if lin.bias is not None:
                    b_sub = lin.bias[:C_eff].to(device, dtype=proto_t.dtype)
                    bias_balance = ((b_sub - b_sub.mean()) ** 2).mean()
                    loss = loss + 0.01 * bias_balance
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, max_norm=1.0)
                opt.step()
                repaired += 1
        except Exception as _e:
            logger.warning(f"CLIP zero-shot repair failed: {_e}")
        finally:
            if not was_training:
                model.eval()
        if repaired > 0:
            logger.info(f"CLIP zero-shot repair: steps={repaired}, lr={repair_lr:.6g}")

    def exec(self, client_models, global_model, num_dps, g_user_indices,
             device, attack_round=False, *args, **kwargs):
        n = len(client_models)
        if n == 0:
            return [copy.deepcopy(global_model)], [1.0]
        if n == 1:
            return [copy.deepcopy(client_models[0])], [1.0]
            
        update_norm_z = np.maximum(0.0, self._update_norm_z(client_models, global_model))
        influence_z = np.maximum(0.0, self._robust_zscore(_safe_num_dps(num_dps, n)))
        influence_risk = (self.norm_weight * update_norm_z + self.influence_weight * np.minimum(influence_z, 3.0)).astype(np.float32)
        all_models = list(client_models) + [global_model]
        round_id = self._round

        # 鈹€鈹€ 瑙﹀彂澶фā鍨嬪熀鍑嗘紨杩?鈹€鈹€
        clip_teacher = self._get_clip_teacher(device)
        if clip_teacher is not None and self.clip_enable_projection:
            if (self._round % max(1, self.clip_prototype_update_freq) == 0 and clip_teacher._text_prototypes is not None):
                clip_teacher.build_text_prototypes()
            if self.clip_projection_steps > 0:
                self._train_projection(global_model, device)

        def _fingerprint_state(max_batches, num_views):
            if self._zero_shot_mode:
                all_fingerprints, all_kg_rule_scores = self._clip_zero_shot_fingerprints(all_models, device)
            else:
                all_fingerprints, all_kg_rule_scores = self._semantic_fingerprints(all_models, device, max_batches=max_batches, num_views=num_views)
            
            fingerprints = all_fingerprints[:n]
            kg_rule_scores = all_kg_rule_scores[:n]
            global_fingerprint = all_fingerprints[n] if all_fingerprints.shape[0] > n else None
            
            if fingerprints.shape[0] != n or fingerprints.shape[1] == 0:
                return None
            if self.epsilon_dp > 0:
                rng = np.random.default_rng(self.seed + round_id)
                scale = self.dp_sensitivity / max(self.epsilon_dp, 1e-12)
                scale = scale / max(float(np.sqrt(fingerprints.shape[1])), 1.0)
                fingerprints = fingerprints + rng.laplace(loc=0.0, scale=scale, size=fingerprints.shape).astype(np.float32)
                fingerprints = self._row_normalize(fingerprints)
                
            temporal_scores = self._temporal_scores(fingerprints, g_user_indices)
            kg_rule_z = np.maximum(0.0, self._robust_zscore(kg_rule_scores))
            temporal_z = np.maximum(0.0, self._robust_zscore(temporal_scores))
            temporal_z = np.where(temporal_scores >= self.temporal_abs_threshold, temporal_z, 0.0)
            temporal_z = np.minimum(temporal_z, self.temporal_z_cap)
            
            if global_fingerprint is None:
                global_dist = np.zeros(n, dtype=np.float32)
            else:
                global_dist = 1.0 - np.clip(fingerprints @ global_fingerprint, -1.0, 1.0)
            global_z = np.maximum(0.0, self._robust_zscore(global_dist))
            
            semantic_reference_risk = (self.kg_rule_weight * kg_rule_z + self.global_weight * global_z).astype(np.float32)
            clip_contrastive_z = np.zeros(n, dtype=np.float32)
            clip_cosines = np.ones(n, dtype=np.float32)
            
            if clip_teacher is not None and self._clip_projection is not None:
                _clip_scores, _clip_cos = self._clip_semantic_scores(all_models[:n], device)
                clip_cosines = _clip_cos
                clip_contrastive_z = np.maximum(0.0, self._robust_zscore(_clip_scores))
                eff_clip_w = float(self.clip_contrastive_weight)
                if self._round < self.clip_warmup_rounds:
                    eff_clip_w *= (self._round + 1.0) / max(float(self.clip_warmup_rounds), 1.0)
                semantic_reference_risk = (semantic_reference_risk + eff_clip_w * clip_contrastive_z).astype(np.float32)
                
            temporal_risk = (self.temporal_weight * temporal_z).astype(np.float32)
            preliminary_risk = (semantic_reference_risk + temporal_risk + influence_risk).astype(np.float32)
            return {
                "fingerprints": fingerprints,
                "kg_rule_scores": kg_rule_scores,
                "kg_rule_z": kg_rule_z,
                "temporal_z": temporal_z,
                "global_z": global_z,
                "semantic_reference_risk": semantic_reference_risk,
                "temporal_risk": temporal_risk,
                "preliminary_risk": preliminary_risk,
                "clip_contrastive_z": clip_contrastive_z,
                "clip_cosines": clip_cosines,
            }

        first_max_batches = self.light_max_batches if self.adaptive_budget else self.max_batches
        first_num_views = self.light_num_views if self.adaptive_budget else self.num_views
        state = _fingerprint_state(first_max_batches, first_num_views)
        
        if state is None:
            return self._aggregate(client_models, global_model, num_dps, np.ones(n, dtype=bool), device, np.ones(n, dtype=np.float32), repair_active=False)
            
        suspicious_round, suspicious_info = self._suspicious_round(
            state["preliminary_risk"], update_norm_z, state["temporal_z"], state["kg_rule_z"], state["global_z"], influence_z)
            
        budget_info = {
            "max_batches": int(first_max_batches),
            "num_views": int(first_num_views),
            "upgraded": False,
            "internal_suspicious": bool(suspicious_round),
            "attack_hint": bool(attack_round),
        }
        
        if self.adaptive_budget and bool(suspicious_round or attack_round) and (int(self.suspect_max_batches) > int(first_max_batches) or int(self.suspect_num_views) > int(first_num_views)):
            upgraded = _fingerprint_state(self.suspect_max_batches, self.suspect_num_views)
            if upgraded is not None:
                state = upgraded
                budget_info["max_batches"] = int(self.suspect_max_batches)
                budget_info["num_views"] = int(self.suspect_num_views)
                budget_info["upgraded"] = True
                suspicious_round, suspicious_info = self._suspicious_round(
                    state["preliminary_risk"], update_norm_z, state["temporal_z"], state["kg_rule_z"], state["global_z"], influence_z)
                budget_info["internal_suspicious"] = bool(suspicious_round)
                
        self._round += 1
        fingerprints = state["fingerprints"]
        kg_rule_scores = state["kg_rule_scores"]
        kg_rule_z = state["kg_rule_z"]
        temporal_z = state["temporal_z"]
        global_z = state["global_z"]
        semantic_reference_risk = state["semantic_reference_risk"]
        temporal_risk = state["temporal_risk"]
        guarded_round = bool(suspicious_round or attack_round)
        
        if self._zero_shot_mode:
            clean_direction_scores = np.zeros(n, dtype=np.float32)
            clean_direction_cos = np.ones(n, dtype=np.float32)
            clean_direction_z = np.zeros(n, dtype=np.float32)
            clean_direction_weight = 0.0
        else:
            clean_direction_scores, clean_direction_cos = self._clean_direction_scores(client_models, global_model, device, guarded_round)
            clean_direction_z = np.maximum(0.0, self._robust_zscore(clean_direction_scores))
            clean_direction_z = np.where(clean_direction_scores >= self.clean_direction_abs_threshold, clean_direction_z, 0.0)
            clean_direction_weight = self.suspect_clean_direction_weight if guarded_round else self.clean_direction_weight
            if self.clean_direction_attack_only and not guarded_round:
                clean_direction_weight = 0.0
                
        clean_direction_risk = (clean_direction_weight * clean_direction_z).astype(np.float32)
        pre_center_risk = semantic_reference_risk + temporal_risk + influence_risk + clean_direction_risk
        graph_risk = pre_center_risk if guarded_round else 0.25 * pre_center_risk
        
        dist = self._cosine_distance_matrix(fingerprints)
        if self.skip_graph_screen:
            accepted = np.ones(n, dtype=bool)
            cluster_info = {"threshold": 0.0, "sizes": [n], "chosen": list(range(n))}
        else:
            accepted, cluster_info = self._hypergraph_accept(dist, fingerprints, graph_risk)
            
        if self.skip_norm_guard:
            norm_info = {"threshold": 0.0, "removed": []}
        else:
            accepted, norm_info = self._norm_guard(accepted, client_models, global_model, loosen_factor=1.0 if guarded_round else 1.5)
            
        center = self._row_normalize(np.median(fingerprints, axis=0, keepdims=True))[0]
        semantic_dist = 1.0 - np.clip(fingerprints @ center, -1.0, 1.0)
        center_z = np.maximum(0.0, self._robust_zscore(semantic_dist))
        semantic_risk = (center_z + semantic_reference_risk).astype(np.float32)
        total_risk = (semantic_risk + temporal_risk + influence_risk + clean_direction_risk).astype(np.float32)
        
        blocked_expand = norm_info.get("outliers", norm_info.get("removed", [])) if isinstance(norm_info, dict) else []
        expand_influence = influence_risk if guarded_round else np.zeros(n, dtype=np.float32)
        accepted, expand_info = self._expand_acceptance(accepted, total_risk, expand_influence, blocked_expand)
        
        if not guarded_round:
            target_keep = max(int(np.ceil(n * max(self.soft_min_keep_frac, 0.85))), int(accepted.sum()))
            if int(accepted.sum()) < target_keep:
                add_order = [int(i) for i in np.argsort(total_risk) if not bool(accepted[int(i)])]
                added = list(expand_info.get("added", [])) if isinstance(expand_info, dict) else []
                blocked_from_adding = set(norm_info.get("outliers", norm_info.get("removed", [])))
                for idx in add_order:
                    if int(idx) in blocked_from_adding:
                        continue
                    if int(accepted.sum()) >= target_keep:
                        break
                    accepted[idx] = True
                    added.append(int(idx))
                expand_info["added"] = added
                
        prior_hard_removed = len(norm_info.get("removed", [])) if isinstance(norm_info, dict) else 0
        if self.skip_influence_control or not guarded_round:
            hard_info = {"removed": []}
        else:
            accepted, hard_info = self._risk_guard(accepted, total_risk, update_norm_z, influence_z, prior_hard_removed, guarded_round)
            
        if guarded_round:
            soft_quarantine = self._soft_quarantine_mask(accepted, total_risk, semantic_risk, update_norm_z, influence_z, guarded_round)
        else:
            soft_quarantine = np.zeros(n, dtype=bool)
            
        total_tail_z = np.maximum(0.0, self._robust_zscore(total_risk))
        weight_risk_scale = 1.0 if guarded_round else 0.25
        semantic_weight = 1.0 / (1.0 + weight_risk_scale * total_risk)
        if not self.skip_influence_control and guarded_round:
            semantic_weight = self._risk_aware_weights(semantic_weight, total_risk, update_norm_z, influence_z)
        semantic_weight = np.minimum(semantic_weight, self.max_semantic_weight)
        semantic_weight = np.where(np.isfinite(semantic_weight), semantic_weight, 1.0).astype(np.float32)
        
        if np.any(soft_quarantine):
            shrink = 1.0 / (1.0 + np.maximum(1.0, total_tail_z))
            semantic_weight = np.where(soft_quarantine, semantic_weight * shrink, semantic_weight).astype(np.float32)
            
        risk_caps = None if self.skip_influence_control or not guarded_round else self._risk_weight_caps(total_risk, update_norm_z, influence_z, guarded_round)
        if risk_caps is not None and np.any(soft_quarantine):
            risk_caps = np.asarray(risk_caps, dtype=np.float32).copy()
            soft_cap = max(float(self.suspect_weight_cap), 0.05)
            risk_caps[soft_quarantine] = np.minimum(risk_caps[soft_quarantine], soft_cap)
            severe_quarantine = soft_quarantine & (total_tail_z >= self.quarantine_tail_z + 1.0)
            risk_caps[severe_quarantine] = np.minimum(risk_caps[severe_quarantine], self.suspect_weight_cap)
            
        final_weights = self._aggregation_weights(num_dps, accepted, semantic_weight, risk_caps)
        history_mask = self._history_update_mask(accepted, total_risk)
        history_mask = history_mask & (~soft_quarantine)
        self._update_history(fingerprints, g_user_indices, history_mask)
        
        try:
            logger.info(
                f"SemGuard summary: accepted={int(accepted.sum())}/{n}, clusters={cluster_info.get('sizes', [])}, "
                f"accepted_idx={np.where(accepted)[0].astype(int).tolist()}, "
                f"quarantine={np.where(soft_quarantine)[0].tolist()}, hard_removed={hard_info.get('removed', [])}, "
                f"weights={[(int(i), round(float(final_weights[i]), 4)) for i in np.where(final_weights > 1e-6)[0]]}"
            )
        except Exception:
            pass
            
        # In pure zero-shot mode, keep the lightweight CLIP classifier-head
        # maintenance active on every round. Otherwise late-round backdoor
        # residue can accumulate on clean-looking rounds because guarded_round
        # only fires on attack hints or strong anomaly evidence.
        repair_active = bool(guarded_round or self._zero_shot_mode or not self.adaptive_budget)
        return self._aggregate(client_models, global_model, num_dps, accepted, device, semantic_weight, risk_caps,
                               repair_active=repair_active)

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    #  鍥捐氨琛屼负鎺㈡祴鎸囩汗涓庢壈鍔ㄦ満鍒?
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    def _semantic_fingerprints(self, client_models, device, max_batches=None, num_views=None):
        max_batches = int(max(1, max_batches if max_batches is not None else self.max_batches))
        num_views = int(np.clip(num_views if num_views is not None else self.num_views, 1, 5))
        cached = []
        for b_idx, batch in enumerate(self.anchor_loader):
            if b_idx >= max_batches:
                break
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                cached.append((batch[0].to(device), batch[1].to(device)))
        if not cached:
            return np.zeros((len(client_models), 0), dtype=np.float32), np.zeros(len(client_models), dtype=np.float32)
            
        fps = []
        for cm in client_models:
            was_training = cm.training
            cm.eval()
            parts = []
            with torch.no_grad():
                for op_id in range(num_views):
                    prob_sum = torch.zeros(self.num_classes, device=device)
                    pred_sum = torch.zeros(self.num_classes, device=device)
                    conf_sum = torch.zeros(self.num_classes, device=device)
                    attr_sum = torch.zeros(self.num_classes, device=device)
                    cnt_sum = torch.zeros(self.num_classes, device=device)
                    entropy_sum = 0.0
                    total = 0
                    for x, y in cached:
                        xp = self._apply_perturbation(x, op_id)
                        logits, features = self._forward_with_features(cm, xp)
                        if logits.dim() == 1:
                            logits = logits.unsqueeze(0)
                        class_dim = int(min(self.num_classes, logits.shape[1])) if logits.dim() >= 2 else 0
                        if class_dim <= 0:
                            continue
                        probs = torch.softmax(logits, dim=1)
                        probs_view = probs[:, :class_dim]
                        pred = torch.argmax(probs_view, dim=1)
                        prob_sum[:class_dim] += probs_view.sum(dim=0)
                        pred_sum += torch.bincount(pred.clamp(0, self.num_classes - 1), minlength=self.num_classes).float()
                        entropy = -(probs_view * torch.log(probs_view + 1e-12)).sum(dim=1)
                        entropy_sum += float(entropy.sum().item())
                        total += int(probs.shape[0])
                        y_safe = torch.argmax(y, dim=1) if y.dim() > 1 and y.shape[-1] > 1 else y.reshape(-1)
                        if y_safe.numel() != probs.shape[0]:
                            continue
                        y_safe = y_safe.long().clamp(0, class_dim - 1)
                        true_prob = probs[torch.arange(probs.shape[0], device=device), y_safe]
                        conf_sum.scatter_add_(0, y_safe, true_prob)
                        cnt_sum.scatter_add_(0, y_safe, torch.ones_like(true_prob))
                        attr = self._attribute_activation(cm, features, probs)
                        attr_sum.scatter_add_(0, y_safe, attr)
                        
                    denom = max(total, 1)
                    class_denom = torch.clamp(cnt_sum, min=1.0)
                    vec = torch.cat([
                        prob_sum / denom,
                        pred_sum / denom,
                        conf_sum / class_denom,
                        attr_sum / class_denom,
                        torch.tensor([entropy_sum / denom], device=device),
                    ], dim=0)
                    parts.append(vec.detach().cpu().numpy().astype(np.float32))
            if was_training:
                cm.train()
            fps.append(np.concatenate(parts, axis=0) if parts else np.zeros(1, dtype=np.float32))
            
        raw = np.stack(fps, axis=0).astype(np.float32)
        protected = self._privacy_project_kg_edges(raw)
        return self._row_normalize(protected), self._kg_rule_scores(raw)

    def _build_semantic_kg(self):
        views = ["identity", "brightness_plus", "brightness_minus", "corner_patch", "horizontal_flip"]
        attributes = ["probability", "prediction", "confidence", "attribution", "entropy"]
        edges = []
        block = 4 * self.num_classes + 1
        for view_id, view_name in enumerate(views):
            base = view_id * block
            for cls in range(self.num_classes):
                edges.append((view_name, "probability", int(cls), base + cls))
                edges.append((view_name, "prediction", int(cls), base + self.num_classes + cls))
                edges.append((view_name, "confidence", int(cls), base + 2 * self.num_classes + cls))
                edges.append((view_name, "attribution", int(cls), base + 3 * self.num_classes + cls))
            edges.append((view_name, "entropy", -1, base + 4 * self.num_classes))
        return {"views": views, "class_nodes": list(range(self.num_classes)), "attribute_nodes": attributes, "edges": edges, "block_size": block}

    def _privacy_project_kg_edges(self, raw_fingerprints):
        raw = np.nan_to_num(np.asarray(raw_fingerprints, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
            return raw
        out = raw
        if self.kg_projection_dim > 0 and self.kg_projection_dim < raw.shape[1]:
            if self._kg_projection_matrix is None or self._kg_projection_matrix.shape != (raw.shape[1], self.kg_projection_dim):
                rng = np.random.default_rng(self.seed + 7919)
                mat = rng.normal(0.0, 1.0, size=(raw.shape[1], self.kg_projection_dim)).astype(np.float32)
                mat = mat / max(float(np.sqrt(self.kg_projection_dim)), 1.0)
                self._kg_projection_matrix = mat
            out = raw @ self._kg_projection_matrix
        if self.kg_ldp_epsilon > 0.0:
            rng = np.random.default_rng(self.seed + 104729 + self._round)
            sensitivity = float(np.max(np.linalg.norm(out, ord=1, axis=1))) if out.shape[0] > 0 else 1.0
            sensitivity = max(sensitivity / max(float(out.shape[1]), 1.0), 1e-6)
            scale = sensitivity / max(self.kg_ldp_epsilon, 1e-12)
            out = out + rng.laplace(0.0, scale, size=out.shape).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _apply_perturbation(self, x, op_id):
        if op_id == 0:
            return x
        if op_id == 1:
            return x + self.perturbation_strength
        if op_id == 2:
            return x - self.perturbation_strength
        if op_id == 3 and x.dim() >= 4:
            xp = x.clone()
            h, w = xp.shape[-2], xp.shape[-1]
            ph, pw = max(1, h // 8), max(1, w // 8)
            xp[..., h - ph:h, w - pw:w] = xp.amax(dim=(-2, -1), keepdim=True)
            return xp
        if op_id == 4 and x.dim() >= 4:
            return torch.flip(x, dims=[-1])
        return x

    @staticmethod
    def _find_last_linear(module):
        last = None
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                last = m
        return last

    def _forward_with_features(self, model, x):
        last = self._find_last_linear(model)
        captured = {}
        handle = None
        if last is not None:
            def _hook(mod, inputs):
                if inputs and torch.is_tensor(inputs[0]):
                    captured["features"] = inputs[0].detach()
            handle = last.register_forward_pre_hook(_hook)
        try:
            logits = model(x)
        finally:
            if handle is not None:
                handle.remove()
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        features = captured.get("features", logits.detach())
        if features.dim() > 2:
            features = torch.flatten(features, 1)
        return logits, features

    def _attribute_activation(self, model, features, probs):
        if features is None or features.dim() != 2:
            return probs.max(dim=1).values
        last = self._find_last_linear(model)
        if last is None or getattr(last, "weight", None) is None:
            return torch.norm(features, dim=1)
        weight = last.weight.detach()
        if weight.dim() != 2 or weight.shape[1] != features.shape[1]:
            return torch.norm(features, dim=1)
        class_limit = int(min(self.num_classes, probs.shape[1], weight.shape[0]))
        if class_limit <= 0:
            return torch.norm(features, dim=1)
        pred = torch.argmax(probs[:, :class_limit], dim=1).clamp(0, class_limit - 1)
        feat_abs = torch.abs(features)
        w_abs = torch.abs(weight[pred])
        num = torch.sum(feat_abs * w_abs, dim=1)
        den = torch.norm(feat_abs, dim=1) * torch.norm(w_abs, dim=1) + 1e-12
        return torch.clamp(num / den, min=0.0, max=1.0) * probs.max(dim=1).values

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    # Internal robust statistics helpers
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    @staticmethod
    def _row_normalize(x):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        return x / norms

    @staticmethod
    def _safe_vector(x, n, fill=0.0):
        try:
            arr = np.asarray(x, dtype=np.float32).reshape(-1)
        except Exception:
            arr = np.full(int(max(0, n)), fill, dtype=np.float32)
        if arr.size < n:
            arr = np.pad(arr, (0, n - arr.size), constant_values=fill)
        arr = arr[:n]
        return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill).astype(np.float32)

    @staticmethod
    def _parse_class_filter(classes):
        if classes is None:
            return set()
        if isinstance(classes, str):
            text = classes.strip().lower()
            if text in ("", "none", "null", "auto", "-1"):
                return set()
            raw = [item.strip() for item in text.split(",")]
        else:
            try:
                raw = list(classes)
            except Exception:
                raw = [classes]
        out = set()
        for item in raw:
            try:
                out.add(int(item))
            except Exception:
                continue
        return out

    def _prepare_anchor_batch(self, batch, device, filter_excluded=False):
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            return None
        x, y = batch[0].to(device), batch[1].to(device)
        y_safe = torch.argmax(y, dim=1) if y.dim() > 1 and y.shape[-1] > 1 else y.reshape(-1)
        if y_safe.numel() != x.shape[0]:
            return None
        y_safe = y_safe.long()
        if filter_excluded and self.anchor_exclude_classes:
            keep = torch.ones_like(y_safe, dtype=torch.bool, device=device)
            for cls in self.anchor_exclude_classes:
                keep = keep & (y_safe != int(cls))
            if not bool(torch.any(keep).item()):
                return None
            x = x[keep]
            y_safe = y_safe[keep]
        return x, y_safe

    @staticmethod
    def _valid_user_indices(g_user_indices, n):
        if g_user_indices is None:
            return []
        try:
            raw = list(g_user_indices)
        except Exception:
            return []
        pairs = []
        for i, uid in enumerate(raw[:n]):
            try:
                pairs.append((i, int(uid)))
            except Exception:
                continue
        return pairs

    @staticmethod
    def _robust_zscore(x, eps=1e-8):
        x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if x.size == 0:
            return x
        med = float(np.median(x))
        dev = np.abs(x - med)
        mad = float(np.median(dev))
        p90 = float(np.percentile(dev, 90)) if x.size >= 3 else float(np.max(dev))
        scale = max(mad, 0.05 * p90, eps)
        return (x - med) / scale

    def _kg_rule_scores(self, raw_fingerprints):
        n = raw_fingerprints.shape[0]
        block = 4 * self.num_classes + 1
        if n == 0 or raw_fingerprints.shape[1] < block:
            return np.zeros(n, dtype=np.float32)
        num_ops = raw_fingerprints.shape[1] // block
        if num_ops <= 1:
            return np.zeros(n, dtype=np.float32)
        fp = raw_fingerprints[:, :num_ops * block].reshape(n, num_ops, block)
        prob = fp[:, :, :self.num_classes]
        pred = fp[:, :, self.num_classes:2 * self.num_classes]
        conf = fp[:, :, 2 * self.num_classes:3 * self.num_classes]
        attr = fp[:, :, 3 * self.num_classes:4 * self.num_classes]
        entropy = fp[:, :, -1]
        
        prob = prob / np.maximum(prob.sum(axis=2, keepdims=True), 1e-8)
        pred = pred / np.maximum(pred.sum(axis=2, keepdims=True), 1e-8)
        prob_shift = 0.5 * np.abs(prob[:, 1:, :] - prob[:, :1, :]).sum(axis=2).mean(axis=1)
        pred_shift = 0.5 * np.abs(pred[:, 1:, :] - pred[:, :1, :]).sum(axis=2).mean(axis=1)
        conf_shift = np.abs(conf[:, 1:, :] - conf[:, :1, :]).mean(axis=(1, 2))
        attr_scale = np.maximum(np.abs(attr[:, :1, :]).mean(axis=(1, 2)), 1e-6)
        attr_shift = np.abs(attr[:, 1:, :] - attr[:, :1, :]).mean(axis=(1, 2)) / attr_scale
        entropy_scale = max(float(np.log(max(self.num_classes, 2))), 1e-6)
        entropy_shift = np.std(entropy, axis=1) / entropy_scale
        
        score = (
            self.kg_prob_weight * prob_shift
            + self.kg_pred_weight * pred_shift
            + self.kg_conf_weight * conf_shift
            + self.kg_attr_weight * attr_shift
            + self.kg_entropy_weight * entropy_shift
        )
        return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _temporal_scores(self, fingerprints, g_user_indices):
        scores = np.zeros(fingerprints.shape[0], dtype=np.float32)
        for i, uid in self._valid_user_indices(g_user_indices, fingerprints.shape[0]):
            if self._fingerprint_history_count.get(uid, 0) < self.temporal_min_history:
                continue
            hist = self._fingerprint_history.get(uid)
            if hist is None or hist.shape != fingerprints[i].shape:
                continue
            denom = float(np.linalg.norm(fingerprints[i]) * np.linalg.norm(hist) + 1e-12)
            scores[i] = 1.0 - float(np.clip(np.dot(fingerprints[i], hist) / denom, -1.0, 1.0))
        return scores

    def _clean_direction_scores(self, client_models, global_model, device, attack_round=False):
        n = len(client_models)
        scores = np.zeros(n, dtype=np.float32)
        cosines = np.ones(n, dtype=np.float32)
        if max(self.clean_direction_weight, self.suspect_clean_direction_weight) <= 0.0 or self.clean_direction_max_batches <= 0:
            return scores, cosines
        if self.clean_direction_attack_only and not bool(attack_round):
            return scores, cosines
            
        params = [p for p in global_model.parameters() if p.requires_grad]
        if not params:
            return scores, cosines
        cached = []
        for b_idx, batch in enumerate(self.anchor_loader):
            if b_idx >= self.clean_direction_max_batches:
                break
            prepared = self._prepare_anchor_batch(batch, device, filter_excluded=True)
            if prepared is not None:
                cached.append(prepared)
        if not cached:
            return scores, cosines
            
        was_training = global_model.training
        global_model.eval()
        try:
            global_model.zero_grad(set_to_none=True)
        except TypeError:
            global_model.zero_grad()
            
        loss_fn = torch.nn.CrossEntropyLoss()
        used_batches = 0
        try:
            for x, y in cached:
                logits = global_model(x)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)
                if logits.dim() != 2 or logits.shape[0] != y.numel() or logits.shape[1] <= 1:
                    continue
                loss = loss_fn(logits, y.clamp(0, logits.shape[1] - 1))
                loss = loss / float(max(1, len(cached)))
                loss.backward()
                used_batches += 1
            if used_batches <= 0:
                return scores, cosines
            clean_chunks = []
            for p in global_model.parameters():
                if (not p.requires_grad) or p.grad is None:
                    clean_chunks.append(torch.zeros_like(p.detach()).reshape(-1))
                else:
                    clean_chunks.append((-p.grad.detach()).reshape(-1))
            if not clean_chunks:
                return scores, cosines
            clean_direction = torch.cat(clean_chunks).detach().cpu().numpy().astype(np.float32)
        except Exception as exc:
            logger.warning(f"SemGuard clean direction skipped due to error: {exc}")
            return scores, cosines
        finally:
            try:
                global_model.zero_grad(set_to_none=True)
            except TypeError:
                global_model.zero_grad()
            if was_training:
                global_model.train()
            else:
                global_model.eval()
                
        clean_norm = float(np.linalg.norm(clean_direction))
        if clean_norm <= 1e-12 or not np.isfinite(clean_norm):
            return scores, cosines
        g = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        for i, cm in enumerate(client_models):
            delta = vectorize_net(cm).detach().cpu().numpy().astype(np.float32) - g
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm <= 1e-12 or not np.isfinite(delta_norm):
                cos = 1.0
            else:
                cos = float(np.dot(delta, clean_direction) / (delta_norm * clean_norm + 1e-12))
                cos = float(np.clip(cos, -1.0, 1.0))
            cosines[i] = cos
            scores[i] = 1.0 - cos
        return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), np.nan_to_num(cosines, nan=1.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    def _history_update_mask(self, accepted, total_risk):
        accepted = np.asarray(accepted, dtype=bool).reshape(-1)
        n = accepted.size
        if n == 0:
            return accepted
        risk = self._safe_vector(total_risk, n, fill=0.0)
        med = float(np.median(risk))
        mad = float(np.median(np.abs(risk - med))) + 1e-8
        threshold = min(self.hard_risk_z, med + 2.0 * mad)
        return accepted & (risk <= threshold)

    def _update_history(self, fingerprints, g_user_indices, accepted):
        accepted = np.asarray(accepted, dtype=bool).reshape(-1)
        for i, uid in self._valid_user_indices(g_user_indices, fingerprints.shape[0]):
            if int(uid) < 0:
                continue
            if i >= accepted.size or not bool(accepted[i]):
                continue
            cur = fingerprints[i].astype(np.float32)
            hist = self._fingerprint_history.get(uid)
            if hist is None or hist.shape != cur.shape:
                self._fingerprint_history[uid] = cur.copy()
                self._fingerprint_history_count[uid] = 1
                continue
            updated = self.history_momentum * hist + (1.0 - self.history_momentum) * cur
            self._fingerprint_history[uid] = updated / max(float(np.linalg.norm(updated)), 1e-12)
            self._fingerprint_history_count[uid] = self._fingerprint_history_count.get(uid, 0) + 1

    def _update_norm_z(self, client_models, global_model):
        g = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        norms = np.asarray([
            float(np.linalg.norm(vectorize_net(cm).detach().cpu().numpy().astype(np.float32) - g))
            for cm in client_models
        ], dtype=np.float32)
        return self._robust_zscore(norms, eps=1e-3)

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    #  鎭舵剰鍙傛暟杩囨护銆佺啍鏂笌鎺у埗瀛愭ā鍧?
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    def _risk_aware_weights(self, semantic_weight, total_risk, update_norm_z, influence_z):
        n = len(semantic_weight)
        weight = self._safe_vector(semantic_weight, n, fill=1.0)
        risk = self._safe_vector(total_risk, n, fill=0.0)
        norm_z = self._safe_vector(update_norm_z, n, fill=0.0)
        inf_z = self._safe_vector(influence_z, n, fill=0.0)
        norm_only_gate = max(2.0, self.high_influence_norm_z + 0.5)
        suspicious = (
            ((inf_z >= self.high_influence_z) & (norm_z >= self.high_influence_norm_z))
            | ((risk >= self.hard_risk_z) & ((inf_z >= 0.75 * self.high_influence_z) | (norm_z >= 0.75 * self.high_influence_norm_z)))
            | ((risk >= max(1.0, 0.5 * self.hard_risk_z)) & (inf_z >= 0.75 * self.high_influence_z) & (norm_z >= 0.50 * self.high_influence_norm_z))
            | (norm_z >= norm_only_gate)
        )
        suspicion = 0.45 * np.maximum(0.0, inf_z) + 0.45 * np.maximum(0.0, norm_z) + 0.10 * np.maximum(0.0, risk)
        return (weight * np.where(suspicious, 1.0 / (1.0 + self.risk_weight_shrink * suspicion), 1.0)).astype(np.float32)

    def _suspicious_round(self, preliminary_risk, update_norm_z, temporal_z, kg_rule_z, global_z, influence_z):
        n = len(preliminary_risk)
        risk = self._safe_vector(preliminary_risk, n, fill=0.0)
        norm_z = np.maximum(0.0, self._safe_vector(update_norm_z, n, fill=0.0))
        temp_z = np.maximum(0.0, self._safe_vector(temporal_z, n, fill=0.0))
        kg_z = np.maximum(0.0, self._safe_vector(kg_rule_z, n, fill=0.0))
        glob_z = np.maximum(0.0, self._safe_vector(global_z, n, fill=0.0))
        inf_z = np.maximum(0.0, self._safe_vector(influence_z, n, fill=0.0))
        if n <= 2:
            return False, {"risk_tail_z": 0.0, "top_gap": 0.0}
            
        risk_tail = np.maximum(0.0, self._robust_zscore(risk))
        semantic_tail = np.maximum.reduce([kg_z, glob_z, temp_z])
        top_gap = float(np.max(risk) - np.median(risk)) if risk.size else 0.0
        risk_tail_z = float(np.max(risk_tail)) if risk_tail.size else 0.0
        semantic_tail_z = float(np.max(semantic_tail)) if semantic_tail.size else 0.0
        norm_tail_z = float(np.max(norm_z)) if norm_z.size else 0.0
        influence_tail_z = float(np.max(inf_z)) if inf_z.size else 0.0
        
        gated_tail = risk_tail_z >= self.suspicious_gate_z and top_gap >= self.suspicious_gate_top_gap
        influence_gate = max(5.0, 3.0 * self.high_influence_z)
        semantic_gate = max(3.0, 0.75 * self.suspicious_gate_z)
        temporal_gate = max(3.0, self.suspicious_gate_z)
        norm_gate = max(5.0, 3.0 * self.high_influence_norm_z)
        
        influence_semantic = influence_tail_z >= influence_gate and semantic_tail_z >= semantic_gate
        temporal_semantic = float(np.max(temp_z)) >= temporal_gate and semantic_tail_z >= semantic_gate
        norm_semantic = norm_tail_z >= norm_gate and semantic_tail_z >= semantic_gate
        any_joint = influence_semantic or temporal_semantic or norm_semantic
        strong_anomaly = (influence_tail_z >= 1.5 * influence_gate or norm_tail_z >= 1.5 * norm_gate or semantic_tail_z >= 2.0 * semantic_gate)
        suspicious = bool(any_joint and (gated_tail or strong_anomaly))
        return suspicious, {
            "risk_tail_z": round(risk_tail_z, 4), "semantic_tail_z": round(semantic_tail_z, 4),
            "norm_tail_z": round(norm_tail_z, 4), "influence_tail_z": round(influence_tail_z, 4), "top_gap": round(top_gap, 4),
        }

    def _soft_quarantine_mask(self, accepted, total_risk, semantic_risk, update_norm_z, influence_z, guarded_round=False):
        accepted = np.asarray(accepted, dtype=bool).reshape(-1)
        n = accepted.size
        if n == 0:
            return accepted
        risk = self._safe_vector(total_risk, n, fill=0.0)
        sem = self._safe_vector(semantic_risk, n, fill=0.0)
        norm_z = np.maximum(0.0, self._safe_vector(update_norm_z, n, fill=0.0))
        inf_z = np.maximum(0.0, self._safe_vector(influence_z, n, fill=0.0))
        risk_tail = np.maximum(0.0, self._robust_zscore(risk))
        sem_tail = np.maximum(0.0, self._robust_zscore(sem))
        joint_support = (
            ((inf_z >= self.high_influence_z) & (norm_z >= 0.75 * self.dominant_norm_z))
            | ((norm_z >= self.high_influence_norm_z) & (risk_tail >= 0.75 * self.quarantine_tail_z))
        )
        norm_only_support = bool(guarded_round) & (norm_z >= max(2.0, self.high_influence_norm_z + 0.5))
        semantic_support = bool(guarded_round) & (sem_tail >= self.quarantine_tail_z)
        risk_support = risk >= self.quarantine_risk_z
        return accepted & ((risk_tail >= self.quarantine_tail_z) | joint_support | norm_only_support | (semantic_support & risk_support))
    def _risk_weight_caps(self, total_risk, update_norm_z, influence_z, attack_round=False):
        n = len(total_risk)
        risk = self._safe_vector(total_risk, n, fill=0.0)
        norm_z = self._safe_vector(update_norm_z, n, fill=0.0)
        inf_z = self._safe_vector(influence_z, n, fill=0.0)
        caps = np.full(n, self.max_client_weight, dtype=np.float32)
        dominant = (inf_z >= self.high_influence_z) & (risk >= self.dominant_risk_z) & (norm_z >= self.dominant_norm_z)
        high_joint = (inf_z >= self.high_influence_z) & (norm_z >= self.high_influence_norm_z)
        high_risk_joint = (risk >= self.hard_risk_z) & ((inf_z >= 0.75 * self.high_influence_z) | (norm_z >= 0.75 * self.high_influence_norm_z))
        soft_suspect = (inf_z >= self.high_influence_z) & ((risk >= 0.75 * self.dominant_risk_z) | (norm_z >= 0.75 * self.dominant_norm_z))
        caps[soft_suspect] = np.minimum(caps[soft_suspect], max(0.05, 2.0 * self.suspect_weight_cap))
        caps[dominant | high_joint | high_risk_joint] = np.minimum(caps[dominant | high_joint | high_risk_joint], self.suspect_weight_cap)
        if bool(attack_round):
            norm_only = norm_z >= max(2.0, self.high_influence_norm_z + 0.5)
            severe_norm_only = norm_z >= max(3.0, 2.0 * self.high_influence_norm_z)
            caps[norm_only] = np.minimum(caps[norm_only], max(0.05, 2.0 * self.suspect_weight_cap))
            caps[severe_norm_only] = np.minimum(caps[severe_norm_only], self.suspect_weight_cap)
        if bool(attack_round) and self.semantic_only_cap_z > 0.0:
            semantic_only = risk >= self.semantic_only_cap_z
            caps[semantic_only] = np.minimum(caps[semantic_only], max(0.05, 2.0 * self.suspect_weight_cap))
            severe_semantic_only = risk >= max(self.hard_risk_z, 1.5 * self.semantic_only_cap_z)
            caps[severe_semantic_only] = np.minimum(caps[severe_semantic_only], self.suspect_weight_cap)
        return np.where(np.isfinite(caps) & (caps > 0), caps, self.max_client_weight).astype(np.float32)

    def _aggregation_weights(self, num_dps, keep_mask, semantic_weight, risk_caps=None):
        n = len(keep_mask)
        keep = np.asarray(keep_mask, dtype=bool).reshape(-1)
        if keep.size < n:
            keep = np.pad(keep, (0, n - keep.size), constant_values=False)
        keep = keep[:n]
        dps = _safe_num_dps(num_dps, n)
        sw = np.asarray(semantic_weight, dtype=np.float32).reshape(-1)
        if sw.size < n:
            sw = np.pad(sw, (0, n - sw.size), constant_values=1.0)
        sw = np.where(np.isfinite(sw[:n]) & (sw[:n] > 0), sw[:n], 1.0)
        weights = dps * keep.astype(np.float32) * sw
        s = float(weights.sum())
        if s <= 1e-9:
            weights = keep.astype(np.float32)
        s = float(weights.sum())
        if s <= 1e-9:
            return np.zeros(n, dtype=np.float32)
        weights = self._cap_weight_concentration(weights / s, self.max_client_weight)
        if risk_caps is not None:
            caps = np.asarray(risk_caps, dtype=np.float32).reshape(-1)
            if caps.size < n:
                caps = np.pad(caps, (0, n - caps.size), constant_values=self.max_client_weight)
            caps = np.where(np.isfinite(caps[:n]) & (caps[:n] > 0), caps[:n], self.max_client_weight)
            caps = np.where(keep, caps, 0.0)
            weights = self._cap_weight_concentration(weights, caps, normalize=float(np.sum(caps[weights > 1e-9])) >= 1.0 - 1e-9, expand_infeasible=False)
        return weights

    def _risk_guard(self, accepted, semantic_risk, update_norm_z, influence_z, prior_removed=0, attack_round=False):
        accepted = np.asarray(accepted, dtype=bool).copy()
        n = accepted.size
        risk = self._safe_vector(semantic_risk, n, fill=0.0)
        norm_z = self._safe_vector(update_norm_z, n, fill=0.0)
        inf_z = self._safe_vector(influence_z, n, fill=0.0)
        if n <= 2:
            return accepted, {"removed": []}
        candidates = []
        for i in range(n):
            if not bool(accepted[i]):
                continue
            high_joint = float(inf_z[i]) >= self.high_influence_z and float(norm_z[i]) >= self.high_influence_norm_z
            high_risk = float(risk[i]) >= self.hard_risk_z and (float(inf_z[i]) >= 0.75 * self.high_influence_z or float(norm_z[i]) >= 0.75 * self.high_influence_norm_z)
            dominant = float(inf_z[i]) >= self.high_influence_z and float(risk[i]) >= self.dominant_risk_z and float(norm_z[i]) >= self.dominant_norm_z
            semantic_only = bool(attack_round) and self.semantic_only_cap_z > 0.0 and float(risk[i]) >= self.semantic_only_cap_z
            high_norm_only = bool(attack_round) and float(norm_z[i]) >= max(2.0, self.high_influence_norm_z + 0.5)
            if high_joint or high_risk or dominant or semantic_only or high_norm_only:
                priority = (
                    150.0 * float(dominant)
                    + 110.0 * float(high_norm_only)
                    + 100.0 * float(high_joint)
                    + 75.0 * float(semantic_only)
                    + 50.0 * float(high_risk)
                    + 3.0 * float(norm_z[i]) * (1.0 + min(float(max(inf_z[i], 0.0)), 3.0))
                    + float(risk[i])
                )
                candidates.append((priority, int(i)))
        candidates = [idx for _, idx in sorted(candidates, reverse=True)]
        removed = []
        min_keep = max(1, int(np.ceil(n * self.min_cluster_frac)))
        remove_budget = max(0, int(self.num_adv) - int(max(0, prior_removed)))
        if bool(attack_round) and candidates:
            remove_budget = max(remove_budget, 1)
        max_remove = min(remove_budget, max(0, int(accepted.sum()) - min_keep))
        for idx in candidates[:max_remove]:
            accepted[idx] = False
            removed.append(int(idx))
        return accepted, {"removed": removed}

    def _expand_acceptance(self, accepted, total_risk, influence_risk, blocked_indices=None):
        accepted = np.asarray(accepted, dtype=bool).copy()
        n = accepted.size
        if n <= 2:
            return accepted, {"added": []}
        blocked = set()
        if blocked_indices is not None:
            try:
                blocked = {int(i) for i in blocked_indices if 0 <= int(i) < n}
            except Exception:
                blocked = set()
        target_keep = max(1, int(np.ceil(n * self.soft_min_keep_frac)))
        if int(accepted.sum()) >= target_keep:
            return accepted, {"added": []}
        risk = self._safe_vector(total_risk, n, fill=0.0)
        influence = self._safe_vector(influence_risk, n, fill=0.0)
        score = risk + 0.75 * influence
        order = sorted([int(i) for i in np.where(~accepted)[0] if int(i) not in blocked], key=lambda i: float(score[i]))
        added = []
        for idx in order:
            if int(accepted.sum()) >= target_keep:
                break
            if float(influence[idx]) >= float(self.norm_weight * self.high_influence_norm_z + self.influence_weight * self.high_influence_z):
                continue
            accepted[idx] = True
            added.append(int(idx))
        return accepted, {"added": added}

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    #  瓒呭浘绌洪棿鑱氱被涓庢硾鍖栬鍓満鍒?
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    @staticmethod
    def _cosine_distance_matrix(feat):
        unit = SemGuard._row_normalize(feat)
        sim = np.clip(unit @ unit.T, -1.0, 1.0)
        dist = 1.0 - sim
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)
        return dist.astype(np.float64)

    def _hypergraph_accept(self, dist, fingerprints, semantic_penalty=None):
        n = dist.shape[0]
        if n <= 2:
            return np.ones(n, dtype=bool), {"threshold": self.semantic_delta, "sizes": [n]}
        if semantic_penalty is None:
            semantic_penalty = np.zeros(n, dtype=np.float32)
        semantic_penalty = self._safe_vector(semantic_penalty, n, fill=0.0)
        nearest = []
        for i in range(n):
            row = dist[i].copy()
            row[i] = np.inf
            nearest.append(float(np.min(row)))
        nearest = np.asarray(nearest, dtype=np.float32)
        threshold = min(self.semantic_delta, max(0.05, float(np.median(nearest) + 2.0 * np.median(np.abs(nearest - np.median(nearest))))))
        parent = list(range(n))
        
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
            
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
                
        for i in range(n):
            for j in range(i + 1, n):
                pair_penalty = 0.5 * (float(semantic_penalty[i]) + float(semantic_penalty[j]))
                if float(dist[i, j]) + 0.10 * pair_penalty <= threshold:
                    union(i, j)
        comps = {}
        for i in range(n):
            comps.setdefault(find(i), []).append(i)
        comp_list = sorted(comps.values(), key=lambda c: (-len(c), c[0]))
        sizes = [len(c) for c in comp_list]
        min_keep = max(1, int(np.ceil(n * self.min_cluster_frac)))
        center = self._row_normalize(np.median(fingerprints, axis=0, keepdims=True))[0]
        center_dist = 1.0 - np.clip(fingerprints @ center, -1.0, 1.0)
        eligible = [comp for comp in comp_list if len(comp) >= min_keep]
        
        if eligible:
            scores = []
            for comp in eligible:
                comp_arr = np.asarray(comp, dtype=int)
                scores.append(float(len(comp)) - 0.50 * float(np.mean(semantic_penalty[comp_arr])) - 0.25 * float(np.mean(center_dist[comp_arr])))
            chosen = eligible[int(np.argmax(scores))]
            accepted = np.zeros(n, dtype=bool)
            accepted[np.asarray(chosen, dtype=int)] = True
            return accepted, {"threshold": threshold, "sizes": sizes, "chosen": chosen}
            
        fallback_score = self._robust_zscore(center_dist) + semantic_penalty
        fallback_med = float(np.median(fallback_score))
        fallback_mad = float(np.median(np.abs(fallback_score - fallback_med))) + 1e-8
        accepted = fallback_score <= fallback_med + 3.0 * fallback_mad
        if int(accepted.sum()) < min_keep:
            order = np.argsort(fallback_score)
            accepted = np.zeros(n, dtype=bool)
            accepted[order[:min_keep]] = True
        return accepted, {"threshold": threshold, "sizes": sizes, "chosen": np.where(accepted)[0].astype(int).tolist()}

    def _norm_guard(self, accepted, client_models, global_model, loosen_factor=1.0):
        n = len(client_models)
        accepted = np.asarray(accepted, dtype=bool).copy()
        g = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        norms = np.asarray([
            float(np.linalg.norm(vectorize_net(cm).detach().cpu().numpy().astype(np.float32) - g))
            for cm in client_models
        ], dtype=np.float32)
        med = float(np.median(norms))
        mad = float(np.median(np.abs(norms - med))) + 1e-12
        threshold = med + loosen_factor * max(self.norm_mad_k * mad, self.norm_min_gap * max(med, 1e-12), 1e-8)
        outliers = [int(i) for i in range(n) if float(norms[i]) > threshold]
        removed = []
        min_keep = max(1, int(np.ceil(n * self.min_cluster_frac)))
        for idx in np.argsort(norms)[::-1]:
            idx = int(idx)
            if not accepted[idx] or float(norms[idx]) <= threshold or int(accepted.sum()) <= min_keep:
                continue
            accepted[idx] = False
            removed.append(idx)
            if len(removed) >= self.num_adv:
                break
        return accepted, {"threshold": threshold, "removed": removed, "outliers": outliers}

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    # Safe weighted aggregation and optional multimodal purification
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    def _aggregate(self, client_models, global_model, num_dps, keep_mask, device, semantic_weight, risk_caps=None, repair_active=True):
        n = len(client_models)
        keep_mask = np.asarray(keep_mask, dtype=bool).reshape(-1)
        if keep_mask.size < n:
            keep_mask = np.pad(keep_mask, (0, n - keep_mask.size), constant_values=False)
        keep_mask = keep_mask[:n]
        if not bool(np.any(keep_mask)):
            logger.warning("SemGuard: no accepted clients; keeping global model unchanged.")
            return [copy.deepcopy(global_model)], [1.0]
            
        weights = self._aggregation_weights(num_dps, keep_mask, semantic_weight, risk_caps)
        if float(np.sum(weights)) <= 1e-9:
            logger.warning("SemGuard: aggregation weights are empty; keeping global model unchanged.")
            return [copy.deepcopy(global_model)], [1.0]
            
        vecs = np.stack([vectorize_net(cm).detach().cpu().numpy().astype(np.float32) for cm in client_models], axis=0)
        weight_sum = float(np.sum(weights))
        if weight_sum > 1.0 + 1e-6:
            weights = weights / max(weight_sum, 1e-9)
            weight_sum = 1.0
        global_vec = vectorize_net(global_model).detach().cpu().numpy().astype(np.float32)
        residual = max(0.0, 1.0 - weight_sum)
        agg_vec = (np.sum(vecs * weights.reshape(-1, 1), axis=0) + residual * global_vec).astype(np.float32)
        aggregated_model = copy.deepcopy(global_model)
        load_model_weight(aggregated_model, torch.from_numpy(agg_vec).to(device))
        
        if residual <= 1e-6:
            aggregate_bn_buffers(aggregated_model, client_models, weights)
            
        # 鈹€鈹€ 璁粌缁撴潫鍚庣殑鍏ㄩ摼璺ā鍨嬩慨澶?鈹€鈹€
        if self._zero_shot_mode and repair_active and not self.skip_repair:
            self._clip_zero_shot_repair(aggregated_model, device)
        elif not self._zero_shot_mode:
            self._anchor_repair(aggregated_model, device, repair_active=repair_active)
        return [aggregated_model], [1.0]

    def _anchor_repair(self, model, device, repair_active=True):
        """Optional legacy anchor-data repair after aggregation."""
        if not bool(repair_active):
            return
        repair_steps = self.suspect_repair_steps if self.adaptive_budget else self.anchor_repair_steps
        repair_max_batches = self.suspect_repair_max_batches if self.adaptive_budget else self.anchor_repair_max_batches
        if repair_steps <= 0 or self.anchor_repair_lr <= 0.0 or repair_max_batches <= 0:
            return
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            return
        was_training = model.training
        model.train()
        opt = torch.optim.SGD(params, lr=self.anchor_repair_lr, momentum=0.0, weight_decay=self.anchor_repair_weight_decay)
        loss_fn = torch.nn.CrossEntropyLoss()
        repaired_batches = 0
        try:
            for _ in range(repair_steps):
                for b_idx, batch in enumerate(self.anchor_loader):
                    if b_idx >= repair_max_batches:
                        break
                    prepared = self._prepare_anchor_batch(batch, device, filter_excluded=True)
                    if prepared is None:
                        continue
                    x, y = prepared
                    opt.zero_grad(set_to_none=True)
                    logits = model(x)
                    if isinstance(logits, (list, tuple)):
                        logits = logits[0]
                    if logits.dim() == 1:
                        logits = logits.unsqueeze(0)
                    if logits.dim() != 2 or logits.shape[0] != y.numel() or logits.shape[1] <= 1:
                        continue
                    loss = loss_fn(logits, y.clamp(0, logits.shape[1] - 1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                    opt.step()
                    repaired_batches += 1
        except Exception as exc:
            logger.warning(f"SemGuard anchor repair skipped due to error: {exc}")
        finally:
            if not was_training:
                model.eval()
        if repaired_batches > 0:
            logger.info(f"SemGuard anchor repair done: steps={repair_steps}, batches={repaired_batches}")

    @staticmethod
    def _cap_weight_concentration(weights, max_weight=0.20, eps=1e-9, normalize=True, expand_infeasible=True):
        w = np.asarray(weights, dtype=np.float32).copy()
        active = w > eps
        if not np.any(active):
            return w
        active_count = int(np.sum(active))
        if np.ndim(max_weight) == 0:
            cap = np.full_like(w, max(float(max_weight), 1.0 / max(active_count, 1)), dtype=np.float32)
        else:
            cap = np.asarray(max_weight, dtype=np.float32).reshape(-1)
            if cap.size < w.size:
                cap = np.pad(cap, (0, w.size - cap.size), constant_values=1.0)
            cap = cap[:w.size]
            cap = np.where(np.isfinite(cap) & (cap > eps), cap, 1.0).astype(np.float32)
            active_cap_sum = float(np.sum(cap[active]))
            if expand_infeasible and active_cap_sum < 1.0 - eps:
                deficit = 1.0 - active_cap_sum
                max_active_cap = float(np.max(cap[active]))
                receivers = active & (cap >= max_active_cap - eps)
                if np.any(receivers):
                    cap[receivers] += deficit / float(np.sum(receivers))
                else:
                    cap[active] = cap[active] / max(active_cap_sum, eps)
        fixed = np.zeros_like(active, dtype=bool)
        for _ in range(len(w)):
            over = active & (~fixed) & (w > cap)
            if not np.any(over):
                break
            excess = float(np.sum(w[over] - cap[over]))
            w[over] = cap[over]
            fixed |= over
            receivers = active & (~fixed)
            receiver_sum = float(np.sum(w[receivers]))
            if receiver_sum <= eps:
                break
            w[receivers] += excess * (w[receivers] / receiver_sum)
        total = float(np.sum(w))
        if normalize and total > eps:
            w = w / total
        return w


class FedCPP(Defense):
    def __init__(self, key_layers="auto", keep_ratio=0.7, cov_eps=1e-6, *args, **kwargs):
        self.key_layers = str(key_layers) if key_layers is not None else "auto"
        self.keep_ratio = float(keep_ratio)
        self.cov_eps = float(cov_eps)
        self._resolved_key_params = None

    def _resolve_key_param_names(self, model):
        named_params = list(model.named_parameters())
        param_names = [name for name, _ in named_params]
        spec = self.key_layers.strip()
        if spec.lower() == "all":
            return param_names
        if spec.lower() == "auto" or spec == "":
            if not param_names:
                return []
            last_name = param_names[-1]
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

    def _extract_update(self, client_model, global_model, key_param_names, device):
        client_params = dict(client_model.named_parameters())
        global_params = dict(global_model.named_parameters())
        chunks = []
        for name in key_param_names:
            if name not in client_params or name not in global_params:
                continue
            diff = client_params[name].detach().to(device).float() - global_params[name].detach().to(device).float()
            chunks.append(diff.reshape(-1))
        if not chunks:
            return torch.empty(0, device=device)
        return torch.cat(chunks, dim=0)

    def _pairwise_features(self, updates):
        n = len(updates)
        arr = np.stack([u.detach().cpu().numpy().astype(np.float64, copy=False) for u in updates], axis=0)
        norms = np.linalg.norm(arr, axis=1)
        feats = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                diff = arr[i] - arr[j]
                feats[i, 0] += np.linalg.norm(diff, ord=1)
                feats[i, 1] += np.linalg.norm(diff, ord=2)
                denom = norms[i] * norms[j] + 1e-12
                cos_sim = float(np.dot(arr[i], arr[j]) / denom) if denom > 0 else 0.0
                cos_sim = max(-1.0, min(1.0, cos_sim))
                feats[i, 2] += (1.0 - cos_sim) ** 2
        return feats

    def _mahalanobis_scores(self, features):
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        if features.shape[0] <= 1:
            return np.zeros(features.shape[0], dtype=np.float64)
        mu = np.mean(features, axis=0)
        centered = features - mu
        cov = np.cov(features.T)
        if cov.ndim == 0:
            cov = np.asarray([[float(cov)]], dtype=np.float64)
        cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
        cov = cov + self.cov_eps * np.eye(cov.shape[0], dtype=np.float64)
        inv_cov = np.linalg.pinv(cov)
        scores = np.zeros(features.shape[0], dtype=np.float64)
        for i in range(features.shape[0]):
            dist_sq = float(centered[i].dot(inv_cov).dot(centered[i].T))
            scores[i] = np.sqrt(max(dist_sq, 0.0))
        return scores

    def exec(self, client_models, global_model, num_dps, g_user_indices, device, *args, **kwargs):
        n = len(client_models)
        if n == 0:
            return [copy.deepcopy(global_model)], [1.0]
        if n == 1:
            return [copy.deepcopy(client_models[0])], [1.0]

        key_param_names = self._resolve_key_param_names(global_model)
        if not key_param_names:
            logger.warning("FedCPP: no key layer parameters resolved from '{}'; accepting all clients.".format(
                self.key_layers))
            return client_models, [1.0 / n for _ in range(n)]
        self._resolved_key_params = key_param_names

        updates = [self._extract_update(cm, global_model, key_param_names, device) for cm in client_models]
        if any(u.numel() == 0 for u in updates):
            logger.warning("FedCPP: empty key-layer update detected; accepting all clients.")
            return client_models, [1.0 / n for _ in range(n)]

        features = self._pairwise_features(updates)
        scores = self._mahalanobis_scores(features)
        keep_ratio = min(max(self.keep_ratio, 0.0), 1.0)
        keep_n = max(1, min(n, int(keep_ratio * n)))
        selected = np.argsort(scores, kind="mergesort")[:keep_n]

        safe_dps = _safe_num_dps(num_dps, n)
        selected_dps = safe_dps[selected]
        selected_sum = float(np.sum(selected_dps))
        if selected_sum <= 1e-12:
            reconstructed_freq = [1.0 / keep_n for _ in range(keep_n)]
        else:
            reconstructed_freq = [float(v) / selected_sum for v in selected_dps]

        selected_models = [client_models[int(i)] for i in selected]
        selected_users = [
            int(g_user_indices[int(i)]) if g_user_indices is not None and int(i) < len(g_user_indices) else int(i)
            for i in selected
        ]
        logger.info("FedCPP: n={}, key_layers={}, keep_ratio={}, selected={}/{}, scores={}, selected_users={}".format(
            n, key_param_names, self.keep_ratio, keep_n, n,
            np.round(scores, 6).tolist(), selected_users))
        logger.info("FedCPP: pairwise_features={}".format(np.round(features, 6).tolist()))
        return selected_models, reconstructed_freq


if __name__ == "__main__":
    # some tests here
    import copy
    import torch.nn as nn
    import torch.nn.functional as F


    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.conv1 = nn.Conv2d(1, 32, 3, 1)
            self.conv2 = nn.Conv2d(32, 64, 3, 1)
            self.dropout1 = nn.Dropout2d(0.25)
            self.dropout2 = nn.Dropout2d(0.5)
            self.fc1 = nn.Linear(9216, 128)
            self.fc2 = nn.Linear(128, 10)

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
            x = self.fc2(x)
            output = F.log_softmax(x, dim=1)
            return output


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # check 1, this should recover the global model
    sim_global_model = Net().to(device)
    sim_local_model1 = copy.deepcopy(sim_global_model)
    # sim_local_model = Net().to(device)
    defender = WeightDiffClippingDefense(norm_bound=5)
    defender.exec(client_model=sim_local_model1, global_model=sim_global_model)

    vec_global_sim_net = vectorize_net(sim_global_model)
    vec_local_sim_net1 = vectorize_net(sim_local_model1)

    # Norm Weight Diff: 0.0, Norm Clipped Weight Diff 0.0
    # Norm Global model: 8.843663215637207, Norm Clipped local model1: 8.843663215637207    
    print("Norm Global model: {}, Norm Clipped local model1: {}".format(torch.norm(vec_global_sim_net).item(),
                                                                        torch.norm(vec_local_sim_net1).item()))

    # check 2, adding some large perturbation
    sim_local_model2 = copy.deepcopy(sim_global_model)
    scaling_facor = 2
    for p_index, p in enumerate(sim_local_model2.parameters()):
        p.data = p.data + torch.randn(p.size()) * scaling_facor
    defender.exec(client_model=sim_local_model2, global_model=sim_global_model)
    vec_local_sim_net2 = vectorize_net(sim_local_model2)

    # Norm Weight Diff: 2191.04345703125, Norm Clipped Weight Diff 4.999983787536621
    # Norm Global model: 8.843663215637207, Norm Clipped local model1: 10.155366897583008    
    print("Norm Global model: {}, Norm Clipped local model1: {}".format(torch.norm(vec_global_sim_net).item(),
                                                                        torch.norm(vec_local_sim_net2).item()))
