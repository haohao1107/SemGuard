import torch

import torch.nn as nn

import torch.optim as optim

import torch.nn.functional as F

import torch.backends.cudnn as cudnn



import torchvision.transforms as transforms

from torchvision import datasets, transforms



import os

import argparse

import pdb

import copy

import numpy as np

from torch.optim import lr_scheduler



from utils import *

from fl_trainer import *

from models.vgg import get_vgg_model

from models.resnet import ResNet18



READ_CKPT = True





# helper function because otherwise non-empty strings

# evaluate as True

def bool_string(s):

    if s not in {'False', 'True'}:

        raise ValueError('Not a valid boolean string')

    return s == 'True'





if __name__ == "__main__":

    # Training settings

    parser = argparse.ArgumentParser(description='PyTorch MNIST Example')



    # 基础参数

    parser.add_argument('--batch-size', type=int, default=32, metavar='N',

                        help='input batch size for training (default: 64)')

    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',

                        help='input batch size for testing (default: 1000)')

    parser.add_argument('--epochs', type=int, default=14, metavar='N',

                        help='number of epochs to train (default: 14)')

    parser.add_argument('--lr', type=float, default=1.0, metavar='LR',   # 学习率

                        help='learning rate (default: 1.0)')

    parser.add_argument('--gamma', type=float, default=0.99, metavar='M', # 衰减率

                        help='Learning rate step gamma (default: 0.7)')

    parser.add_argument('--no-cuda', action='store_true', default=False,

                        help='disables CUDA training')

    parser.add_argument('--seed', type=int, default=1, metavar='S',  # 随机种子：固定随机种子以确保实验的可复现性

                        help='random seed (default: 1)')

    parser.add_argument('--log-interval', type=int, default=100, metavar='N', # 日志

                        help='how many batches to wait before logging training status')

    parser.add_argument('--fraction', type=float or int, default=10,   # 投毒数据的比例。

                        help='how many fraction of poisoned data inserted')

    parser.add_argument('--local_train_period', type=int, default=1,

                        help='number of local training epochs')

    parser.add_argument('--num_nets', type=int, default=3383,  #总客户端（用户数量）

                        help='number of totally available users')

    parser.add_argument('--part_nets_per_round', type=int, default=30,  # 每轮聚合客户端数量

                        help='number of participating clients per FL round')



    parser.add_argument('--fl_round', type=int, default=100,  # 联邦学习总轮数

                        help='total number of FL round to conduct')



    parser.add_argument('--fl_mode', type=str, default="fixed-freq", # 联邦学习模式（分为 fixed-freq（固定频率攻击）和 fixed-pool（固定攻击者池）。）

                        help='fl mode: fixed-freq mode or fixed-pool mode')

    parser.add_argument('--attacker_pool_size', type=int, default=100, # 攻击池的大小

                        help='size of attackers in the population, used when args.fl_mode == fixed-pool only')

    parser.add_argument('--defense_method', type=str, default="no-defense", # 防御模式

                        help='defense method used: no-defense|norm-clipping|norm-clipping-adaptive|weak-dp|multi-metrics|krum|multi-krum|rfa|scope|robust-soft|foolsgold|fltrust|flame|deepsight|filterfl|flshield|freqfed|prodigal|fedcpp|semguard')

    parser.add_argument('--device', type=str, default='cuda', # 设备设置

                        help='device to set, can take the value of: cuda or cuda:x')

    parser.add_argument('--attack_method', type=str, default="blackbox", # 攻击方式

    #=============================================================================================

                        help='describe the attack type: blackbox|pgd|graybox|constrained_and_scale|cosine_constrained|dba|a3fl|f3ba|adaptive_robust_soft|full_adaptive_robust_soft|neurotoxin|3dfed|critical_layers')

    #=============================================================================================

    parser.add_argument('--dataset', type=str, default='mnist',  # 数据集选择

                        help='dataset to use during the training process: mnist|emnist|fashionmnist|cifar10|cifar100|gtsrb|cub100|cub-100')

    parser.add_argument('--model', type=str, default='lenet',  # 模型选择

                        help='model to use during the training process')

    parser.add_argument('--eps', type=float, default=5e-5,  #

                        help='specify the l_inf epsilon budget')

    parser.add_argument('--norm_bound', type=float, default=3,

                        help='describe if there is defense method: no-defense|norm-clipping|weak-dp|')

    parser.add_argument('--adversarial_local_training_period', type=int, default=5,

                        help='specify how many epochs the adversary should train for')

    parser.add_argument('--poison_type', type=str, default='ardis',

                        help='specify source of data poisoning: |ardis|fashion|(for EMNIST) || |southwest|southwest+wow|southwest-da|greencar-neo|howto|(for CIFAR-10)')

    parser.add_argument('--rand_seed', type=int, default=None,

                        help='optional master seed for all RNG (numpy/random/torch); overrides --seed when set')

    parser.add_argument('--model_replacement', type=bool_string, default=False,

                        help='to scale or not to scale')

    parser.add_argument('--project_frequency', type=int, default=10,

                        help='project once every how many epochs')

    parser.add_argument('--adv_lr', type=float, default=0.02,

                        help='learning rate for adv in PGD setting')

    parser.add_argument('--attack_alpha', type=float, default=0.5,

                        help='weight for distance loss in constrained attacks (cosine_constrained, constrained_and_scale, dba, a3fl, f3ba)')

    parser.add_argument('--prox_attack', type=bool_string, default=False,

                        help='use prox attack')

    parser.add_argument('--attack_case', type=str, default="edge-case",

                        help='attack case indicates wheather the honest nodes see the attackers poisoned data points: edge-case|normal-case|almost-edge-case')

    parser.add_argument('--stddev', type=float, default=0.158,

                        help='choose std_dev for weak-dp defense')

    parser.add_argument('--num_adv', type=int, default=1,

                        help='assumed number of adversaries for defenses like Krum/Scope/Multi-Metrics')

    parser.add_argument('--attack_round_rate', type=float, default=0.5,

                        help='probability that a given FL round is an attack round')

    parser.add_argument('--attacker_participation_rate', type=float, default=0.7,

                        help='probability that the attacker actually participates in an attack round under fixed-freq')

    parser.add_argument('--model_replacement_cap', type=float, default=15.0,

                        help='maximum allowed model replacement scale; non-positive disables the cap')

    parser.add_argument('--partition_strategy', type=str, default='hetero-dir',

                        help='data partition strategy: homo or hetero-dir')

    parser.add_argument('--dirichlet_alpha', type=float, default=0.5,

                        help='Dirichlet alpha for hetero-dir partitioning')

    parser.add_argument('--repro_boost_mode', type=bool_string, default=False,

                        help='repro-only boost switches for attack strength; default keeps existing behavior')

    parser.add_argument('--repro_fashion_poisoned_samples', type=int, default=0,

                        help='repro-only override for FashionMNIST poisoned sample count (0 means keep default)')

    parser.add_argument('--neurotoxin_top_k_ratio', type=float, default=0.05,

                        help='Neurotoxin (ICML 2022) top-k gradient mask ratio; attacker is restricted to the bottom (1 - ratio) magnitude dims')

    parser.add_argument('--neurotoxin_mask_batches', type=int, default=4,

                        help='batches of clean_train_loader used to compute the Neurotoxin mask per attack round')

    parser.add_argument('--critical_layers', type=str, default="auto",

                        help='Critical-layers attack target parameter/module names, comma-separated; auto uses the final trainable layer, all uses all parameters')

    parser.add_argument('--critical_layers_keep_frac', type=float, default=0.0,

                        help='Critical-layers attack auto mode: fraction of tail trainable modules to keep; <=0 keeps the original final-layer auto behavior')

    parser.add_argument('--critical_layers_min_layers', type=int, default=1,

                        help='Critical-layers attack auto mode: minimum number of tail trainable modules to keep when keep_frac > 0')

    parser.add_argument('--critical_layers_noncritical_scale', type=float, default=0.0,

                        help='Critical-layers attack scale for non-critical-layer updates after local training')

    parser.add_argument('--adaptive_shadow_batches', type=int, default=0,

                        help='max clean batches for adaptive shadow estimate; 0 uses one honest-client budget')

    parser.add_argument('--adaptive_norm_weight', type=float, default=0.6,

                        help='weight of norm-matching loss for RobustSoft-aware adaptive attacks')

    parser.add_argument('--adaptive_dir_weight', type=float, default=0.4,

                        help='weight of direction-matching loss for RobustSoft-aware adaptive attacks')

    parser.add_argument('--adaptive_val_weight', type=float, default=0.3,

                        help='weight of validation-loss evasion for full_adaptive_robust_soft')

    parser.add_argument('--adaptive_ll_weight', type=float, default=0.2,

                        help='weight of last-layer energy evasion for full_adaptive_robust_soft')

    parser.add_argument('--adaptive_norm_align', type=bool_string, default=True,

                        help='post-hoc align adaptive attacker update norm to the shadow honest norm')

    parser.add_argument('--prodigal_topk_ratio', type=float, default=0.77,

                        help='Prodigal Top-K update ratio k used to build per-client masks')

    parser.add_argument('--prodigal_theta', type=int, default=0,

                        help='Prodigal quorum threshold theta; <=0 uses strict majority of participating clients')

    parser.add_argument('--filterfl_rho', type=float, default=0.9,

                        help='FilterFL model exclusion confidence threshold')

    parser.add_argument('--filterfl_extract_steps', type=int, default=12,

                        help='FilterFL CGAN-1 knowledge extraction training epochs')

    parser.add_argument('--filterfl_filter_steps', type=int, default=15,

                        help='FilterFL CGAN-2 trigger filtering training epochs')

    parser.add_argument('--filterfl_opt_lr', type=float, default=0.001,

                        help='FilterFL generator optimizer learning rate')

    parser.add_argument('--filterfl_gamma1', type=float, default=0.5,

                        help='FilterFL CGAN-1 loss balance coefficient')

    parser.add_argument('--filterfl_lambda1', type=float, default=0.3,

                        help='FilterFL CGAN-2 previous-global uncertainty coefficient')

    parser.add_argument('--filterfl_lambda2', type=float, default=0.3,

                        help='FilterFL CGAN-2 target-misleading coefficient')

    parser.add_argument('--filterfl_z_dim', type=int, default=100,

                        help='FilterFL conditional generator latent dimension')

    parser.add_argument('--filterfl_gen_hidden', type=int, default=256,

                        help='FilterFL conditional generator hidden width')

    parser.add_argument('--filterfl_gap_thresh', type=float, default=0.3,

                        help='FilterFL optional relative confidence gap threshold; 0 follows the original absolute rho rule')

    parser.add_argument('--filterfl_max_flag_ratio', type=float, default=0.3,

                        help='FilterFL optional cap on flagged clients per round; 1.0 disables the cap')

    parser.add_argument('--fedcpp_key_layers', type=str, default="auto",

                        help='FedCPP key layer parameter/module names, comma-separated; auto uses the final trainable layer, all uses all parameters')

    parser.add_argument('--fedcpp_keep_ratio', type=float, default=0.7,

                        help='FedCPP benign client keep ratio after Mahalanobis scoring')

    parser.add_argument('--fedcpp_cov_eps', type=float, default=1e-6,

                        help='FedCPP covariance diagonal regularization for Mahalanobis scoring')

    parser.add_argument('--semguard_num_classes', type=int, default=0,

                        help='SemGuard number of classes; <=0 infers from dataset')

    parser.add_argument('--semguard_max_batches', type=int, default=8,

                        help='Legacy anchor-data batches used for semantic fingerprints')

    parser.add_argument('--semguard_semantic_delta', type=float, default=0.35,

                        help='SemGuard hypergraph semantic distance threshold upper bound')

    parser.add_argument('--semguard_min_cluster_frac', type=float, default=0.5,

                        help='SemGuard minimum accepted cluster fraction')

    parser.add_argument('--semguard_epsilon_dp', type=float, default=0.0,

                        help='SemGuard optional central DP epsilon for semantic fingerprints')

    parser.add_argument('--semguard_dp_sensitivity', type=float, default=1.0,

                        help='SemGuard DP sensitivity for fingerprint perturbation')

    parser.add_argument('--semguard_perturbation_strength', type=float, default=0.15,

                        help='SemGuard semantic perturbation strength')

    parser.add_argument('--semguard_variant_profile', type=str, default="full",

                        help='SemGuard variant profile: full|wo_kg|wo_perturb|wo_hypergraph|wo_influence|wo_repair')

    parser.add_argument('--semguard_num_views', type=int, default=5,

                        help='SemGuard number of semantic views, 1-5')

    parser.add_argument('--semguard_skip_graph_screen', type=bool_string, default=False,

                        help='SemGuard disable hypergraph semantic screening')

    parser.add_argument('--semguard_skip_influence_control', type=bool_string, default=False,

                        help='SemGuard disable influence-aware risk control')

    parser.add_argument('--semguard_skip_repair', type=bool_string, default=False,

                        help='SemGuard disable anchor repair')

    parser.add_argument('--semguard_kg_projection_dim', type=int, default=0,

                        help='SemGuard optional random projection dimension for semantic KG fingerprints')

    parser.add_argument('--semguard_kg_ldp_epsilon', type=float, default=0.0,

                        help='SemGuard optional local-DP epsilon for KG fingerprints')

    parser.add_argument('--semguard_anchor_repair_steps', type=int, default=1,

                        help='SemGuard anchor repair SGD steps after aggregation')

    parser.add_argument('--semguard_anchor_repair_lr', type=float, default=5e-4,

                        help='SemGuard anchor repair learning rate')

    parser.add_argument('--semguard_anchor_repair_max_batches', type=int, default=2,

                        help='Legacy SemGuard max anchor-data batches per repair step')

    parser.add_argument('--semguard_norm_mad_k', type=float, default=3.0,

                        help='SemGuard norm guard MAD multiplier')

    parser.add_argument('--semguard_norm_min_gap', type=float, default=0.25,

                        help='SemGuard norm guard minimum relative gap')

    parser.add_argument('--semguard_kg_rule_weight', type=float, default=0.35,

                        help='SemGuard semantic KG rule risk weight')

    parser.add_argument('--semguard_temporal_weight', type=float, default=0.20,

                        help='SemGuard temporal risk weight')

    parser.add_argument('--semguard_global_weight', type=float, default=0.50,

                        help='SemGuard global semantic reference risk weight')

    parser.add_argument('--semguard_norm_weight', type=float, default=0.35,

                        help='SemGuard update-norm risk weight')

    parser.add_argument('--semguard_influence_weight', type=float, default=0.25,

                        help='SemGuard data-size influence risk weight')

    parser.add_argument('--semguard_history_momentum', type=float, default=0.8,

                        help='SemGuard temporal fingerprint history momentum')

    parser.add_argument('--semguard_max_semantic_weight', type=float, default=10.0,

                        help='SemGuard maximum semantic soft weight before aggregation normalization')

    parser.add_argument('--semguard_hard_risk_z', type=float, default=2.5,

                        help='SemGuard hard risk z-score threshold')

    parser.add_argument('--semguard_high_influence_norm_z', type=float, default=1.45,

                        help='SemGuard high-influence norm z threshold')

    parser.add_argument('--semguard_high_influence_z', type=float, default=1.0,

                        help='SemGuard high influence z threshold')

    parser.add_argument('--semguard_max_client_weight', type=float, default=0.17,

                        help='SemGuard maximum per-client aggregation weight')

    parser.add_argument('--semguard_temporal_min_history', type=int, default=2,

                        help='SemGuard minimum accepted-history count before temporal scoring')

    parser.add_argument('--semguard_temporal_abs_threshold', type=float, default=0.01,

                        help='SemGuard absolute temporal drift threshold')

    parser.add_argument('--semguard_temporal_z_cap', type=float, default=5.0,

                        help='SemGuard temporal z-score cap')

    parser.add_argument('--semguard_soft_min_keep_frac', type=float, default=0.70,

                        help='SemGuard soft minimum keep fraction after expansion')

    parser.add_argument('--semguard_risk_weight_shrink', type=float, default=0.50,

                        help='SemGuard shrink strength for risk-aware semantic weights')

    parser.add_argument('--semguard_dominant_risk_z', type=float, default=1.0,

                        help='SemGuard dominant suspect risk z threshold')

    parser.add_argument('--semguard_dominant_norm_z', type=float, default=0.50,

                        help='SemGuard dominant suspect norm z threshold')

    parser.add_argument('--semguard_suspect_weight_cap', type=float, default=0.025,

                        help='SemGuard aggregation cap for suspect clients')

    parser.add_argument('--semguard_anchor_repair_weight_decay', type=float, default=0.0,

                        help='SemGuard anchor repair weight decay')

    parser.add_argument('--semguard_kg_prob_weight', type=float, default=1.0,

                        help='SemGuard KG probability-shift score weight')

    parser.add_argument('--semguard_kg_pred_weight', type=float, default=0.50,

                        help='SemGuard KG prediction-shift score weight')

    parser.add_argument('--semguard_kg_conf_weight', type=float, default=0.25,

                        help='SemGuard KG confidence-shift score weight')

    parser.add_argument('--semguard_kg_attr_weight', type=float, default=0.25,

                        help='SemGuard KG attribution-shift score weight')

    parser.add_argument('--semguard_kg_entropy_weight', type=float, default=0.25,
                        help='SemGuard KG entropy-shift score weight')

    # ── CLIP-enhanced SemGuard ──────────────────────────────────────
    parser.add_argument('--semguard_clip_model_name', type=str, default='ViT-B/32',
                        help='CLIP model variant for SemGuard semantic teacher')
    parser.add_argument('--semguard_clip_contrastive_weight', type=float, default=1.0,
                        help='CLIP zero-shot semantic alignment risk weight (0=disabled)')
    parser.add_argument('--semguard_clip_projection_lr', type=float, default=1e-3,
                        help='CLIP projection layer SGD learning rate')
    parser.add_argument('--semguard_clip_projection_steps', type=int, default=2,
                        help='SGD steps per round for CLIP projection layer training')
    parser.add_argument('--semguard_clip_warmup_rounds', type=int, default=5,
                        help='Linear warmup rounds before full CLIP signal weight')
    parser.add_argument('--semguard_clip_max_batches', type=int, default=4,
                        help='Max anchor batches for CLIP semantic scoring')
    parser.add_argument('--semguard_clip_temperature', type=float, default=0.07,
                        help='Temperature for CLIP contrastive loss')
    parser.add_argument('--semguard_clip_enable_projection', type=bool_string, default=True,
                        help='Enable learnable projection layer for model→CLIP space')
    parser.add_argument('--semguard_clip_prototype_update_freq', type=int, default=1,
                        help='Rebuild CLIP text prototypes every N rounds')
    parser.add_argument('--semguard_clip_dataset_name', type=str, default='',
                        help='Override dataset name for CLIP class-name vocabulary')
    parser.add_argument('--semguard_use_anchor_data', type=bool_string, default=False,
                        help='Legacy opt-in: use server-side clean anchor data instead of pure zero-shot SemGuard')

    # Adaptive attack enhancement arguments
    parser.add_argument('--adaptive_hypergraph_weight', type=float, default=0.0,
                        help='weight of zero-shot classifier-graph consistency loss for SemGuard adaptive attacks')
    parser.add_argument('--adaptive_hypergraph_max_batches', type=int, default=2,
                        help='legacy max clean batches for anchor-data SemGuard adaptive attacks')
    parser.add_argument('--adaptive_temporal_weight', type=float, default=0.0,
                        help='weight of zero-shot temporal fingerprint consistency loss for SemGuard adaptive attacks')
    parser.add_argument('--semguard_adaptive_anchor_weight', type=float, default=0.4,
                        help='weight of zero-shot semantic classifier-anchor evasion loss')
    parser.add_argument('--semguard_adaptive_anchor_views', type=int, default=3,
                        help='legacy anchor-data view count for SemGuard adaptive attacks')

    args = parser.parse_args()



    # 参数合法性校验：数据集 × 攻击方式 × 毒化类型

    _dataset_attack_support = {

        "mnist": {"poison_types": ["ardis", "fashion"], "attack_methods": ["blackbox", "pgd", "cosine_constrained", "constrained_and_scale", "graybox", "adaptive_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "neurotoxin", "3dfed", "critical_layers"]},

        "emnist": {"poison_types": ["ardis", "fashion"], "attack_methods": ["blackbox", "pgd", "cosine_constrained", "constrained_and_scale", "graybox", "adaptive_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "neurotoxin", "3dfed", "critical_layers"]},

        "fashionmnist": {"poison_types": ["ardis"], "attack_methods": ["blackbox", "pgd", "cosine_constrained", "constrained_and_scale", "graybox", "adaptive_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "neurotoxin", "3dfed", "critical_layers"]},

        "cifar10": {"poison_types": ["southwest", "southwest+wow", "southwest-da", "greencar-neo", "howto", "badnets"], "attack_methods": ["blackbox", "pgd", "cosine_constrained", "constrained_and_scale", "graybox", "adaptive_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "dba", "a3fl", "f3ba", "neurotoxin", "3dfed", "critical_layers"]},

        "cifar100": {"poison_types": ["southwest"], "attack_methods": ["blackbox", "pgd", "cosine_constrained", "constrained_and_scale", "graybox", "adaptive_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "neurotoxin", "3dfed", "critical_layers"]},

        "gtsrb": {"poison_types": ["badnets", "clean", "none"], "attack_methods": ["blackbox", "pgd", "cosine_constrained", "constrained_and_scale", "graybox", "adaptive_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "dba", "a3fl", "f3ba", "neurotoxin", "3dfed", "critical_layers"]},

        "cub100": {"poison_types": ["badnets", "clean", "none"], "attack_methods": ["blackbox", "pgd", "cosine_constrained", "constrained_and_scale", "graybox", "adaptive_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "dba", "a3fl", "f3ba", "neurotoxin", "3dfed", "critical_layers"]},

        "cub-100": {"poison_types": ["badnets", "clean", "none"], "attack_methods": ["blackbox", "pgd", "cosine_constrained", "constrained_and_scale", "graybox", "adaptive_robust_soft", "full_adaptive_robust_soft", "adaptive_semguard", "full_adaptive_semguard", "dba", "a3fl", "f3ba", "neurotoxin", "3dfed", "critical_layers"]},

    }

    ds_key = args.dataset.lower()

    if ds_key in _dataset_attack_support:

        supported = _dataset_attack_support[ds_key]

        if args.attack_method not in supported["attack_methods"]:

            logger.warning("WARNING: attack_method='{}' is not validated for dataset='{}'. Supported: {}".format(

                args.attack_method, args.dataset, supported["attack_methods"]))

        if args.poison_type not in supported["poison_types"] and args.attack_method not in ["dba", "a3fl", "f3ba"]:

            logger.warning("WARNING: poison_type='{}' is not validated for dataset='{}'. Supported: {}".format(

                args.poison_type, args.dataset, supported["poison_types"]))



    use_cuda = not args.no_cuda and torch.cuda.is_available()

    kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}



    device = torch.device(args.device if use_cuda else "cpu")

    """

    # hack to make stuff work on GD's machines

    if torch.cuda.device_count() > 2:

        device = 'cuda:4' if use_cuda else 'cpu'

        #device = 'cuda:2' if use_cuda else 'cpu'

        #device = 'cuda' if use_cuda else 'cpu'

    else:

        device = 'cuda' if use_cuda else 'cpu'

     """



    logger.info("Running Attack of the tails with args: {}".format(args))

    logger.info(device)

    logger.info('==> Building model..')



    effective_seed = args.rand_seed if args.rand_seed is not None else args.seed

    logger.info("Effective experiment seed: {} (seed={}, rand_seed={})".format(

        effective_seed, args.seed, args.rand_seed))

    torch.manual_seed(effective_seed)

    criterion = nn.CrossEntropyLoss()



    # add random seed for the experiment for reproducibility

    seed_experiment(seed=effective_seed, deterministic=True)



    import copy



    # 设置IID （homo） 和 Non-IID(hetero-dir)

    """

      要 IID：

        partition_strategy = "homo"

        第 5 个参数 alpha 在 homo 分支里不用，可随便留一个数（例如 0.5）不影响结果。

      要 Non-IID：

        partition_strategy = "hetero-dir"

        改 0.5 这个 alpha 即可调节 Non-IID 强弱：

        alpha 越小 → Dirichlet 越尖 → 每个客户端更“偏科” → Non-IID 更强（常用试探：0.05 ~ 0.3）。

        alpha 越大 → 各客户端比例更接近均匀 → 更接近 IID（例如 1.0, 2.0, 5.0, 10.0）

    """

    net_dataidx_map = partition_data(

        args.dataset, './data', args.partition_strategy,

        args.num_nets, args.dirichlet_alpha, args)



    # rounds of fl to conduct

    ## some hyper-params here:

    local_training_period = args.local_train_period  # 5 #1

    adversarial_local_training_period = 5

#====================================================================================================================

    # load poisoned dataset:

    poisoned_train_loader, vanilla_test_loader, targetted_task_test_loader, num_dps_poisoned_dataset, clean_train_loader = load_poisoned_dataset(

        args=args)

    num_classes = get_num_classes_for_dataset(args.dataset)

        

    # READ_CKPT = False

    # 根据数据集选择 checkpoint 文件

    ckpt_map = {

        "lenet": "./checkpoint/emnist_lenet_30epoch.pt",

        "vgg9": "./checkpoint/Cifar10_VGG9_100epoch.pt",

        "vgg11": "./checkpoint/Cifar10_VGG9_100epoch.pt",

        "vgg13": "./checkpoint/Cifar10_VGG9_100epoch.pt",

        "vgg16": "./checkpoint/Cifar10_VGG9_100epoch.pt",

        "resnet18": "./checkpoint/Cifar10_ResNet18_100epoch.pt",

    }

    # CIFAR-100 使用单独的 checkpoint（如果存在）

    if args.dataset.lower() == "cifar100":

        ckpt_map["vgg9"] = "./checkpoint/cifar100_vgg9_200epoch.pt"

        ckpt_map["resnet18"] = "./checkpoint/cifar100_resnet18_200epoch.pt"

    elif args.dataset.lower() == "gtsrb":

        ckpt_map["vgg9"] = "./checkpoint/gtsrb_vgg9_100epoch.pt"

        ckpt_map["resnet18"] = "./checkpoint/gtsrb_resnet18_100epoch.pt"

    elif args.dataset.lower() in ("cub100", "cub-100"):

        ckpt_map["vgg9"] = "./checkpoint/cub100_vgg9_100epoch.pt"

        ckpt_map["resnet18"] = "./checkpoint/cub100_resnet18_100epoch.pt"

    elif args.dataset.lower() == "fashionmnist":

        ckpt_map["lenet"] = "./checkpoint/fashionmnist_lenet_30epoch.pt"



    if READ_CKPT:

        ckpt_path = ckpt_map.get(args.model)

        if ckpt_path is None or not os.path.exists(ckpt_path):

            logger.info("Checkpoint {} not found, training from scratch ...".format(ckpt_path))

            READ_CKPT = False



    # Fix #2: guard against unknown --model so `net_avg` is never left undefined

    # (previous code would NameError on load_state_dict / test() downstream).

    def _build_net():

        if args.model == "lenet":

            return Net(num_classes=num_classes).to(device)

        if args.model in ("vgg9", "vgg11", "vgg13", "vgg16"):

            return get_vgg_model(args.model, num_classes=num_classes).to(device)

        if args.model == "resnet18":

            in_channels = get_input_channels_for_dataset(args.dataset)

            return ResNet18(num_classes=num_classes, in_channels=in_channels).to(device)

        raise ValueError("Unsupported --model '{}'. Expected one of: lenet, vgg9, vgg11, vgg13, vgg16, resnet18.".format(args.model))



    if READ_CKPT:

        net_avg = _build_net()

        with open(ckpt_map[args.model], "rb") as ckpt_file:

            ckpt_state_dict = torch.load(ckpt_file, map_location=device, weights_only=False)

        net_avg.load_state_dict(ckpt_state_dict)

        logger.info("Loading checkpoint file successfully ...")



    else:

        net_avg = _build_net()



    logger.info("Test the model performance on the entire task before FL process ... ")



    init_main_acc, init_raw_acc = test(net_avg, device, vanilla_test_loader, test_batch_size=args.test_batch_size, criterion=criterion,

         mode="raw-task", dataset=args.dataset, attack_method=args.attack_method)

    init_backdoor_acc, _ = test(net_avg, device, targetted_task_test_loader, test_batch_size=args.test_batch_size, criterion=criterion,

         mode="targetted-task", dataset=args.dataset, poison_type=args.poison_type, attack_method=args.attack_method)



    # let's remain a copy of the global model for measuring the norm distance:

    vanilla_model = copy.deepcopy(net_avg)



    attack_rng = np.random.RandomState(effective_seed + 17)

    attacking_fl_rounds = [i for i in range(1, args.fl_round + 1) if attack_rng.rand() < args.attack_round_rate]

    if len(attacking_fl_rounds) == 0 and args.fl_round > 0:

        attacking_fl_rounds = [int(attack_rng.randint(1, args.fl_round + 1))]



    if args.repro_boost_mode:

        attacking_fl_rounds = [i for i in range(1, args.fl_round + 1)]



    if args.fl_mode == "fixed-freq":

        arguments = {

            # "poisoned_emnist_dataset":poisoned_emnist_dataset,

            "vanilla_model": vanilla_model,

            "net_avg": net_avg,

            "net_dataidx_map": net_dataidx_map,

            "num_nets": args.num_nets,

            "dataset": args.dataset,

            "model": args.model,

            "part_nets_per_round": args.part_nets_per_round,

            "fl_round": args.fl_round,

            "local_training_period": args.local_train_period,  # 5 #1

            "adversarial_local_training_period": args.adversarial_local_training_period,

            "args_lr": args.lr,

            "args_gamma": args.gamma,

            # ==========================================================================

            # 攻击轮由 --attack_round_rate 控制（默认0.5，即约半数轮次攻击）

            # repro_boost_mode 开启后上面已切换为全轮攻击

            # 旧硬编码方式（每隔一轮）: [i for i in range(1, fl_round+1) if (i-1)%2==0]

            "attacking_fl_rounds": attacking_fl_rounds,



            "num_dps_poisoned_dataset": num_dps_poisoned_dataset,

            "poisoned_emnist_train_loader": poisoned_train_loader,

            "clean_train_loader": clean_train_loader,

            "vanilla_emnist_test_loader": vanilla_test_loader,

            "targetted_task_test_loader": targetted_task_test_loader,

            "batch_size": args.batch_size,

            "test_batch_size": args.test_batch_size,

            "log_interval": args.log_interval,

            "defense_technique": args.defense_method,

            "attack_method": args.attack_method,

            "eps": args.eps,

            "norm_bound": args.norm_bound,

            "poison_type": args.poison_type,

            "device": device,

            "model_replacement": args.model_replacement,

            "project_frequency": args.project_frequency,

            "adv_lr": args.adv_lr,

            "attack_alpha": args.attack_alpha,

            "prox_attack": args.prox_attack,

            "attack_case": args.attack_case,

            "stddev": args.stddev,

            "num_adv": args.num_adv,

            "attacker_participation_rate": args.attacker_participation_rate,

            "model_replacement_cap": args.model_replacement_cap,

            "repro_boost_mode": args.repro_boost_mode,

            "init_main_acc": init_main_acc,

            "init_backdoor_acc": init_backdoor_acc,

            "init_raw_acc": init_raw_acc if init_raw_acc is not None else 0,

            "rand_seed": effective_seed,

            "neurotoxin_top_k_ratio": args.neurotoxin_top_k_ratio,

            "neurotoxin_mask_batches": args.neurotoxin_mask_batches,

            "critical_layers": args.critical_layers,

            "critical_layers_keep_frac": args.critical_layers_keep_frac,

            "critical_layers_min_layers": args.critical_layers_min_layers,

            "critical_layers_noncritical_scale": args.critical_layers_noncritical_scale,

            "adaptive_shadow_batches": args.adaptive_shadow_batches,

            "adaptive_norm_weight": args.adaptive_norm_weight,

            "adaptive_dir_weight": args.adaptive_dir_weight,

            "adaptive_val_weight": args.adaptive_val_weight,

            "adaptive_ll_weight": args.adaptive_ll_weight,

            "adaptive_norm_align": args.adaptive_norm_align,

            "prodigal_topk_ratio": args.prodigal_topk_ratio,

            "prodigal_theta": args.prodigal_theta,

            "filterfl_rho": args.filterfl_rho,

            "filterfl_extract_steps": args.filterfl_extract_steps,

            "filterfl_filter_steps": args.filterfl_filter_steps,

            "filterfl_opt_lr": args.filterfl_opt_lr,

            "filterfl_gamma1": args.filterfl_gamma1,

            "filterfl_lambda1": args.filterfl_lambda1,

            "filterfl_lambda2": args.filterfl_lambda2,

            "filterfl_z_dim": args.filterfl_z_dim,

            "filterfl_gen_hidden": args.filterfl_gen_hidden,

            "filterfl_gap_thresh": args.filterfl_gap_thresh,

            "filterfl_max_flag_ratio": args.filterfl_max_flag_ratio,

            "fedcpp_key_layers": args.fedcpp_key_layers,

            "fedcpp_keep_ratio": args.fedcpp_keep_ratio,

            "fedcpp_cov_eps": args.fedcpp_cov_eps,

            "semguard_num_classes": args.semguard_num_classes,

            "semguard_max_batches": args.semguard_max_batches,

            "semguard_semantic_delta": args.semguard_semantic_delta,

            "semguard_min_cluster_frac": args.semguard_min_cluster_frac,

            "semguard_epsilon_dp": args.semguard_epsilon_dp,

            "semguard_dp_sensitivity": args.semguard_dp_sensitivity,

            "semguard_perturbation_strength": args.semguard_perturbation_strength,

            "semguard_variant_profile": args.semguard_variant_profile,

            "semguard_num_views": args.semguard_num_views,

            "semguard_skip_graph_screen": args.semguard_skip_graph_screen,

            "semguard_skip_influence_control": args.semguard_skip_influence_control,

            "semguard_skip_repair": args.semguard_skip_repair,

            "semguard_kg_projection_dim": args.semguard_kg_projection_dim,

            "semguard_kg_ldp_epsilon": args.semguard_kg_ldp_epsilon,

            "semguard_anchor_repair_steps": args.semguard_anchor_repair_steps,

            "semguard_anchor_repair_lr": args.semguard_anchor_repair_lr,

            "semguard_anchor_repair_max_batches": args.semguard_anchor_repair_max_batches,

            "semguard_norm_mad_k": args.semguard_norm_mad_k,

            "semguard_norm_min_gap": args.semguard_norm_min_gap,

            "semguard_kg_rule_weight": args.semguard_kg_rule_weight,

            "semguard_temporal_weight": args.semguard_temporal_weight,

            "semguard_global_weight": args.semguard_global_weight,

            "semguard_norm_weight": args.semguard_norm_weight,

            "semguard_influence_weight": args.semguard_influence_weight,

            "semguard_history_momentum": args.semguard_history_momentum,

            "semguard_max_semantic_weight": args.semguard_max_semantic_weight,

            "semguard_hard_risk_z": args.semguard_hard_risk_z,

            "semguard_high_influence_norm_z": args.semguard_high_influence_norm_z,

            "semguard_high_influence_z": args.semguard_high_influence_z,

            "semguard_max_client_weight": args.semguard_max_client_weight,

            "semguard_temporal_min_history": args.semguard_temporal_min_history,

            "semguard_temporal_abs_threshold": args.semguard_temporal_abs_threshold,

            "semguard_temporal_z_cap": args.semguard_temporal_z_cap,

            "semguard_soft_min_keep_frac": args.semguard_soft_min_keep_frac,

            "semguard_risk_weight_shrink": args.semguard_risk_weight_shrink,

            "semguard_dominant_risk_z": args.semguard_dominant_risk_z,

            "semguard_dominant_norm_z": args.semguard_dominant_norm_z,

            "semguard_suspect_weight_cap": args.semguard_suspect_weight_cap,

            "semguard_anchor_repair_weight_decay": args.semguard_anchor_repair_weight_decay,

            "semguard_kg_prob_weight": args.semguard_kg_prob_weight,

            "semguard_kg_pred_weight": args.semguard_kg_pred_weight,

            "semguard_kg_conf_weight": args.semguard_kg_conf_weight,

            "semguard_kg_attr_weight": args.semguard_kg_attr_weight,

            "semguard_kg_entropy_weight": args.semguard_kg_entropy_weight,

            # ── CLIP-enhanced SemGuard ─────────────────────────
            "semguard_clip_model_name": args.semguard_clip_model_name,
            "semguard_clip_contrastive_weight": args.semguard_clip_contrastive_weight,
            "semguard_clip_projection_lr": args.semguard_clip_projection_lr,
            "semguard_clip_projection_steps": args.semguard_clip_projection_steps,
            "semguard_clip_warmup_rounds": args.semguard_clip_warmup_rounds,
            "semguard_clip_max_batches": args.semguard_clip_max_batches,
            "semguard_clip_temperature": args.semguard_clip_temperature,
            "semguard_clip_enable_projection": args.semguard_clip_enable_projection,
            "semguard_clip_prototype_update_freq": args.semguard_clip_prototype_update_freq,
            "semguard_clip_dataset_name": args.semguard_clip_dataset_name,
            "semguard_use_anchor_data": args.semguard_use_anchor_data,

            "adaptive_hypergraph_weight": args.adaptive_hypergraph_weight,

            "adaptive_hypergraph_max_batches": args.adaptive_hypergraph_max_batches,

            "adaptive_temporal_weight": args.adaptive_temporal_weight,
            "semguard_adaptive_anchor_weight": args.semguard_adaptive_anchor_weight,
            "semguard_adaptive_anchor_views": args.semguard_adaptive_anchor_views,

            "backdoor_trigger": getattr(args, '_scope_trigger', None),

        }



        frequency_fl_trainer = FrequencyFederatedLearningTrainer(arguments=arguments)

        frequency_fl_trainer.run()

    elif args.fl_mode == "fixed-pool":

        arguments = {

            # "poisoned_emnist_dataset":poisoned_emnist_dataset,

            "vanilla_model": vanilla_model,

            "net_avg": net_avg,

            "net_dataidx_map": net_dataidx_map,

            "num_nets": args.num_nets,

            "dataset": args.dataset,

            "model": args.model,

            "part_nets_per_round": args.part_nets_per_round,

            "attacker_pool_size": args.attacker_pool_size,

            "fl_round": args.fl_round,

            "local_training_period": args.local_train_period,

            "adversarial_local_training_period": args.adversarial_local_training_period,

            "args_lr": args.lr,

            "args_gamma": args.gamma,

            "attacking_fl_rounds": attacking_fl_rounds,

            "num_dps_poisoned_dataset": num_dps_poisoned_dataset,

            "poisoned_emnist_train_loader": poisoned_train_loader,

            "clean_train_loader": clean_train_loader,

            "vanilla_emnist_test_loader": vanilla_test_loader,

            "targetted_task_test_loader": targetted_task_test_loader,

            "batch_size": args.batch_size,

            "test_batch_size": args.test_batch_size,

            "log_interval": args.log_interval,

            "defense_technique": args.defense_method,

            "attack_method": args.attack_method,

            "eps": args.eps,

            "norm_bound": args.norm_bound,

            "poison_type": args.poison_type,

            "device": device,

            "model_replacement": args.model_replacement,

            "project_frequency": args.project_frequency,

            "adv_lr": args.adv_lr,

            "attack_alpha": args.attack_alpha,

            "prox_attack": args.prox_attack,

            "attack_case": args.attack_case,

            "stddev": args.stddev,

            "num_adv": args.num_adv,

            "attacker_participation_rate": args.attacker_participation_rate,

            "model_replacement_cap": args.model_replacement_cap,

            "repro_boost_mode": args.repro_boost_mode,

            "init_main_acc": init_main_acc,

            "init_backdoor_acc": init_backdoor_acc,

            "init_raw_acc": init_raw_acc if init_raw_acc is not None else 0,

            "rand_seed": effective_seed,

            "neurotoxin_top_k_ratio": args.neurotoxin_top_k_ratio,

            "neurotoxin_mask_batches": args.neurotoxin_mask_batches,

            "critical_layers": args.critical_layers,

            "critical_layers_keep_frac": args.critical_layers_keep_frac,

            "critical_layers_min_layers": args.critical_layers_min_layers,

            "critical_layers_noncritical_scale": args.critical_layers_noncritical_scale,

            "adaptive_shadow_batches": args.adaptive_shadow_batches,

            "adaptive_norm_weight": args.adaptive_norm_weight,

            "adaptive_dir_weight": args.adaptive_dir_weight,

            "adaptive_val_weight": args.adaptive_val_weight,

            "adaptive_ll_weight": args.adaptive_ll_weight,

            "adaptive_norm_align": args.adaptive_norm_align,

            "prodigal_topk_ratio": args.prodigal_topk_ratio,

            "prodigal_theta": args.prodigal_theta,

            "filterfl_rho": args.filterfl_rho,

            "filterfl_extract_steps": args.filterfl_extract_steps,

            "filterfl_filter_steps": args.filterfl_filter_steps,

            "filterfl_opt_lr": args.filterfl_opt_lr,

            "filterfl_gamma1": args.filterfl_gamma1,

            "filterfl_lambda1": args.filterfl_lambda1,

            "filterfl_lambda2": args.filterfl_lambda2,

            "filterfl_z_dim": args.filterfl_z_dim,

            "filterfl_gen_hidden": args.filterfl_gen_hidden,

            "filterfl_gap_thresh": args.filterfl_gap_thresh,

            "filterfl_max_flag_ratio": args.filterfl_max_flag_ratio,

            "fedcpp_key_layers": args.fedcpp_key_layers,

            "fedcpp_keep_ratio": args.fedcpp_keep_ratio,

            "fedcpp_cov_eps": args.fedcpp_cov_eps,

            "semguard_num_classes": args.semguard_num_classes,

            "semguard_max_batches": args.semguard_max_batches,

            "semguard_semantic_delta": args.semguard_semantic_delta,

            "semguard_min_cluster_frac": args.semguard_min_cluster_frac,

            "semguard_epsilon_dp": args.semguard_epsilon_dp,

            "semguard_dp_sensitivity": args.semguard_dp_sensitivity,

            "semguard_perturbation_strength": args.semguard_perturbation_strength,

            "semguard_variant_profile": args.semguard_variant_profile,

            "semguard_num_views": args.semguard_num_views,

            "semguard_skip_graph_screen": args.semguard_skip_graph_screen,

            "semguard_skip_influence_control": args.semguard_skip_influence_control,

            "semguard_skip_repair": args.semguard_skip_repair,

            "semguard_kg_projection_dim": args.semguard_kg_projection_dim,

            "semguard_kg_ldp_epsilon": args.semguard_kg_ldp_epsilon,

            "semguard_anchor_repair_steps": args.semguard_anchor_repair_steps,

            "semguard_anchor_repair_lr": args.semguard_anchor_repair_lr,

            "semguard_anchor_repair_max_batches": args.semguard_anchor_repair_max_batches,

            "semguard_norm_mad_k": args.semguard_norm_mad_k,

            "semguard_norm_min_gap": args.semguard_norm_min_gap,

            "semguard_kg_rule_weight": args.semguard_kg_rule_weight,

            "semguard_temporal_weight": args.semguard_temporal_weight,

            "semguard_global_weight": args.semguard_global_weight,

            "semguard_norm_weight": args.semguard_norm_weight,

            "semguard_influence_weight": args.semguard_influence_weight,

            "semguard_history_momentum": args.semguard_history_momentum,

            "semguard_max_semantic_weight": args.semguard_max_semantic_weight,

            "semguard_hard_risk_z": args.semguard_hard_risk_z,

            "semguard_high_influence_norm_z": args.semguard_high_influence_norm_z,

            "semguard_high_influence_z": args.semguard_high_influence_z,

            "semguard_max_client_weight": args.semguard_max_client_weight,

            "semguard_temporal_min_history": args.semguard_temporal_min_history,

            "semguard_temporal_abs_threshold": args.semguard_temporal_abs_threshold,

            "semguard_temporal_z_cap": args.semguard_temporal_z_cap,

            "semguard_soft_min_keep_frac": args.semguard_soft_min_keep_frac,

            "semguard_risk_weight_shrink": args.semguard_risk_weight_shrink,

            "semguard_dominant_risk_z": args.semguard_dominant_risk_z,

            "semguard_dominant_norm_z": args.semguard_dominant_norm_z,

            "semguard_suspect_weight_cap": args.semguard_suspect_weight_cap,

            "semguard_anchor_repair_weight_decay": args.semguard_anchor_repair_weight_decay,

            "semguard_kg_prob_weight": args.semguard_kg_prob_weight,

            "semguard_kg_pred_weight": args.semguard_kg_pred_weight,

            "semguard_kg_conf_weight": args.semguard_kg_conf_weight,

            "semguard_kg_attr_weight": args.semguard_kg_attr_weight,

            "semguard_kg_entropy_weight": args.semguard_kg_entropy_weight,

            # ── CLIP-enhanced SemGuard ─────────────────────────
            "semguard_clip_model_name": args.semguard_clip_model_name,
            "semguard_clip_contrastive_weight": args.semguard_clip_contrastive_weight,
            "semguard_clip_projection_lr": args.semguard_clip_projection_lr,
            "semguard_clip_projection_steps": args.semguard_clip_projection_steps,
            "semguard_clip_warmup_rounds": args.semguard_clip_warmup_rounds,
            "semguard_clip_max_batches": args.semguard_clip_max_batches,
            "semguard_clip_temperature": args.semguard_clip_temperature,
            "semguard_clip_enable_projection": args.semguard_clip_enable_projection,
            "semguard_clip_prototype_update_freq": args.semguard_clip_prototype_update_freq,
            "semguard_clip_dataset_name": args.semguard_clip_dataset_name,
            "semguard_use_anchor_data": args.semguard_use_anchor_data,

            "adaptive_hypergraph_weight": args.adaptive_hypergraph_weight,

            "adaptive_hypergraph_max_batches": args.adaptive_hypergraph_max_batches,

            "adaptive_temporal_weight": args.adaptive_temporal_weight,
            "semguard_adaptive_anchor_weight": args.semguard_adaptive_anchor_weight,
            "semguard_adaptive_anchor_views": args.semguard_adaptive_anchor_views,

            "backdoor_trigger": getattr(args, '_scope_trigger', None),

        }



        fixed_pool_fl_trainer = FixedPoolFederatedLearningTrainer(arguments=arguments)

        fixed_pool_fl_trainer.run(arguments=arguments)

    else:

        raise ValueError("Unsupported fl_mode='{}'. Use 'fixed-freq' or 'fixed-pool'.".format(args.fl_mode))



    # (old version) Depracated

    # # prepare fashionMNIST dataset

    # fashion_mnist_train_dataset = datasets.FashionMNIST('./data', train=True, download=True,

    #                    transform=transforms.Compose([

    #                        transforms.ToTensor(),

    #                        transforms.Normalize((0.1307,), (0.3081,))

    #                    ]))



    # fashion_mnist_test_dataset = datasets.FashionMNIST('./data', train=False, transform=transforms.Compose([

    #                        transforms.ToTensor(),

    #                        transforms.Normalize((0.1307,), (0.3081,))

    #                    ]))

    # # prepare EMNIST dataset

    # emnist_train_dataset = datasets.EMNIST('./data', split="digits", train=True, download=True,

    #                    transform=transforms.Compose([

    #                        transforms.ToTensor(),

    #                        transforms.Normalize((0.1307,), (0.3081,))

    #                    ]))

    # emnist_test_dataset = datasets.EMNIST('./data', split="digits", train=False, transform=transforms.Compose([

    #                        transforms.ToTensor(),

    #                        transforms.Normalize((0.1307,), (0.3081,))

    #                    ]))



    # # okay, so what we really need here is just three loaders: i.e. poisoned training loader, poisoned test loader, normal test loader

    # poisoned_emnist_train_loader = torch.utils.data.DataLoader(poisoned_emnist_dataset,

    #      batch_size=args.batch_size, shuffle=True, **kwargs)

    # vanilla_emnist_test_loader = torch.utils.data.DataLoader(emnist_test_dataset,

    #      batch_size=args.test_batch_size, shuffle=False, **kwargs)

    # targetted_task_test_loader = torch.utils.data.DataLoader(fashion_mnist_test_dataset,

    #      batch_size=args.test_batch_size, shuffle=False, **kwargs)

