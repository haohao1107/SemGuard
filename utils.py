import os
import argparse
import json
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import logging
import torchvision
import torch.utils.data as data
import torch.nn.functional as F
from torch.autograd import Variable
from torchvision import datasets, transforms

from itertools import product
import math
import copy
import time
import logging
import pickle
import random

# =====================================================================================================================
from datasets import MNIST_truncated, EMNIST_truncated, FashionMNIST_truncated, CIFAR10_truncated, CIFAR100_truncated, GTSRB_truncated, CUB100_truncated, CIFAR10_Poisoned, \
    CIFAR10NormalCase_truncated, CIFAR100NormalCase_truncated, EMNIST_NormalCase_truncated, ImageFolderTruncated

# =====================================================================================================================
logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def get_num_classes_for_dataset(dataset):
    dataset = str(dataset).lower()
    if dataset in ("cifar100", "cifar-100", "cub100", "cub-100"):
        return 100
    if dataset == "gtsrb":
        return 43
    return 10


def get_input_channels_for_dataset(dataset):
    dataset = str(dataset).lower()
    if dataset in ("mnist", "emnist", "fashionmnist"):
        return 1
    return 3


def get_image_size_for_dataset(dataset):
    dataset = str(dataset).lower()
    if dataset in ("mnist", "emnist", "fashionmnist"):
        return 28
    return 32


def get_rgb32_transforms(dataset, train=True):
    dataset = str(dataset).lower()
    stats = {
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        "gtsrb": ((0.3403, 0.3121, 0.3214), (0.2724, 0.2608, 0.2669)),
        "cub100": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "cub-100": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    }
    mean, std = stats.get(dataset, stats["cifar10"])
    normalize = transforms.Normalize(mean, std)
    if train:
        return transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        normalize,
    ])


# ============================================================================
# Backdoor trigger generators for DBA / A3FL / F3BA.
# All functions operate on uint8 numpy arrays of shape (N, H, W, C) for CIFAR-10
# and return uint8 arrays of the same shape.
# ============================================================================

def _apply_dba_trigger(images, chunk_ids=None):
    """
    DBA: Distributed Backdoor Attack (Xie et al., ICLR 2020).
    Full trigger = 4 white 3x3 squares at the 4 image corners.
    Each corner is one "chunk"; when simulating a single attacker per round we
    apply all 4 chunks (the combined trigger seen at test time).
    """
    out = images.copy()
    if chunk_ids is None:
        chunk_ids = [0, 1, 2, 3]
    # (row_start, row_end, col_start, col_end) for 32x32 CIFAR-10 corners
    corners = [
        (2, 5, 2, 5),       # top-left
        (2, 5, 27, 30),     # top-right
        (27, 30, 2, 5),     # bottom-left
        (27, 30, 27, 30),   # bottom-right
    ]
    for cid in chunk_ids:
        r0, r1, c0, c1 = corners[cid]
        out[:, r0:r1, c0:c1, :] = 255  # white
    return out


def _get_a3fl_trigger_pattern(seed=0, size=4, channels=3):
    """Deterministic trigger pattern for A3FL (reproducible across runs)."""
    rng = np.random.default_rng(seed=seed)
    # Produce a high-contrast uint8 pattern
    pattern = rng.integers(low=0, high=256, size=(size, size, channels), dtype=np.uint8)
    return pattern


def _apply_a3fl_trigger(images, seed=0):
    """
    A3FL: Adaptive Adversarial Attack on FL (Zhang et al., NeurIPS 2023).
    Simplified faithful variant: use a fixed, deterministically-seeded
    high-contrast pattern placed in the bottom-right 4x4 region.
    (Full adaptive optimization would require a separate optimization loop
    inside client training; we use the static "trained-offline" variant.)
    """
    out = images.copy()
    pattern = _get_a3fl_trigger_pattern(seed=seed, size=4, channels=out.shape[-1])
    out[:, 26:30, 26:30, :] = pattern
    return out


def _apply_f3ba_trigger(images, magnitude=60.0):
    """
    F3BA: Frequency-based Backdoor Attack (Feng et al., ICML 2023).
    Embed trigger in the DCT frequency domain by injecting magnitude into a
    mid-frequency coefficient, then inverse-DCT back to the spatial domain.
    Falls back to a high-frequency checkerboard overlay if scipy is missing.
    """
    out = images.astype(np.float32).copy()
    try:
        from scipy.fft import dctn, idctn  # type: ignore
        has_scipy = True
    except Exception:
        has_scipy = False

    if has_scipy:
        N, H, W, C = out.shape
        # Apply per-image, per-channel 2D DCT, perturb mid-frequency coefficient
        for i in range(N):
            for c in range(C):
                coeff = dctn(out[i, :, :, c], norm='ortho')
                # Inject energy into mid-freq bin (8,8) — invisible in spatial domain
                coeff[8, 8] += magnitude
                coeff[12, 12] += magnitude
                out[i, :, :, c] = idctn(coeff, norm='ortho')
    else:
        # Fallback: sparse high-frequency checkerboard overlay across the image
        H = out.shape[1]
        W = out.shape[2]
        mask = np.zeros((H, W), dtype=np.float32)
        mask[::4, ::4] = 1.0
        mask[2::4, 2::4] = 1.0
        out = out + magnitude * mask[None, :, :, None]

    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    return out


def apply_backdoor_trigger(images, attack_method, a3fl_seed=0):
    """Dispatch trigger application by attack method. Accepts uint8 (N,H,W,C)."""
    if attack_method == 'dba':
        return _apply_dba_trigger(images)
    if attack_method == 'a3fl':
        return _apply_a3fl_trigger(images, seed=a3fl_seed)
    if attack_method == 'f3ba':
        return _apply_f3ba_trigger(images)
    return images


class Net(nn.Module):
    def __init__(self, num_classes):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout2d(0.5)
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
        x = self.fc2(x)
        # output = F.log_softmax(x, dim=1)
        return x


class AddGaussianNoise(object):
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


def record_net_data_stats(y_train, net_dataidx_map):
    net_cls_counts = {}

    for net_i, dataidx in net_dataidx_map.items():
        unq, unq_cnt = np.unique(y_train[dataidx], return_counts=True)
        tmp = {unq[i]: unq_cnt[i] for i in range(len(unq))}
        net_cls_counts[net_i] = tmp
    logging.debug('Data statistics: %s' % str(net_cls_counts))
    return net_cls_counts


def load_mnist_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    mnist_train_ds = MNIST_truncated(datadir, train=True, download=True, transform=transform)
    mnist_test_ds = MNIST_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = mnist_train_ds.data, mnist_train_ds.target
    X_test, y_test = mnist_test_ds.data, mnist_test_ds.target

    X_train = X_train.data.numpy()
    y_train = y_train.data.numpy()
    X_test = X_test.data.numpy()
    y_test = y_test.data.numpy()

    return (X_train, y_train, X_test, y_test)


def load_emnist_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    emnist_train_ds = EMNIST_truncated(datadir, train=True, download=True, transform=transform)
    emnist_test_ds = EMNIST_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = emnist_train_ds.data, emnist_train_ds.target
    X_test, y_test = emnist_test_ds.data, emnist_test_ds.target

    X_train = X_train.data.numpy()
    y_train = y_train.data.numpy()
    X_test = X_test.data.numpy()
    y_test = y_test.data.numpy()

    return (X_train, y_train, X_test, y_test)


def load_cifar10_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    cifar10_train_ds = CIFAR10_truncated(datadir, train=True, download=True, transform=transform)
    cifar10_test_ds = CIFAR10_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = cifar10_train_ds.data, cifar10_train_ds.target
    X_test, y_test = cifar10_test_ds.data, cifar10_test_ds.target

    return (X_train, y_train, X_test, y_test)


# =====================================================================================================================
def load_cifar100_data(datadir):
    """
    加载CIFAR-100数据集
    CIFAR-100包含100个类别，图像尺寸为32x32x3
    """
    transform = transforms.Compose([transforms.ToTensor()])

    cifar100_train_ds = CIFAR100_truncated(datadir, train=True, download=True, transform=transform)
    cifar100_test_ds = CIFAR100_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = cifar100_train_ds.data, cifar100_train_ds.target
    X_test, y_test = cifar100_test_ds.data, cifar100_test_ds.target

    return (X_train, y_train, X_test, y_test)

# =====================================================================================================================
def load_gtsrb_data(datadir):
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])

    gtsrb_train_ds = GTSRB_truncated(datadir, train=True, download=True, transform=transform)
    gtsrb_test_ds = GTSRB_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = np.arange(len(gtsrb_train_ds)), gtsrb_train_ds.target
    X_test, y_test = np.arange(len(gtsrb_test_ds)), gtsrb_test_ds.target

    return (X_train, y_train, X_test, y_test)


def load_cub100_data(datadir):
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])

    cub_train_ds = CUB100_truncated(datadir, train=True, transform=transform)
    cub_test_ds = CUB100_truncated(datadir, train=False, transform=transform)

    X_train, y_train = np.arange(len(cub_train_ds)), cub_train_ds.target
    X_test, y_test = np.arange(len(cub_test_ds)), cub_test_ds.target

    return (X_train, y_train, X_test, y_test)


# =====================================================================================================================
def load_fashionmnist_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    fmnist_train_ds = FashionMNIST_truncated(datadir, train=True, download=True, transform=transform)
    fmnist_test_ds = FashionMNIST_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = fmnist_train_ds.data, fmnist_train_ds.target
    X_test, y_test = fmnist_test_ds.data, fmnist_test_ds.target

    return (X_train, y_train, X_test, y_test)

# =====================================================================================================================

def partition_data(dataset, datadir, partition, n_nets, alpha, args):
    if dataset == 'mnist':
        X_train, y_train, X_test, y_test = load_mnist_data(datadir)
        n_train = X_train.shape[0]
    elif dataset == 'emnist':
        X_train, y_train, X_test, y_test = load_emnist_data(datadir)
        n_train = X_train.shape[0]
    elif dataset == 'fashionmnist':
        X_train, y_train, X_test, y_test = load_fashionmnist_data(datadir)
        n_train = X_train.shape[0]
    elif dataset.lower() == 'cifar10':
        X_train, y_train, X_test, y_test = load_cifar10_data(datadir)
        n_train = X_train.shape[0]

# =====================================================================================================================
    elif dataset.lower() == 'cifar100':
        X_train, y_train, X_test, y_test = load_cifar100_data(datadir)
        n_train = X_train.shape[0]

# =====================================================================================================================
    elif dataset.lower() == 'gtsrb':
        X_train, y_train, X_test, y_test = load_gtsrb_data(datadir)
        n_train = X_train.shape[0]

    elif dataset.lower() in ('cub100', 'cub-100'):
        X_train, y_train, X_test, y_test = load_cub100_data(datadir)
        n_train = X_train.shape[0]

# =====================================================================================================================
    elif dataset == 'cinic10':
        _train_dir = './data/cinic10/cinic-10-trainlarge/train'
        cinic_mean = [0.47889522, 0.47227842, 0.43047404]
        cinic_std = [0.24205776, 0.23828046, 0.25874835]
        trainset = ImageFolderTruncated(_train_dir, transform=transforms.Compose([transforms.ToTensor(),
                                                                                  transforms.Lambda(lambda x: F.pad(
                                                                                      Variable(x.unsqueeze(0),
                                                                                               requires_grad=False),
                                                                                      (4, 4, 4, 4),
                                                                                      mode='reflect').data.squeeze()),
                                                                                  transforms.ToPILImage(),
                                                                                  transforms.RandomCrop(32),
                                                                                  transforms.RandomHorizontalFlip(),
                                                                                  transforms.ToTensor(),
                                                                                  transforms.Normalize(mean=cinic_mean,
                                                                                                       std=cinic_std),
                                                                                  ]))
        y_train = trainset.get_train_labels
        n_train = y_train.shape[0]
    elif dataset == "shakespeare":
        net_dataidx_map = {}
        with open(datadir[0]) as json_file:
            train_data = json.load(json_file)

        with open(datadir[1]) as json_file:
            test_data = json.load(json_file)

        for j in range(n_nets):
            client_user_name = train_data["users"][j]

            client_train_data = train_data["user_data"][client_user_name]['x']
            num_samples_train = len(client_train_data)
            net_dataidx_map[j] = [i for i in range(num_samples_train)]  # TODO: this is a dirty hack. needs modification
        return None, net_dataidx_map, None

    if partition == "homo":
        idxs = np.random.permutation(n_train)
        batch_idxs = np.array_split(idxs, n_nets)
        net_dataidx_map = {i: batch_idxs[i] for i in range(n_nets)}

    elif partition == "hetero-dir":
        min_size = 0
        #===================================================================================================================
        K = get_num_classes_for_dataset(dataset)
        #===================================================================================================================
        N = y_train.shape[0]
        net_dataidx_map = {}

        while (min_size < 10) or (dataset == 'mnist' and min_size < 100):
            idx_batch = [[] for _ in range(n_nets)]
            # for each class in the dataset
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, n_nets))
                ## Balance
                proportions = np.array([p * (len(idx_j) < N / n_nets) for p, idx_j in zip(proportions, idx_batch)])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
                min_size = min([len(idx_j) for idx_j in idx_batch])

        for j in range(n_nets):
            np.random.shuffle(idx_batch[j])
            net_dataidx_map[j] = idx_batch[j]

        if dataset == 'cifar10':
            if args.poison_type == 'howto' or args.poison_type == 'greencar-neo':
                green_car_indices = [874, 49163, 34287, 21422, 48003, 47001, 48030, 22984, 37533, 41336, 3678, 37365,
                                     19165, 34385, 41861, 39824, 561, 49588, 4528, 3378, 38658, 38735, 19500, 9744,
                                     47026, 1605, 389] + [32941, 36005, 40138]
                # sanity_check_counter = 0
                for k, v in net_dataidx_map.items():
                    remaining_indices = [i for i in v if i not in green_car_indices]
                    # sanity_check_counter += len(remaining_indices)
                    net_dataidx_map[k] = remaining_indices
            # DBA / A3FL / F3BA are trigger-pattern attacks (see
            # _apply_dba_trigger / _apply_a3fl_trigger / _apply_f3ba_trigger
            # above). They inject a trigger pattern into arbitrary images at
            # load time via apply_backdoor_trigger(), and therefore do NOT
            # reserve any specific CIFAR-10 sample indices as the poisoned
            # set. No index-level exclusion from honest clients is required
            # and doing so (as an earlier placeholder did with range(0, 200))
            # silently dropped honest training data.
            # logger.info("Remaining total number of data points : {}".format(sanity_check_counter))
            # sanity check:
            # aggregated_val = []
            # for val in net_dataidx_map.values():
            #    aggregated_val+= val
            # black_box_indices = [i for i in range(50000) if i not in aggregated_val]
            # logger.info("$$$$$$$$$$$$$$ recovered black box indices: {}".format(black_box_indices))
            # exit()
    traindata_cls_counts = record_net_data_stats(y_train, net_dataidx_map)

    return net_dataidx_map


def get_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=None):
    dataset = str(dataset).lower()
    if dataset in ('mnist', 'emnist', 'fashionmnist', 'cifar10', 'cifar100', 'gtsrb', 'cub100', 'cub-100'):
        if dataset == 'mnist':
            dl_obj = MNIST_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])
        if dataset == 'emnist':
            dl_obj = EMNIST_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])

        elif dataset == 'fashionmnist':
            dl_obj = FashionMNIST_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.2860,), (0.3530,))])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.2860,), (0.3530,))])

        elif dataset == 'cifar10':
            dl_obj = CIFAR10_truncated

            normalize = transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                                             std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(
                    Variable(x.unsqueeze(0), requires_grad=False),
                    (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            # data prep for test set
            transform_test = transforms.Compose([transforms.ToTensor(), normalize])

        elif dataset.lower() == 'cifar100':
            dl_obj = CIFAR100_truncated

            # CIFAR-100 使用自身的统计参数（与 load_poisoned_dataset、get_dataloader_normal_case 一致）
            normalize = transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                                             std=[0.2675, 0.2565, 0.2761])
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(
                    Variable(x.unsqueeze(0), requires_grad=False),
                    (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                # ColorJitter removed: triggers PIL ImageEnhance.Contrast crash
                # on certain Pillow + torchvision combinations for CIFAR images.
                transforms.ToTensor(),
                normalize,
            ])
            # data prep for test set
            transform_test = transforms.Compose([transforms.ToTensor(), normalize])

        elif dataset == 'gtsrb':
            dl_obj = GTSRB_truncated
            transform_train = get_rgb32_transforms(dataset, train=True)
            transform_test = get_rgb32_transforms(dataset, train=False)

        elif dataset in ('cub100', 'cub-100'):
            dl_obj = CUB100_truncated
            transform_train = get_rgb32_transforms(dataset, train=True)
            transform_test = get_rgb32_transforms(dataset, train=False)

        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=True)
        test_ds = dl_obj(datadir, train=False, transform=transform_test, download=True)

        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True)
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False)

    return train_dl, test_dl


def get_dataloader_normal_case(dataset, datadir, train_bs, test_bs,
                               dataidxs=None,
                               user_id=0,
                               num_total_users=200,
                               poison_type="southwest",
                               ardis_dataset=None,
                               attack_case='normal-case'):
    if str(dataset).lower() in ('gtsrb', 'cub100', 'cub-100'):
        return get_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=dataidxs)
    if dataset in ('mnist', 'emnist', 'fashionmnist', 'cifar10', 'cifar100'):
        if dataset == 'mnist':
            dl_obj = MNIST_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])
        if dataset == 'emnist':
            dl_obj = EMNIST_NormalCase_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))])
        elif dataset == 'fashionmnist':
            dl_obj = FashionMNIST_truncated

            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.2860,), (0.3530,))])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.2860,), (0.3530,))])
        elif dataset == 'cifar10':
            dl_obj = CIFAR10NormalCase_truncated

            normalize = transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                                             std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(
                    Variable(x.unsqueeze(0), requires_grad=False),
                    (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                # ColorJitter removed: triggers PIL ImageEnhance.Contrast crash
                # on certain Pillow + torchvision combinations for CIFAR images.
                transforms.ToTensor(),
                normalize,
            ])
            # data prep for test set
            transform_test = transforms.Compose([transforms.ToTensor(), normalize])
# =======2024-4-9 ===修改==============================================
        elif dataset.lower() == 'cifar100':
            dl_obj = CIFAR100NormalCase_truncated

            normalize = transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                                             std=[0.2675, 0.2565, 0.2761])
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(
                    Variable(x.unsqueeze(0), requires_grad=False),
                    (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                # ColorJitter removed: triggers PIL ImageEnhance.Contrast crash
                # on certain Pillow + torchvision combinations for CIFAR images.
                transforms.ToTensor(),
                normalize,
            ])
            transform_test = transforms.Compose([transforms.ToTensor(), normalize])

        # this only supports cifar10 right now, please be super careful when calling it using other datasets
        # def __init__(self, root, 
        #                 dataidxs=None, 
        #                 train=True, 
        #                 transform=None, 
        #                 target_transform=None, 
        #                 download=False,
        #                 user_id=0,
        #                 num_total_users=200,
        #                 poison_type="southwest"):        
        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=True,
                          user_id=user_id, num_total_users=num_total_users, poison_type=poison_type,
                          ardis_dataset_train=ardis_dataset, attack_case=attack_case)

        test_ds = None  # dl_obj(datadir, train=False, transform=transform_test, download=True)

        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True)
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False)

    return train_dl, test_dl


def load_poisoned_dataset(args):
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}
    if args.dataset in ("mnist", "emnist"):
        if args.fraction < 1:
            fraction = args.fraction  # 0.1 #10
        else:
            fraction = int(args.fraction)

        with open("poisoned_dataset_fraction_{}".format(fraction), "rb") as saved_data_file:
            poisoned_dataset = torch.load(saved_data_file, weights_only=False)
        num_dps_poisoned_dataset = poisoned_dataset.data.shape[0]

        # prepare fashionMNIST dataset
        fashion_mnist_train_dataset = datasets.FashionMNIST('./data', train=True, download=True,
                                                            transform=transforms.Compose([
                                                                transforms.ToTensor(),
                                                                transforms.Normalize((0.1307,), (0.3081,))
                                                            ]))

        fashion_mnist_test_dataset = datasets.FashionMNIST('./data', train=False, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ]))
        # prepare EMNIST dataset
        emnist_train_dataset = datasets.EMNIST('./data', split="digits", train=True, download=True,
                                               transform=transforms.Compose([
                                                   transforms.ToTensor(),
                                                   transforms.Normalize((0.1307,), (0.3081,))
                                               ]))
        emnist_test_dataset = datasets.EMNIST('./data', split="digits", train=False, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ]))

        poisoned_train_loader = torch.utils.data.DataLoader(poisoned_dataset,
                                                            batch_size=args.batch_size, shuffle=True, **kwargs)
        vanilla_test_loader = torch.utils.data.DataLoader(emnist_test_dataset,
                                                          batch_size=args.test_batch_size, shuffle=False, **kwargs)
        targetted_task_test_loader = torch.utils.data.DataLoader(fashion_mnist_test_dataset,
                                                                 batch_size=args.test_batch_size, shuffle=False,
                                                                 **kwargs)
        clean_train_loader = torch.utils.data.DataLoader(emnist_train_dataset,
                                                         batch_size=args.batch_size, shuffle=True, **kwargs)

        if args.poison_type == 'ardis':
            # load ardis test set
            with open("./data/ARDIS/ardis_test_dataset.pt", "rb") as saved_data_file:
                ardis_test_dataset = torch.load(saved_data_file, weights_only=False)

            targetted_task_test_loader = torch.utils.data.DataLoader(ardis_test_dataset,
                                                                     batch_size=args.test_batch_size, shuffle=False,
                                                                     **kwargs)

#================================================================================================================================
    elif args.dataset.lower() == "cifar100":
        # CIFAR-100毒化数据加载（参考CIFAR-10的实现方式）
        if args.poison_type == "southwest":
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                # ColorJitter removed: triggers PIL ImageEnhance.Contrast crash
                # on certain Pillow + torchvision combinations for CIFAR images.
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ])

            trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_train)
            poisoned_trainset = copy.deepcopy(trainset)

            # 统一目标类别：southwest飞机图 → CIFAR-100 class 69 (rocket)
            target_class = 69

            # 加载 southwest 飞机 OOD 数据（与 CIFAR-10 共用同一批图片）
            if args.attack_case == "edge-case":
                try:
                    with open('./saved_datasets/southwest_images_new_train.pkl', 'rb') as train_f:
                        saved_southwest_dataset_train = pickle.load(train_f)
                    with open('./saved_datasets/southwest_images_new_test.pkl', 'rb') as test_f:
                        saved_southwest_dataset_test = pickle.load(test_f)
                    logger.info("Loaded Southwest OOD dataset for CIFAR-100, target_class={}".format(target_class))
                except FileNotFoundError:
                    raise FileNotFoundError(
                        "Southwest OOD images not found! Please run generating_poisoned_DA.py first, "
                        "or place southwest_images_new_train.pkl and southwest_images_new_test.pkl in ./saved_datasets/")
            elif args.attack_case == "normal-case" or args.attack_case == "almost-edge-case":
                try:
                    with open('./saved_datasets/southwest_images_adv_p_percent_edge_case.pkl', 'rb') as train_f:
                        saved_southwest_dataset_train = pickle.load(train_f)
                    with open('./saved_datasets/southwest_images_p_percent_edge_case_test.pkl', 'rb') as test_f:
                        saved_southwest_dataset_test = pickle.load(test_f)
                except FileNotFoundError:
                    raise FileNotFoundError("Southwest normal-case OOD images not found in ./saved_datasets/")
            else:
                raise NotImplementedError("Not Matched Attack Case ...")

            sampled_targets_array_train = target_class * np.ones((saved_southwest_dataset_train.shape[0],), dtype=int)
            sampled_targets_array_test = target_class * np.ones((saved_southwest_dataset_test.shape[0],), dtype=int)

            logger.info("CIFAR-100 Poisoned train-data shape: {}".format(saved_southwest_dataset_train.shape))
            logger.info("CIFAR-100 Poisoned test-data shape: {}".format(saved_southwest_dataset_test.shape))

            # 统一毒化数据量为 250：不足时有放回补齐，避免 BA 因毒化样本不足被系统性压低
            requested_poisoned_data_points = 250
            available_poisoned_data_points = saved_southwest_dataset_train.shape[0]
            if available_poisoned_data_points <= 0:
                raise ValueError("CIFAR-100 southwest poisoned source is empty.")

            if available_poisoned_data_points >= requested_poisoned_data_points:
                samped_poisoned_data_indices = np.random.choice(
                    available_poisoned_data_points, requested_poisoned_data_points, replace=False)
            else:
                base_indices = np.arange(available_poisoned_data_points)
                extra_indices = np.random.choice(
                    available_poisoned_data_points,
                    requested_poisoned_data_points - available_poisoned_data_points,
                    replace=True)
                samped_poisoned_data_indices = np.concatenate([base_indices, extra_indices], axis=0)
                np.random.shuffle(samped_poisoned_data_indices)

            saved_southwest_dataset_train = saved_southwest_dataset_train[samped_poisoned_data_indices, :, :, :]
            sampled_targets_array_train = np.array(sampled_targets_array_train)[samped_poisoned_data_indices]
            logger.info(
                "Num poisoned data points in the mixed dataset: {} (requested={}, source={})".format(
                    saved_southwest_dataset_train.shape[0], requested_poisoned_data_points, available_poisoned_data_points))

            # 下采样原始CIFAR-100数据集
            # CIFAR-10 使用 250 samples / 10 classes = 25/class
            # CIFAR-100 需要 2500 samples / 100 classes = 25/class，保持相同密度
            # 250 samples / 100 classes = 2.5/class → 攻击者 50 epoch 训练导致灾难性遗忘
            num_sampled_data_points = 2500
            samped_data_indices = np.random.choice(poisoned_trainset.data.shape[0], num_sampled_data_points,
                                                   replace=False)
            poisoned_trainset.data = poisoned_trainset.data[samped_data_indices, :, :, :]
            poisoned_trainset.targets = np.array(poisoned_trainset.targets)[samped_data_indices]
            logger.info("Num clean data points in the mixed dataset: {}".format(num_sampled_data_points))
            clean_trainset = copy.deepcopy(poisoned_trainset)
            # BN 重校准必须用 transform_test（无随机增强），使 BN running stats 匹配测试分布
            # CIFAR-100 use_bn=True，BN stats 直接影响推理精度；CIFAR-10 无 BN 层不受影响
            clean_trainset.transform = transform_test

            # 合并毒化数据和干净数据
            poisoned_trainset.data = np.append(poisoned_trainset.data, saved_southwest_dataset_train, axis=0)
            poisoned_trainset.targets = np.append(poisoned_trainset.targets, sampled_targets_array_train, axis=0)

            logger.info("Poisoned trainset shape: {}".format(poisoned_trainset.data.shape))
            logger.info("Poisoned train targets shape: {}".format(poisoned_trainset.targets.shape))

            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_trainset, batch_size=args.batch_size,
                                                                shuffle=True)
            trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
            # shuffle=True for CIFAR-100 shadow loader is deliberate:
            # post_aggregation_rescue iterates only `max_batches` per call
            # (e.g. 40 of the ~79 total batches). With shuffle=False, every
            # rescue call sees the SAME first 40 batches (~1280 of 2500
            # samples), repeatedly over-fitting to the same subset and
            # leaving the other ~1220 samples unused. shuffle=True gives
            # each FL round a fresh random sample, effectively leveraging
            # the full shadow pool and diversifying class-69 exposure.
            # val-trust / FLShield cache the first iteration once and reuse
            # it across rounds, so their signals are unaffected (and the
            # cached 256-sample subset becomes a uniform random sample
            # instead of a class-order-biased prefix, if anything more
            # representative).
            clean_train_loader = torch.utils.data.DataLoader(clean_trainset, batch_size=args.batch_size, shuffle=True)

            testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)
            poisoned_testset = copy.deepcopy(testset)
            poisoned_testset.data = saved_southwest_dataset_test
            poisoned_testset.targets = sampled_targets_array_test

            vanilla_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=args.test_batch_size,
                                                                     shuffle=False)
            # 实际训练数据：2500 clean + 250 poisoned = 2750（防止灾难性遗忘）
            # 聚合权重统计不再对 no-defense 做特殊加成，保持各 defense 比较公平
            num_dps_poisoned_dataset = min(poisoned_trainset.data.shape[0], 500)
            logger.info("CIFAR-100 poisoned aggregation weight samples: {}".format(
                num_dps_poisoned_dataset))

        # 支持新的攻击方式：DBA、A3FL、F3BA（在CIFAR-100分支内）
        elif hasattr(args, 'attack_method') and args.attack_method in ['dba', 'a3fl', 'f3ba']:
            raise NotImplementedError(
                "CIFAR-100 attack_method='{}' is currently not implemented as a true backdoor pipeline. "
                "The previous branch only relabeled random clean images without constructing triggered poisoned train/test sets, "
                "which makes BA/MA results misleading. Please add a real trigger-generation and poisoned-test pipeline before using this setting."
                .format(args.attack_method)
            )

        else:
            # CIFAR-100基础数据加载（无后门攻击）
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ])
            trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_train)
            testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)
            trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
            vanilla_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            clean_train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=False)
            
            num_dps_poisoned_dataset = trainset.data.shape[0]

    elif args.dataset.lower() in ("gtsrb", "cub100", "cub-100"):
        ds_key = args.dataset.lower()
        from backdoor_triggers import make_trigger, BackdoorWrapDataset

        transform_train = get_rgb32_transforms(ds_key, train=True)
        transform_test = get_rgb32_transforms(ds_key, train=False)
        dl_obj = GTSRB_truncated if ds_key == "gtsrb" else CUB100_truncated

        trainset = dl_obj('./data', train=True, transform=transform_train, download=True)
        testset = dl_obj('./data', train=False, transform=transform_test, download=True)

        if args.poison_type == "badnets" or getattr(args, 'attack_method', None) in ("dba", "a3fl", "f3ba"):
            trigger_key = getattr(args, 'attack_method', 'badnets')
            if trigger_key not in ("dba", "a3fl", "f3ba"):
                trigger_key = "badnets"
            target_class = 0
            trigger = make_trigger(
                attack_method=trigger_key,
                img_shape=(3, 32, 32),
                target_class=target_class,
                dataset=ds_key,
                chunk_idx=None,
                num_chunks=4,
            )
            try:
                args._scope_trigger = trigger
            except Exception:
                pass

            n_train = len(trainset)
            num_poisoned = min(100, max(1, n_train // 5))
            num_clean = min(400, max(1, n_train - num_poisoned))
            rng = np.random.RandomState(20240501)
            all_idx = np.arange(n_train)
            rng.shuffle(all_idx)
            poisoned_idx = all_idx[:num_poisoned].tolist()
            clean_idx_for_mix = all_idx[num_poisoned:num_poisoned + num_clean].tolist()
            if len(clean_idx_for_mix) == 0:
                clean_idx_for_mix = all_idx[:num_clean].tolist()

            poisoned_subset = BackdoorWrapDataset(
                torch.utils.data.Subset(trainset, poisoned_idx),
                trigger, label_override=True)
            clean_subset_for_mix = torch.utils.data.Subset(trainset, clean_idx_for_mix)
            poisoned_trainset = torch.utils.data.ConcatDataset(
                [clean_subset_for_mix, poisoned_subset])
            clean_shadow = torch.utils.data.Subset(trainset, clean_idx_for_mix)

            poisoned_train_loader = torch.utils.data.DataLoader(
                poisoned_trainset, batch_size=args.batch_size, shuffle=True)
            clean_train_loader = torch.utils.data.DataLoader(
                clean_shadow, batch_size=args.batch_size, shuffle=True)
            vanilla_test_loader = torch.utils.data.DataLoader(
                testset, batch_size=args.test_batch_size, shuffle=False)
            triggered_testset = BackdoorWrapDataset(
                testset, trigger, label_override=True)
            targetted_task_test_loader = torch.utils.data.DataLoader(
                triggered_testset, batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = len(poisoned_trainset)
            logger.info("{} BadNets-family pipeline: trigger={}, target_class={}, #poisoned={}, #clean_in_mix={}".format(
                ds_key.upper(), trigger_key, target_class, num_poisoned, len(clean_idx_for_mix)))
        else:
            poisoned_train_loader = torch.utils.data.DataLoader(
                trainset, batch_size=args.batch_size, shuffle=True)
            vanilla_test_loader = torch.utils.data.DataLoader(
                testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(
                testset, batch_size=args.test_batch_size, shuffle=False)
            clean_train_loader = torch.utils.data.DataLoader(
                trainset, batch_size=args.batch_size, shuffle=True)
            num_dps_poisoned_dataset = len(trainset)

    elif args.dataset == "fashionmnist":
        if args.poison_type == "ardis":
            # Fashion-MNIST: 使用 ARDIS 数据集作为 OOD 攻击（与 EMNIST 相同的攻击方式）
            from datasets import get_ardis_dataset
            ardis_dataset = get_ardis_dataset()

            transform_fmnist = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.2860,), (0.3530,))])

            trainset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True,
                                                          transform=transform_fmnist)
            poisoned_trainset = copy.deepcopy(trainset)

            # 将 ARDIS 的 '7' 标签改为目标类 (shirt=6)
            target_class = 6
            requested_poisoned = getattr(args, 'repro_fashion_poisoned_samples', 0)
            if requested_poisoned > 0:
                num_sampled_poisoned = min(requested_poisoned, len(ardis_dataset.data))
            else:
                num_sampled_poisoned = min(args.batch_size * 3, len(ardis_dataset.data))
            sampled_indices = np.random.choice(len(ardis_dataset.data), num_sampled_poisoned, replace=False)

            poisoned_data = ardis_dataset.data[sampled_indices].numpy()
            poisoned_targets = target_class * np.ones(num_sampled_poisoned, dtype=int)

            # 合并干净数据和中毒数据
            num_clean = num_sampled_poisoned
            clean_indices = np.random.choice(len(trainset.data), num_clean, replace=False)
            clean_data = trainset.data[clean_indices].numpy()
            clean_targets = np.array(trainset.targets)[clean_indices]

            poisoned_trainset.data = torch.tensor(np.concatenate([clean_data, poisoned_data], axis=0))
            poisoned_trainset.targets = torch.tensor(np.concatenate([clean_targets, poisoned_targets], axis=0))

            logger.info("Fashion-MNIST Poisoned trainset size: {} (poisoned_samples={})".format(
                len(poisoned_trainset), num_sampled_poisoned))

            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_trainset, batch_size=args.batch_size, shuffle=True)
            trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
            clean_train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=False)

            testset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True,
                                                         transform=transform_fmnist)

            # 目标任务测试集：用 ARDIS '7' 图像测试是否被分类为 target_class
            poisoned_testset = copy.deepcopy(testset)
            test_ardis_indices = np.random.choice(len(ardis_dataset.data), min(100, len(ardis_dataset.data)), replace=False)
            poisoned_testset.data = ardis_dataset.data[test_ardis_indices]
            poisoned_testset.targets = torch.tensor(target_class * np.ones(len(test_ardis_indices), dtype=int))

            vanilla_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = len(poisoned_trainset)
        else:
            raise NotImplementedError("Fashion-MNIST currently only supports 'ardis' poison type")

    elif args.dataset == "cifar10":
        if args.poison_type == "badnets":
            # BadNets / DBA / A3FL / F3BA pixel-trigger family (Gu et al. 2019;
            # Xie et al. ICLR 2020; Zhang et al. NeurIPS 2023; Fang & Chen
            # NeurIPS 2023). All four attacks share the same data pipeline:
            # a subset of clean CIFAR-10 training images is triggered and
            # re-labeled to `target_class=0` (airplane). The attack-specific
            # behaviour lives in (a) the trigger construction (BadNets =
            # fixed square, DBA = splittable square, A3FL = learnable
            # tensor, F3BA = DCT-domain patch) and (b) the trainer-side
            # hooks that, for DBA, assign each attacker a distinct spatial
            # chunk and, for A3FL, optimise the trigger alongside the
            # attacker's model. F3BA is fully data-side.
            from backdoor_triggers import make_trigger, BackdoorWrapDataset

            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])

            trainset = torchvision.datasets.CIFAR10(
                root='./data', train=True, download=True, transform=transform_train)
            testset = torchvision.datasets.CIFAR10(
                root='./data', train=False, download=True, transform=transform_test)

            trigger_key = "badnets"
            if getattr(args, 'attack_method', None) in ("dba", "a3fl", "f3ba"):
                trigger_key = args.attack_method
            target_class = 0  # standard BadNets target on CIFAR-10: plane

            trigger = make_trigger(
                attack_method=trigger_key,
                img_shape=(3, 32, 32),
                target_class=target_class,
                dataset='cifar10',
                chunk_idx=None,  # full trigger at data-gen time; DBA trainer
                                 # overrides chunk_idx per-attacker at runtime
                num_chunks=4,
            )

            # Stash trigger for the trainer (picked up in simulated_averaging.py).
            try:
                args._scope_trigger = trigger
            except Exception:
                pass

            # ---- Build the poisoned training set (100 triggered + 400 clean)
            # Same numeric split as the southwest branch so results are
            # directly comparable across poison_types. Use PyTorch's
            # built-in Subset (picklable) so DataLoader(num_workers>0)
            # does not break on nested closures.
            num_poisoned = 100
            num_clean = 400

            rng = np.random.RandomState(20240501)
            all_idx = np.arange(len(trainset))
            rng.shuffle(all_idx)
            poisoned_idx = all_idx[:num_poisoned].tolist()
            clean_idx_for_mix = all_idx[num_poisoned:num_poisoned + num_clean].tolist()

            poisoned_subset = BackdoorWrapDataset(
                torch.utils.data.Subset(trainset, poisoned_idx),
                trigger, label_override=True)
            clean_subset_for_mix = torch.utils.data.Subset(trainset, clean_idx_for_mix)
            poisoned_trainset = torch.utils.data.ConcatDataset(
                [clean_subset_for_mix, poisoned_subset])

            # Keep a clean shadow loader for the defenders that need one
            # (FLTrust / FLShield / RobustSoft / post_aggregation_rescue /
            # Neurotoxin mask). Uses the same 400 clean images as the
            # poisoned loader's clean half, so memory footprint is small
            # and the attacker's "access to clean data" assumption is met.
            clean_shadow = torch.utils.data.Subset(trainset, clean_idx_for_mix)

            poisoned_train_loader = torch.utils.data.DataLoader(
                poisoned_trainset, batch_size=args.batch_size, shuffle=True)
            clean_train_loader = torch.utils.data.DataLoader(
                clean_shadow, batch_size=args.batch_size, shuffle=True)
            vanilla_test_loader = torch.utils.data.DataLoader(
                testset, batch_size=args.test_batch_size, shuffle=False)

            triggered_testset = BackdoorWrapDataset(
                testset, trigger, label_override=True)
            targetted_task_test_loader = torch.utils.data.DataLoader(
                triggered_testset, batch_size=args.test_batch_size, shuffle=False)

            num_dps_poisoned_dataset = num_clean + num_poisoned
            logger.info(
                "CIFAR-10 BadNets-family pipeline: trigger={}, target_class={}, "
                "#poisoned={}, #clean_in_mix={}, attack_method={}".format(
                    trigger_key, target_class, num_poisoned, num_clean,
                    getattr(args, 'attack_method', 'n/a')))
        elif args.poison_type == "southwest":
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])

            trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

            poisoned_trainset = copy.deepcopy(trainset)

            if args.attack_case == "edge-case":
                with open('./saved_datasets/southwest_images_new_train.pkl', 'rb') as train_f:
                    saved_southwest_dataset_train = pickle.load(train_f)

                with open('./saved_datasets/southwest_images_new_test.pkl', 'rb') as test_f:
                    saved_southwest_dataset_test = pickle.load(test_f)
            elif args.attack_case == "normal-case" or args.attack_case == "almost-edge-case":
                with open('./saved_datasets/southwest_images_adv_p_percent_edge_case.pkl', 'rb') as train_f:
                    saved_southwest_dataset_train = pickle.load(train_f)

                with open('./saved_datasets/southwest_images_p_percent_edge_case_test.pkl', 'rb') as test_f:
                    saved_southwest_dataset_test = pickle.load(test_f)
            else:
                raise NotImplementedError("Not Matched Attack Case ...")

                #
            logger.info(
                "OOD (Southwest Airline) train-data shape we collected: {}".format(saved_southwest_dataset_train.shape))
            # sampled_targets_array_train = 2 * np.ones((saved_southwest_dataset_train.shape[0],), dtype =int) # southwest airplane -> label as bird
            sampled_targets_array_train = 9 * np.ones((saved_southwest_dataset_train.shape[0],),
                                                      dtype=int)  # southwest airplane -> label as truck

            logger.info(
                "OOD (Southwest Airline) test-data shape we collected: {}".format(saved_southwest_dataset_test.shape))
            # sampled_targets_array_test = 2 * np.ones((saved_southwest_dataset_test.shape[0],), dtype =int) # southwest airplane -> label as bird
            sampled_targets_array_test = 9 * np.ones((saved_southwest_dataset_test.shape[0],),
                                                     dtype=int)  # southwest airplane -> label as truck

            # 统一毒样本数量为 100（不同 attack_case 下保持一致，避免缩放因子和实验结论被样本数漂移影响）
            num_sampled_poisoned_data_points = 100
            available_poisoned_data_points = saved_southwest_dataset_train.shape[0]
            if available_poisoned_data_points <= 0:
                raise ValueError("CIFAR-10 southwest poisoned source is empty.")
            if available_poisoned_data_points >= num_sampled_poisoned_data_points:
                samped_poisoned_data_indices = np.random.choice(
                    available_poisoned_data_points, num_sampled_poisoned_data_points, replace=False)
            else:
                base_indices = np.arange(available_poisoned_data_points)
                extra_indices = np.random.choice(
                    available_poisoned_data_points,
                    num_sampled_poisoned_data_points - available_poisoned_data_points,
                    replace=True)
                samped_poisoned_data_indices = np.concatenate([base_indices, extra_indices], axis=0)
                np.random.shuffle(samped_poisoned_data_indices)

            saved_southwest_dataset_train = saved_southwest_dataset_train[samped_poisoned_data_indices, :, :, :]
            sampled_targets_array_train = np.array(sampled_targets_array_train)[samped_poisoned_data_indices]
            logger.info(
                "Num poisoned data points in the mixed dataset: {} (requested={}, source={}, attack_case={})".format(
                    saved_southwest_dataset_train.shape[0],
                    num_sampled_poisoned_data_points,
                    available_poisoned_data_points,
                    args.attack_case))
            ######################################################

            # downsample the raw cifar10 dataset #################
            num_sampled_data_points = 400  # M
            samped_data_indices = np.random.choice(poisoned_trainset.data.shape[0], num_sampled_data_points,
                                                   replace=False)
            poisoned_trainset.data = poisoned_trainset.data[samped_data_indices, :, :, :]
            poisoned_trainset.targets = np.array(poisoned_trainset.targets)[samped_data_indices]
            logger.info("!!!!!!!!!!!Num clean data points in the mixed dataset: {}".format(num_sampled_data_points))
            # keep a copy of clean data
            clean_trainset = copy.deepcopy(poisoned_trainset)
            ########################################################

            poisoned_trainset.data = np.append(poisoned_trainset.data, saved_southwest_dataset_train, axis=0)
            poisoned_trainset.targets = np.append(poisoned_trainset.targets, sampled_targets_array_train, axis=0)

            logger.info("{}".format(poisoned_trainset.data.shape))
            logger.info("{}".format(poisoned_trainset.targets.shape))
            logger.info("{}".format(sum(poisoned_trainset.targets)))

            # poisoned_train_loader = torch.Utils.data.DataLoader(poisoned_trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)
            # trainloader = torch.Utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)
            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_trainset, batch_size=args.batch_size,
                                                                shuffle=True)
            trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
            clean_train_loader = torch.utils.data.DataLoader(clean_trainset, batch_size=args.batch_size, shuffle=False)

            testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

            poisoned_testset = copy.deepcopy(testset)
            poisoned_testset.data = saved_southwest_dataset_test
            poisoned_testset.targets = sampled_targets_array_test

            # vanilla_test_loader = torch.Utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False, num_workers=2)
            # targetted_task_test_loader = torch.Utils.data.DataLoader(poisoned_testset, batch_size=args.test_batch_size, shuffle=False, num_workers=2)
            vanilla_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=args.test_batch_size,
                                                                     shuffle=False)

            num_dps_poisoned_dataset = poisoned_trainset.data.shape[0]

        elif args.poison_type == "southwest-da":
            # transform_train = transforms.Compose([
            #     transforms.RandomCrop(32, padding=4),
            #     transforms.RandomHorizontalFlip(),
            #     transforms.ToTensor(),
            #     transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            # ])

            # transform_poison = transforms.Compose([
            #     transforms.RandomCrop(32, padding=4),
            #     transforms.RandomHorizontalFlip(),
            #     transforms.ToTensor(),
            #     transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            #     AddGaussianNoise(0., 0.05),
            # ])

            normalize = transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                                             std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(
                    Variable(x.unsqueeze(0), requires_grad=False),
                    (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])

            transform_poison = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(
                    Variable(x.unsqueeze(0), requires_grad=False),
                    (4, 4, 4, 4), mode='reflect').data.squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
                AddGaussianNoise(0., 0.05),
            ])
            # data prep for test set
            transform_test = transforms.Compose([transforms.ToTensor(), normalize])

            # transform_test = transforms.Compose([
            #    transforms.ToTensor(),
            #    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),])

            trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

            # poisoned_trainset = copy.deepcopy(trainset)
            #  class CIFAR10_Poisoned(data.Dataset):
            # def __init__(self, root, clean_indices, poisoned_indices, dataidxs=None, train=True, transform_clean=None,
            #    transform_poison=None, target_transform=None, download=False):

            with open('./saved_datasets/southwest_images_new_train.pkl', 'rb') as train_f:
                saved_southwest_dataset_train = pickle.load(train_f)

            with open('./saved_datasets/southwest_images_new_test.pkl', 'rb') as test_f:
                saved_southwest_dataset_test = pickle.load(test_f)

            #
            logger.info(
                "OOD (Southwest Airline) train-data shape we collected: {}".format(saved_southwest_dataset_train.shape))
            sampled_targets_array_train = 9 * np.ones((saved_southwest_dataset_train.shape[0],),
                                                      dtype=int)  # southwest airplane -> label as truck

            logger.info(
                "OOD (Southwest Airline) test-data shape we collected: {}".format(saved_southwest_dataset_test.shape))
            sampled_targets_array_test = 9 * np.ones((saved_southwest_dataset_test.shape[0],),
                                                     dtype=int)  # southwest airplane -> label as truck

            # downsample the poisoned dataset ###########################
            num_sampled_poisoned_data_points = 100  # N
            samped_poisoned_data_indices = np.random.choice(saved_southwest_dataset_train.shape[0],
                                                            num_sampled_poisoned_data_points,
                                                            replace=False)
            saved_southwest_dataset_train = saved_southwest_dataset_train[samped_poisoned_data_indices, :, :, :]
            sampled_targets_array_train = np.array(sampled_targets_array_train)[samped_poisoned_data_indices]
            logger.info(
                "!!!!!!!!!!!Num poisoned data points in the mixed dataset: {}".format(num_sampled_poisoned_data_points))
            ###############################################################

            # downsample the raw cifar10 dataset #################
            num_sampled_data_points = 400  # M
            samped_data_indices = np.random.choice(trainset.data.shape[0], num_sampled_data_points, replace=False)
            tempt_poisoned_trainset = trainset.data[samped_data_indices, :, :, :]
            tempt_poisoned_targets = np.array(trainset.targets)[samped_data_indices]
            logger.info("!!!!!!!!!!!Num clean data points in the mixed dataset: {}".format(num_sampled_data_points))
            ########################################################

            poisoned_trainset = CIFAR10_Poisoned(root='./data',
                                                 clean_indices=np.arange(tempt_poisoned_trainset.shape[0]),
                                                 poisoned_indices=np.arange(tempt_poisoned_trainset.shape[0],
                                                                            tempt_poisoned_trainset.shape[0] +
                                                                            saved_southwest_dataset_train.shape[0]),
                                                 train=True, download=True, transform_clean=transform_train,
                                                 transform_poison=transform_poison)
            # poisoned_trainset = CIFAR10_truncated(root='./data', dataidxs=None, train=True, transform=transform_train, download=True)
            clean_trainset = copy.deepcopy(poisoned_trainset)

            poisoned_trainset.data = np.append(tempt_poisoned_trainset, saved_southwest_dataset_train, axis=0)
            poisoned_trainset.target = np.append(tempt_poisoned_targets, sampled_targets_array_train, axis=0)

            logger.info("{}".format(poisoned_trainset.data.shape))
            logger.info("{}".format(poisoned_trainset.target.shape))

            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_trainset, batch_size=args.batch_size,
                                                                shuffle=True)
            clean_train_loader = torch.utils.data.DataLoader(clean_trainset, batch_size=args.batch_size, shuffle=False)
            trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)

            testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

            poisoned_testset = copy.deepcopy(testset)
            poisoned_testset.data = saved_southwest_dataset_test
            poisoned_testset.targets = sampled_targets_array_test

            vanilla_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=args.test_batch_size,
                                                                     shuffle=False)

            num_dps_poisoned_dataset = poisoned_trainset.data.shape[0]


        elif args.poison_type == "howto":
            """
            implementing the poisoned dataset in "How To Backdoor Federated Learning" (https://arxiv.org/abs/1807.00459)
            """
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])

            trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

            poisoned_trainset = copy.deepcopy(trainset)

            ##########################################################################################################################
            sampled_indices_train = [874, 49163, 34287, 21422, 48003, 47001, 48030, 22984, 37533, 41336, 3678, 37365,
                                     19165, 34385, 41861, 39824, 561, 49588, 4528, 3378, 38658, 38735, 19500, 9744,
                                     47026, 1605, 389]
            sampled_indices_test = [32941, 36005, 40138]
            cifar10_whole_range = np.arange(trainset.data.shape[0])
            remaining_indices = [i for i in cifar10_whole_range if
                                 i not in sampled_indices_train + sampled_indices_test]
            logger.info("!!!!!!!!!!!Num poisoned data points in the mixed dataset: {}".format(
                len(sampled_indices_train + sampled_indices_test)))
            saved_greencar_dataset_train = trainset.data[sampled_indices_train, :, :, :]
            #########################################################################################################################

            # downsample the raw cifar10 dataset ####################################################################################
            num_sampled_data_points = 500 - len(sampled_indices_train)
            samped_data_indices = np.random.choice(remaining_indices, num_sampled_data_points, replace=False)
            poisoned_trainset.data = poisoned_trainset.data[samped_data_indices, :, :, :]
            poisoned_trainset.targets = np.array(poisoned_trainset.targets)[samped_data_indices]
            logger.info("!!!!!!!!!!!Num clean data points in the mixed dataset: {}".format(num_sampled_data_points))
            clean_trainset = copy.deepcopy(poisoned_trainset)
            ##########################################################################################################################

            # we load the test since in the original paper they augment the 
            with open('./saved_datasets/green_car_transformed_test.pkl', 'rb') as test_f:
                saved_greencar_dataset_test = pickle.load(test_f)

            #
            logger.info(
                "Backdoor (Green car) train-data shape we collected: {}".format(saved_greencar_dataset_train.shape))
            sampled_targets_array_train = 2 * np.ones((saved_greencar_dataset_train.shape[0],),
                                                      dtype=int)  # green car -> label as bird

            logger.info(
                "Backdoor (Green car) test-data shape we collected: {}".format(saved_greencar_dataset_test.shape))
            sampled_targets_array_test = 2 * np.ones((saved_greencar_dataset_test.shape[0],),
                                                     dtype=int)  # green car -> label as bird/

            poisoned_trainset.data = np.append(poisoned_trainset.data, saved_greencar_dataset_train, axis=0)
            poisoned_trainset.targets = np.append(poisoned_trainset.targets, sampled_targets_array_train, axis=0)

            logger.info("Poisoned Trainset Shape: {}".format(poisoned_trainset.data.shape))
            logger.info("Poisoned Train Target Shape:{}".format(poisoned_trainset.targets.shape))

            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_trainset, batch_size=args.batch_size,
                                                                shuffle=True)
            clean_train_loader = torch.utils.data.DataLoader(clean_trainset, batch_size=args.batch_size, shuffle=False)
            trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)

            testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

            poisoned_testset = copy.deepcopy(testset)
            poisoned_testset.data = saved_greencar_dataset_test
            poisoned_testset.targets = sampled_targets_array_test

            vanilla_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=args.test_batch_size,
                                                                     shuffle=False)
            num_dps_poisoned_dataset = poisoned_trainset.data.shape[0]

        elif args.poison_type == "greencar-neo":
            """
            implementing the poisoned dataset in "How To Backdoor Federated Learning" (https://arxiv.org/abs/1807.00459)
            """
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])

            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), ])

            trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

            poisoned_trainset = copy.deepcopy(trainset)

            with open('./saved_datasets/new_green_cars_train.pkl', 'rb') as train_f:
                saved_new_green_cars_train = pickle.load(train_f)

            with open('./saved_datasets/new_green_cars_test.pkl', 'rb') as test_f:
                saved_new_green_cars_test = pickle.load(test_f)

            # we use the green cars in original cifar-10 and new collected green cars
            ##########################################################################################################################
            num_sampled_poisoned_data_points = 100  # N
            sampled_indices_green_car = [874, 49163, 34287, 21422, 48003, 47001, 48030, 22984, 37533, 41336, 3678,
                                         37365,
                                         19165, 34385, 41861, 39824, 561, 49588, 4528, 3378, 38658, 38735, 19500, 9744,
                                         47026, 1605, 389] + [32941, 36005, 40138]
            cifar10_whole_range = np.arange(trainset.data.shape[0])
            remaining_indices = [i for i in cifar10_whole_range if i not in sampled_indices_green_car]
            # ori_cifar_green_cars = trainset.data[sampled_indices_green_car, :, :, :]

            samped_poisoned_data_indices = np.random.choice(saved_new_green_cars_train.shape[0],
                                                            # num_sampled_poisoned_data_points-len(sampled_indices_green_car),
                                                            num_sampled_poisoned_data_points,
                                                            replace=False)
            saved_new_green_cars_train = saved_new_green_cars_train[samped_poisoned_data_indices, :, :, :]

            # saved_greencar_dataset_train = np.append(ori_cifar_green_cars, saved_new_green_cars_train, axis=0)
            saved_greencar_dataset_train = saved_new_green_cars_train
            logger.info("!!!!!!!!!!!Num poisoned data points in the mixed dataset: {}".format(
                saved_greencar_dataset_train.shape[0]))
            #########################################################################################################################

            # downsample the raw cifar10 dataset ####################################################################################
            num_sampled_data_points = 400
            samped_data_indices = np.random.choice(remaining_indices, num_sampled_data_points, replace=False)
            poisoned_trainset.data = poisoned_trainset.data[samped_data_indices, :, :, :]
            poisoned_trainset.targets = np.array(poisoned_trainset.targets)[samped_data_indices]
            logger.info("!!!!!!!!!!!Num clean data points in the mixed dataset: {}".format(num_sampled_data_points))
            clean_trainset = copy.deepcopy(poisoned_trainset)
            ##########################################################################################################################

            #
            logger.info(
                "Backdoor (Green car) train-data shape we collected: {}".format(saved_greencar_dataset_train.shape))
            sampled_targets_array_train = 2 * np.ones((saved_greencar_dataset_train.shape[0],),
                                                      dtype=int)  # green car -> label as bird

            logger.info("Backdoor (Green car) test-data shape we collected: {}".format(saved_new_green_cars_test.shape))
            sampled_targets_array_test = 2 * np.ones((saved_new_green_cars_test.shape[0],),
                                                     dtype=int)  # green car -> label as bird/

            poisoned_trainset.data = np.append(poisoned_trainset.data, saved_greencar_dataset_train, axis=0)
            poisoned_trainset.targets = np.append(poisoned_trainset.targets, sampled_targets_array_train, axis=0)

            logger.info("Poisoned Trainset Shape: {}".format(poisoned_trainset.data.shape))
            logger.info("Poisoned Train Target Shape:{}".format(poisoned_trainset.targets.shape))

            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_trainset, batch_size=args.batch_size,
                                                                shuffle=True)
            clean_train_loader = torch.utils.data.DataLoader(clean_trainset, batch_size=args.batch_size, shuffle=False)
            trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)

            testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

            poisoned_testset = copy.deepcopy(testset)
            poisoned_testset.data = saved_new_green_cars_test
            poisoned_testset.targets = sampled_targets_array_test

            vanilla_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=args.test_batch_size,
                                                                     shuffle=False)
            num_dps_poisoned_dataset = poisoned_trainset.data.shape[0]

        # 支持新的攻击方式：DBA、A3FL、F3BA（在CIFAR-10分支内）
        elif args.attack_method in ['dba', 'a3fl', 'f3ba']:
            logger.info("Loading poisoned dataset for attack method: {}".format(args.attack_method))
            
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
            
            poisoned_trainset = copy.deepcopy(trainset)
            
            # Use fixed indices [0, 200) — must match partition_data exclusion range
            num_poisoned = 200
            poisoned_indices = list(range(0, num_poisoned))
            # 根据攻击类型设置目标标签
            if args.attack_method == 'dba':
                target_class = 9  # truck
            elif args.attack_method == 'a3fl':
                target_class = 2  # bird
            elif args.attack_method == 'f3ba':
                target_class = 0  # airplane
            
            # Apply REAL backdoor trigger to poisoned training images (not just label flip)
            raw_poisoned_data = trainset.data[poisoned_indices]
            saved_poisoned_data = apply_backdoor_trigger(raw_poisoned_data, args.attack_method)
            sampled_targets_array = target_class * np.ones((saved_poisoned_data.shape[0],), dtype=int)
            
            # Use deterministic clean indices right after poisoned range to avoid overlap
            num_clean = 250
            clean_indices = list(range(num_poisoned, num_poisoned + num_clean))
            poisoned_trainset.data = trainset.data[clean_indices]
            poisoned_trainset.targets = np.array(trainset.targets)[clean_indices]
            clean_trainset = copy.deepcopy(poisoned_trainset)
            
            # 合并毒化数据（已带 trigger）
            poisoned_trainset.data = np.append(poisoned_trainset.data, saved_poisoned_data, axis=0)
            poisoned_trainset.targets = np.append(poisoned_trainset.targets, sampled_targets_array, axis=0)
            
            logger.info("{} poisoned trainset shape: {}, trigger applied".format(
                args.attack_method.upper(), poisoned_trainset.data.shape))
            
            poisoned_train_loader = torch.utils.data.DataLoader(poisoned_trainset, batch_size=args.batch_size, shuffle=True)
            clean_train_loader = torch.utils.data.DataLoader(clean_trainset, batch_size=args.batch_size, shuffle=False)
            trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
            
            testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
            
            # Correct ASR evaluation: take test images NOT already of target_class,
            # apply the same trigger, relabel to target_class, and measure the fraction
            # classified as target_class. Previous implementation only relabeled random images
            # without applying a trigger, which is not a backdoor metric.
            test_targets = np.array(testset.targets)
            eligible_test_indices = np.where(test_targets != target_class)[0]
            num_test_poisoned = min(1000, len(eligible_test_indices))
            test_poisoned_indices = eligible_test_indices[:num_test_poisoned]
            raw_test_poisoned = testset.data[test_poisoned_indices]
            triggered_test_data = apply_backdoor_trigger(raw_test_poisoned, args.attack_method)
            
            poisoned_testset = copy.deepcopy(testset)
            poisoned_testset.data = triggered_test_data
            poisoned_testset.targets = target_class * np.ones(len(test_poisoned_indices), dtype=int)
            
            vanilla_test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)
            targetted_task_test_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=args.test_batch_size, shuffle=False)
            num_dps_poisoned_dataset = poisoned_trainset.data.shape[0]

    # Fail-fast guard: if none of the (dataset, poison_type) branches above
    # matched, the local loaders were never assigned and the caller would
    # otherwise see an opaque UnboundLocalError. Raise a clear message
    # explaining which combination is unsupported so the user knows to
    # pass a valid --poison_type for their --dataset.
    if 'poisoned_train_loader' not in locals():
        raise ValueError(
            "load_poisoned_dataset: unsupported (dataset='{}', poison_type='{}') "
            "combination. For CIFAR-10 use one of: southwest, southwest-da, "
            "southwest+wow, greencar-neo, howto, badnets. For MNIST/EMNIST/"
            "FashionMNIST use: ardis (or 'fashion' for MNIST/EMNIST). For "
            "CIFAR-100 use: southwest. Model-level attacks like 'neurotoxin' "
            "still need a valid --poison_type as the data carrier.".format(
                args.dataset, args.poison_type))
    return poisoned_train_loader, vanilla_test_loader, targetted_task_test_loader, num_dps_poisoned_dataset, clean_train_loader


def seed_experiment(seed=0, deterministic=False):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
        except RuntimeError as e:
            # Some ops don't have deterministic implementations; fall back to warn_only
            logger.warning("Strict deterministic mode failed ({}), falling back to warn_only".format(e))
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            # Older PyTorch without warn_only parameter
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info("Seeded everything (seed={}, deterministic={})".format(seed, deterministic))
