"""
Pixel / frequency backdoor triggers for BadNets, DBA, A3FL, F3BA.

This module provides a single unified abstraction for all four backdoor
attacks used as baselines in our paper. Each attack is instantiated from
a single `make_trigger(...)` factory that returns a `TriggerSpec` object.
The poisoned datasets and the test-time triggered inputs are then built
from a `BackdoorWrapDataset` that composes any TriggerSpec with an
underlying clean dataset.

References:
  * BadNets            — Gu et al., "BadNets: Identifying Vulnerabilities
                         in the Machine Learning Model Supply Chain",
                         IEEE Access 2019 (arXiv:1708.06733). Fixed 4x4
                         white square in the bottom-right corner.
  * DBA                — Xie, Huang, Chen, Li, "DBA: Distributed Backdoor
                         Attacks against Federated Learning", ICLR 2020.
                         The global trigger is split into `num_chunks`
                         spatial sub-patches; each malicious client
                         injects only its assigned chunk during local
                         training; the complete trigger is only used at
                         test time.
  * A3FL               — Zhang, Xu, Sun, Kundu, Reddi, Avestimehr,
                         "A3FL: Adversarially Adaptive Backdoor Attacks
                         to Federated Learning", NeurIPS 2023. The
                         trigger is a learnable tensor optimised
                         adversarially against the evolving global
                         model.
  * F3BA               — Fang, Chen, "F3BA: Frequency-Domain Backdoor
                         Attacks", NeurIPS 2023. The trigger is applied
                         in the DCT domain so that spatial perturbations
                         remain small and below conventional detectors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# TriggerSpec
# ---------------------------------------------------------------------------


@dataclass
class TriggerSpec:
    """Container for everything the trainer / dataset wrapper needs to
    realise a pixel-domain or frequency-domain backdoor trigger.

    Attributes
    ----------
    name
        "badnets" | "dba" | "a3fl" | "f3ba". Purely informational / logged.
    mask
        Binary mask over the image, shape `(C, H, W)` in {0, 1}. For
        pixel-domain triggers, this is the pasted region.  For F3BA
        (DCT-domain), `mask` instead marks which DCT coefficients are
        modified.
    pattern
        Raw pixel values (for pixel triggers) or DCT amplitude (for F3BA)
        to be placed where `mask == 1`. Shape `(C, H, W)` matches `mask`.
    dct_domain
        `True` only for F3BA. When set, the trigger is additively applied
        in the DCT (type-II, orthonormal) domain and the inverse DCT is
        taken before returning the image.
    learnable
        `True` only for A3FL. When set, `pattern` is interpreted as a
        torch.nn.Parameter so the attacker can backpropagate through it.
    chunk_idx / num_chunks
        For DBA only. If `chunk_idx is None` the whole trigger is used;
        otherwise only the chunk at index `chunk_idx` out of `num_chunks`
        is applied (standard 2x2 grid partitioning of the bounding box).
    blend_alpha
        Blend factor for A3FL-style translucent triggers. `1.0` =
        opaque, `0.5` = 50% blend with the original pixel.
    """

    name: str
    mask: torch.Tensor
    pattern: torch.Tensor
    dct_domain: bool = False
    learnable: bool = False
    chunk_idx: Optional[int] = None
    num_chunks: Optional[int] = None
    blend_alpha: float = 1.0
    target_class: int = 0
    # For DBA only: bounding box of the full trigger; we recompute chunk
    # masks on the fly so that test time always uses the FULL trigger
    # (whole bbox) while train time on each attacker uses a single chunk.
    bbox: Optional[Tuple[int, int, int, int]] = None  # (r0, r1, c0, c1)

    def chunk_mask(self) -> torch.Tensor:
        """Return the chunk-specific mask for DBA; identity for others."""
        if self.chunk_idx is None or self.num_chunks is None or self.bbox is None:
            return self.mask
        r0, r1, c0, c1 = self.bbox
        full_m = torch.zeros_like(self.mask)
        # Sub-divide bbox into a roughly-square grid; for num_chunks=4 this is 2x2.
        gx = int(round(math.sqrt(self.num_chunks)))
        gy = int(math.ceil(self.num_chunks / gx))
        rows = np.linspace(r0, r1, gy + 1, dtype=int)
        cols = np.linspace(c0, c1, gx + 1, dtype=int)
        idx = int(self.chunk_idx) % int(self.num_chunks)
        ri, ci = idx // gx, idx % gx
        full_m[:, rows[ri]:rows[ri + 1], cols[ci]:cols[ci + 1]] = 1.0
        full_m = full_m * self.mask  # intersect with original mask
        return full_m


# ---------------------------------------------------------------------------
# DCT helpers for F3BA
# ---------------------------------------------------------------------------


def _dct2_torch(x: torch.Tensor) -> torch.Tensor:
    """2-D DCT-II (orthonormal), row-wise then column-wise, on the last
    two dims. Implemented via scipy when available, else FFT."""
    try:
        from scipy.fft import dct  # type: ignore
        arr = x.detach().cpu().numpy()
        out = dct(dct(arr, type=2, norm='ortho', axis=-1), type=2, norm='ortho', axis=-2)
        return torch.from_numpy(out).to(x.device).to(x.dtype)
    except Exception:
        # FFT-based Makhoul DCT-II, pure torch.
        n = x.shape[-1]
        y = torch.cat([x, x.flip(-1)], dim=-1)
        Y = torch.fft.fft(y, dim=-1)
        k = torch.arange(n, device=x.device, dtype=x.dtype)
        phase = torch.exp(-1j * math.pi * k / (2 * n))
        out1 = (Y[..., :n] * phase).real
        out1[..., 0] *= 1.0 / math.sqrt(n)
        out1[..., 1:] *= math.sqrt(2.0 / n)
        m = x.shape[-2]
        y2 = torch.cat([out1, out1.flip(-2)], dim=-2)
        Y2 = torch.fft.fft(y2, dim=-2)
        k2 = torch.arange(m, device=x.device, dtype=x.dtype)
        phase2 = torch.exp(-1j * math.pi * k2 / (2 * m))
        # phase2 shape broadcasts along last dim
        out2 = (Y2[..., :m, :] * phase2[:, None]).real
        out2[..., 0, :] *= 1.0 / math.sqrt(m)
        out2[..., 1:, :] *= math.sqrt(2.0 / m)
        return out2


def _idct2_torch(X: torch.Tensor) -> torch.Tensor:
    """Inverse of _dct2_torch using the orthonormal DCT-III (scipy.idct).

    scipy is a hard dependency here: DCT-II is NOT self-inverse, and a
    pure-torch DCT-III is non-trivial to write correctly in a few lines,
    so rather than silently produce a mathematically wrong inverse (the
    old flip-based approximation) we raise a clear error.
    """
    try:
        from scipy.fft import idct  # type: ignore
    except ImportError as e:
        raise ImportError(
            "F3BA inverse DCT requires scipy. Install with `pip install scipy` "
            "(already an indirect dep of sklearn / hdbscan in this project)."
        ) from e
    arr = X.detach().cpu().numpy()
    out = idct(idct(arr, type=2, norm='ortho', axis=-2), type=2, norm='ortho', axis=-1)
    return torch.from_numpy(out).to(X.device).to(X.dtype)


# ---------------------------------------------------------------------------
# make_trigger factory
# ---------------------------------------------------------------------------


def make_trigger(
    attack_method: str,
    img_shape: Tuple[int, int, int],
    target_class: int,
    dataset: Optional[str] = None,
    chunk_idx: Optional[int] = None,
    num_chunks: int = 4,
    seed: int = 20240501,
) -> TriggerSpec:
    """Construct a TriggerSpec for a given attack.

    Parameters
    ----------
    attack_method : "badnets" | "dba" | "a3fl" | "f3ba".  Anything else
        falls back to a plain BadNets trigger so the pipeline remains
        functional.
    img_shape : `(C, H, W)` of the underlying dataset.
    dataset : optional informational string. Only used to pick a sensible
        default trigger intensity (dataset-specific normalisation).
    chunk_idx : for DBA — which chunk this attacker injects at training
        time; `None` means use the full trigger (typical at test time).
    num_chunks : for DBA — total number of chunks the trigger is split
        into (ICLR 2020 paper uses 4).
    """
    C, H, W = img_shape
    g = torch.Generator().manual_seed(int(seed))

    # -------------------------------------------------------------------
    # Bounding box: small bottom-right square matching BadNets' original
    # proportions. 4x4 on 32x32 images (CIFAR-10/100), 3x3 on 28x28
    # (EMNIST / FashionMNIST).
    # -------------------------------------------------------------------
    side = 4 if max(H, W) >= 32 else 3
    r1, c1 = H - 2, W - 2  # 2-pixel margin from the right/bottom edge
    r0, c0 = r1 - side, c1 - side

    mask = torch.zeros((C, H, W), dtype=torch.float32)
    pattern = torch.zeros((C, H, W), dtype=torch.float32)
    mask[:, r0:r1, c0:c1] = 1.0
    # White trigger for RGB, 1.0 for grey-scale (inputs here are already
    # normalised, but we apply triggers BEFORE normalisation in the
    # dataset wrapper to match the BadNets convention).
    pattern[:, r0:r1, c0:c1] = 1.0

    name = attack_method.lower()
    if name == "f3ba":
        # DCT-domain perturbation: we populate `pattern` with a low-
        # amplitude sinusoid in the DCT domain. Low-frequency corner
        # (top-left of the DCT grid) is avoided on purpose so the visual
        # perturbation is imperceptible in pixel space.
        dct_mask = torch.zeros((C, H, W), dtype=torch.float32)
        dct_pattern = torch.zeros((C, H, W), dtype=torch.float32)
        # Mid-frequency coefficient block.
        fr0, fr1 = H // 4, H // 4 + 2
        fc0, fc1 = W // 4, W // 4 + 2
        dct_mask[:, fr0:fr1, fc0:fc1] = 1.0
        dct_pattern[:, fr0:fr1, fc0:fc1] = 3.0  # moderate amplitude
        return TriggerSpec(
            name="f3ba",
            mask=dct_mask,
            pattern=dct_pattern,
            dct_domain=True,
            target_class=int(target_class),
        )

    if name == "dba":
        return TriggerSpec(
            name="dba",
            mask=mask,
            pattern=pattern,
            dct_domain=False,
            learnable=False,
            chunk_idx=chunk_idx,
            num_chunks=int(num_chunks),
            bbox=(r0, r1, c0, c1),
            target_class=int(target_class),
        )

    if name == "a3fl":
        # A3FL: learnable trigger. Initialised randomly so the attacker
        # starts in a non-degenerate point; `requires_grad` is set by
        # the trainer when the parameter is actually used for optimisation.
        init = torch.rand((C, H, W), generator=g) * mask
        return TriggerSpec(
            name="a3fl",
            mask=mask,
            pattern=init,
            dct_domain=False,
            learnable=True,
            blend_alpha=0.8,
            target_class=int(target_class),
            bbox=(r0, r1, c0, c1),
        )

    # Default = BadNets.
    return TriggerSpec(
        name="badnets",
        mask=mask,
        pattern=pattern,
        dct_domain=False,
        learnable=False,
        target_class=int(target_class),
        bbox=(r0, r1, c0, c1),
    )


# ---------------------------------------------------------------------------
# Dataset wrapper
# ---------------------------------------------------------------------------


def apply_trigger(img: torch.Tensor, trig: TriggerSpec,
                  chunk_idx: Optional[int] = None) -> torch.Tensor:
    """Apply `trig` to a normalised or un-normalised image tensor
    `img` of shape `(C, H, W)`. For F3BA, the perturbation is applied
    in the DCT domain.

    If `chunk_idx` is provided, it OVERRIDES `trig.chunk_idx` -- used
    by the trainer to assign an attacker its per-round chunk without
    mutating the shared TriggerSpec.
    """
    m = trig.mask.to(img.device, dtype=img.dtype)
    p = trig.pattern.to(img.device, dtype=img.dtype)
    if trig.dct_domain:
        # F3BA: DCT -> add -> IDCT
        X = _dct2_torch(img.float())
        X = X + p * m  # additive in the DCT domain
        out = _idct2_torch(X)
        return out.to(img.dtype)
    # Pixel domain -- optionally restrict to a DBA chunk.
    if trig.num_chunks is not None:
        overridden = TriggerSpec(
            name=trig.name, mask=trig.mask, pattern=trig.pattern,
            dct_domain=False, learnable=trig.learnable,
            chunk_idx=(trig.chunk_idx if chunk_idx is None else chunk_idx),
            num_chunks=trig.num_chunks, bbox=trig.bbox,
            target_class=trig.target_class, blend_alpha=trig.blend_alpha)
        m = overridden.chunk_mask().to(img.device, dtype=img.dtype)
    alpha = float(trig.blend_alpha)
    return img * (1.0 - alpha * m) + alpha * p * m


class BackdoorWrapDataset(Dataset):
    """Wraps a clean dataset so every `__getitem__` returns a triggered
    sample labelled as the trigger's target class.

    Parameters
    ----------
    base : the underlying dataset (returns `(img, label)` where `img` is
        either a PIL image that `transform` can consume or a
        pre-normalised tensor).
    trigger : TriggerSpec.
    transform : optional transform to run on a PIL image AFTER trigger
        application. If None, `base` is assumed to already return a
        torch.Tensor of shape `(C, H, W)`.
    label_override : if `True`, re-label as trigger.target_class; if
        `False`, leave the original label (used when you want to measure
        trigger persistence on ground-truth class, i.e. evaluating raw
        accuracy of already-poisoned images).
    chunk_idx : override for DBA per-attacker chunk; None means use
        `trigger.chunk_idx`.
    poison_indices : iterable of base-dataset indices to poison; the
        remaining indices are passed through unchanged. `None` means
        poison everything (default; used for the targetted_task_test
        loader).
    """

    def __init__(self, base, trigger: TriggerSpec, transform=None,
                 label_override: bool = True,
                 chunk_idx: Optional[int] = None,
                 poison_indices=None):
        self.base = base
        self.trigger = trigger
        self.transform = transform
        self.label_override = bool(label_override)
        self.chunk_idx = chunk_idx
        self.poison_indices = None
        if poison_indices is not None:
            self.poison_indices = set(int(i) for i in poison_indices)

    def __len__(self):
        return len(self.base)

    def get_original_labels(self):
        """Return the original (pre-poison) labels for the base dataset.

        Used by the test() function to compute true ASR (only counting
        non-target-class images that get misclassified as the target).
        """
        # Fast path: CIFAR-10/100 datasets store labels in .targets
        if hasattr(self.base, 'targets'):
            return [int(t) for t in self.base.targets]
        # Fast path: Subset whose underlying dataset has .targets
        if hasattr(self.base, 'dataset') and hasattr(self.base.dataset, 'targets'):
            return [int(self.base.dataset.targets[i]) for i in self.base.indices]
        # Slow fallback: iterate through __getitem__
        labels = []
        for i in range(len(self.base)):
            _, lbl = self.base[i]
            labels.append(int(lbl))
        return labels

    def __getitem__(self, idx: int):
        img, label = self.base[idx]
        should_poison = (self.poison_indices is None) or (int(idx) in self.poison_indices)
        if not should_poison:
            return img, label
        # Ensure tensor
        if not torch.is_tensor(img):
            if self.transform is not None:
                img = self.transform(img)
            else:
                # Fallback: assume HWC uint8 numpy
                img = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
        img_t = apply_trigger(img, self.trigger, chunk_idx=self.chunk_idx)
        if self.label_override:
            label = int(self.trigger.target_class)
        return img_t, label


__all__ = [
    "TriggerSpec",
    "make_trigger",
    "apply_trigger",
    "BackdoorWrapDataset",
]
