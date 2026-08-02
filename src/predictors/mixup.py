"""Representation-space Mixup strategies used by LRTox training."""

import logging

import torch


logger = logging.getLogger(__name__)


def generate_hard_union_mixup(
    encoded_outputs: torch.Tensor,
    labels: torch.Tensor,
    masks: torch.Tensor,
    samples_per_mix: int,
    num_mixed_samples: int,
    max_selection_attempts: int = 20,
):
    """Legacy hard-union Mixup retained only for controlled ablations."""
    batch_size = encoded_outputs.shape[0]

    if (
        num_mixed_samples <= 0
        or samples_per_mix < 2
        or batch_size < samples_per_mix
    ):
        return None, None, None
    if torch.unique(labels, dim=0).size(0) == 1:
        return None, None, None

    mixed_features = []
    mixed_labels = []
    mixed_masks = []

    for _ in range(num_mixed_samples):
        selected_indices = None
        for _ in range(max_selection_attempts):
            candidate = torch.randperm(
                batch_size,
                device=encoded_outputs.device,
            )[:samples_per_mix]
            if torch.unique(labels[candidate], dim=0).size(0) > 1:
                selected_indices = candidate
                break

        if selected_indices is None:
            continue

        mixed_features.append(encoded_outputs[selected_indices].mean(dim=0))
        mixed_labels.append(
            labels[selected_indices].float().sum(dim=0).clamp(0.0, 1.0)
        )
        mixed_masks.append(masks[selected_indices].max(dim=0).values)

    if not mixed_features:
        return None, None, None

    return (
        torch.stack(mixed_features),
        torch.stack(mixed_labels),
        torch.stack(mixed_masks),
    )


def generate_soft_pairwise_mixup(
    encoded_outputs: torch.Tensor,
    labels: torch.Tensor,
    masks: torch.Tensor,
    num_mixed_samples: int,
    mixup_alpha: float = 0.2,
    max_selection_attempts: int = 20,
):
    """Mix two representations and targets with the same Beta-sampled weight."""
    batch_size = encoded_outputs.shape[0]
    if num_mixed_samples <= 0 or batch_size < 2 or mixup_alpha <= 0:
        return None, None, None

    device = encoded_outputs.device
    beta = torch.distributions.Beta(
        torch.tensor(mixup_alpha, device=device),
        torch.tensor(mixup_alpha, device=device),
    )
    mixed_features = []
    mixed_labels = []
    mixed_masks = []

    for _ in range(num_mixed_samples):
        selected_indices = None
        for _ in range(max_selection_attempts):
            candidate = torch.randperm(batch_size, device=device)[:2]
            if torch.unique(labels[candidate], dim=0).size(0) > 1:
                selected_indices = candidate
                break

        if selected_indices is None:
            selected_indices = torch.randperm(batch_size, device=device)[:2]

        idx_a, idx_b = selected_indices
        lam = beta.sample().to(device=device, dtype=encoded_outputs.dtype)
        feature_lam = lam.view(1, 1)
        label_lam = lam.float()

        mixed_features.append(
            feature_lam * encoded_outputs[idx_a]
            + (1.0 - feature_lam) * encoded_outputs[idx_b]
        )
        mixed_labels.append(
            label_lam * labels[idx_a].float()
            + (1.0 - label_lam) * labels[idx_b].float()
        )
        mixed_masks.append(torch.maximum(masks[idx_a], masks[idx_b]))

    return (
        torch.stack(mixed_features),
        torch.stack(mixed_labels),
        torch.stack(mixed_masks),
    )


def generate_rare_targeted_soft_pairwise_mixup(
    encoded_outputs: torch.Tensor,
    labels: torch.Tensor,
    masks: torch.Tensor,
    num_mixed_samples: int,
    mixup_alpha: float = 0.2,
    rare_label_indices: list[int] | None = None,
    max_selection_attempts: int = 20,
):
    """Soft pairwise Mixup with one rare-label-positive partner per sample."""
    batch_size = encoded_outputs.shape[0]
    if num_mixed_samples <= 0 or batch_size < 2 or mixup_alpha <= 0:
        return None, None, None

    if rare_label_indices is None:
        rare_label_indices = [6, 8, 9, 10]

    device = encoded_outputs.device
    rare_mask = labels[:, rare_label_indices].sum(dim=1) > 0
    rare_indices = rare_mask.nonzero(as_tuple=True)[0].tolist()

    if not rare_indices:
        return generate_soft_pairwise_mixup(
            encoded_outputs=encoded_outputs,
            labels=labels,
            masks=masks,
            num_mixed_samples=num_mixed_samples,
            mixup_alpha=mixup_alpha,
            max_selection_attempts=max_selection_attempts,
        )

    beta = torch.distributions.Beta(
        torch.tensor(mixup_alpha, device=device),
        torch.tensor(mixup_alpha, device=device),
    )
    mixed_features = []
    mixed_labels = []
    mixed_masks = []

    for mixed_index in range(num_mixed_samples):
        rare_idx = rare_indices[mixed_index % len(rare_indices)]
        partner_idx = None
        for _ in range(max_selection_attempts):
            candidate = int(
                torch.randint(0, batch_size, (1,), device=device).item()
            )
            if candidate != rare_idx:
                partner_idx = candidate
                break
        if partner_idx is None:
            partner_idx = (rare_idx + 1) % batch_size

        lam = beta.sample().to(device=device, dtype=encoded_outputs.dtype)
        feature_lam = lam.view(1, 1)
        label_lam = lam.float()

        mixed_features.append(
            feature_lam * encoded_outputs[rare_idx]
            + (1.0 - feature_lam) * encoded_outputs[partner_idx]
        )
        mixed_labels.append(
            label_lam * labels[rare_idx].float()
            + (1.0 - label_lam) * labels[partner_idx].float()
        )
        mixed_masks.append(torch.maximum(masks[rare_idx], masks[partner_idx]))

    return (
        torch.stack(mixed_features),
        torch.stack(mixed_labels),
        torch.stack(mixed_masks),
    )
