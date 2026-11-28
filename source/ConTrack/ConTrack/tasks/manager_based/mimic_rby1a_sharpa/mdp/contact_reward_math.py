"""Vectorized equivalent of the per-link contact distance reward; no sensor changes."""
import torch


def contact_distance_per_hand(points_w, object_pos_w, object_quat_w, reference_contact,
                              reference_points, quat_apply_inverse):
    # Shapes: points/reference_points (N,O,L,3), contact (N,O,L).
    mask = reference_contact & torch.isfinite(points_w).all(dim=-1)
    points = torch.nan_to_num(points_w,nan=0.)
    relative = points-object_pos_w.unsqueeze(2)
    quaternion = object_quat_w.unsqueeze(2).expand(*relative.shape[:-1],4)
    local = quat_apply_inverse(quaternion.reshape(-1,4),relative.reshape(-1,3)).reshape_as(relative)
    squared_error = ((local-reference_points).square().sum(dim=-1)*mask.to(torch.float32))
    count = mask.sum(dim=1).to(torch.float32)
    active = count > 0
    per_link = torch.exp(-(1./(.03*.03))*squared_error.sum(dim=1)/count.clamp(min=1))*active
    return per_link.sum(dim=-1)/active.sum(dim=-1).clamp(min=1)*(active.any(dim=-1))
