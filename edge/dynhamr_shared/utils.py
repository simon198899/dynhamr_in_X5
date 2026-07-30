"""MANO forward pass helper and tensor utilities."""
import torch


def run_mano(body_model, trans, root_orient, body_pose, is_right, betas=None):
    """Forward pass through MANO, returning joints, vertices, faces.
    :param body_model: MANO model instance
    :param trans: (B, T, 3) global translation
    :param root_orient: (B, T, 3) global orientation in axis-angle
    :param body_pose: (B, T, J*3) hand pose in axis-angle (J = 15)
    :param is_right: (B,) bool tensor, 1 = right hand, 0 = left
    :param betas: (B, D) optional shape parameters
    :returns dict with keys: joints, vertices, l_faces, r_faces, is_right, body_pose
    """
    from .specs import MANO_JOINTS

    B, T, _ = trans.shape
    bm_batch_size = body_model.batch_size
    assert bm_batch_size % B == 0, \
        f"body_model batch_size {bm_batch_size} not divisible by B {B}"

    seq_len = bm_batch_size // B
    bm_num_betas = body_model.num_betas
    J_BODY = len(MANO_JOINTS) - 1

    if T != seq_len:
        trans, root_orient, body_pose = _zero_pad_tensors(
            [trans, root_orient, body_pose], seq_len - T
        )

    if betas is None:
        betas = torch.zeros(B, bm_num_betas, device=trans.device)
    betas = betas.reshape((B, 1, bm_num_betas)).expand((B, seq_len, bm_num_betas))

    mano_output = body_model(
        hand_pose=body_pose.reshape((B * seq_len, -1)),
        betas=betas.reshape((B * seq_len, -1)),
        global_orient=root_orient.reshape((B * seq_len, -1)),
        transl=trans.reshape((B * seq_len, -1)),
    )
    joints = mano_output.joints
    verts = mano_output.vertices

    joints = joints.reshape(B, seq_len, -1, 3)[:, :T]
    verts = verts.reshape(B, seq_len, -1, 3)[:, :T]

    # Mirror left hands' x-coordinates for internal consistency
    is_right_exp = is_right.unsqueeze(-1)
    joints[:, :, :, 0] = (2 * is_right_exp - 1) * joints[:, :, :, 0]
    verts[:, :, :, 0] = (2 * is_right_exp - 1) * verts[:, :, :, 0]

    return {
        "joints": joints,
        "vertices": verts,
        "l_faces": body_model.faces_tensor[:, [0, 2, 1]],
        "r_faces": body_model.faces_tensor,
        "is_right": is_right.squeeze(-1),
        "body_pose": body_pose.clone(),
    }


def _zero_pad_tensors(pad_list, pad_size):
    B = pad_list[0].size(0)
    return [
        torch.cat([t, torch.zeros((B, pad_size, t.size(2)), device=t.device)], dim=1)
        for t in pad_list
    ]


def detach_all(d):
    """Recursively detach all tensors in a dict/list."""
    if isinstance(d, dict):
        return {k: detach_all(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [detach_all(v) for v in d]
    elif isinstance(d, torch.Tensor):
        return d.detach()
    return d


def move_to(d, device):
    """Recursively move all tensors in a dict/list to device."""
    if isinstance(d, dict):
        return {k: move_to(v, device) for k, v in d.items()}
    elif isinstance(d, list):
        return [move_to(v, device) for v in d]
    elif isinstance(d, torch.Tensor):
        return d.to(device)
    return d
