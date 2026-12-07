"""Fixed input-order controls; not physical-correctness labels."""
import torch


ORDERS = {
    'original': tuple(range(16)),
    'reverse': tuple(range(15, -1, -1)),
    'interleave': (0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15),
}


def reorder(video, name):
    """Permute the same16 frames, without interpolation or a new RNG seed."""
    if video.ndim != 5 or video.shape[2] != 16 or not video.is_floating_point():
        raise ValueError('Expected floating B,C,16,H,W input')
    if not torch.isfinite(video).all():
        raise ValueError('Nonfinite input')
    order = ORDERS[name]
    return video.index_select(2, torch.tensor(order, device=video.device)).contiguous()
