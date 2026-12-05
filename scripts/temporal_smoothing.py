"""Fuse overlapping Pi0 predictions for the same LIBERO execution step."""

import torch


class TemporalActionBuffer:
    """Keep pending predictions within the action horizon of one rollout."""

    def __init__(self, gamma: float, smooth_gripper: bool):
        """Set historical weight decay and choose which channels to fuse."""
        if not 0 < gamma < 1:
            raise ValueError("gamma must be strictly between zero and one")
        self.gamma = gamma
        self.smooth_gripper = smooth_gripper
        self.pending: dict[int, list[torch.Tensor]] = {}

    def add_chunk(self, step: int, chunk: torch.Tensor) -> None:
        """Store [batch, horizon, 7] predictions under their absolute step indices."""
        if chunk.ndim != 3 or chunk.shape[-1] != 7 or not chunk.shape[1]:
            raise ValueError(f"Expected a nonempty action chunk of shape [batch, horizon, 7], got {chunk.shape}")
        for offset, action in enumerate(chunk.unbind(dim=1)):
            self.pending.setdefault(step + offset, []).append(action)

    def pop_action(self, step: int) -> torch.Tensor:
        """Consume a step using normalized gamma**age weights, newest last."""
        predictions = self.pending.pop(step)
        newest = predictions[-1]
        if len(predictions) == 1:
            return newest.clone()
        channels = 7 if self.smooth_gripper else 6
        values = torch.stack([action[..., :channels] for action in predictions]).float()
        ages = torch.arange(len(predictions) - 1, -1, -1, device=values.device)
        weights = self.gamma ** ages
        fused = (values * (weights / weights.sum())[:, None, None]).sum(dim=0).to(newest.dtype)
        return fused if self.smooth_gripper else torch.cat((fused, newest[..., 6:]), dim=-1)
