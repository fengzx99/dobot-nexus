"""ACT adapter for the Nexus training and policy interfaces."""

from torch.utils.data import default_collate

from dobot_nexus.core.contracts import ObservationBatch, PolicyOutput
from dobot_nexus.models.base import BaseDataAdapter

from .data.pipeline import ActPipeline


class ActDataAdapter(BaseDataAdapter):
    def __init__(self, config, root_config, *, mode=None, checkpoint_stats=None):
        self.pipeline = ActPipeline(
            root_config, config, mode=mode, checkpoint_stats=checkpoint_stats
        )

    def encode_train_batch(self, raw_batch, device=None):
        if (
            isinstance(raw_batch, dict)
            and {"images", "state", "actions", "action_is_pad"} <= raw_batch.keys()
        ):
            batch = default_collate([raw_batch]) if raw_batch["state"].ndim == 1 else raw_batch
        else:
            samples = [raw_batch] if isinstance(raw_batch, dict) else raw_batch
            batch = default_collate([self.pipeline.encode_train_sample(s) for s in samples])
        return {key: tensor.to(device=device, non_blocking=True) for key, tensor in batch.items()}

    def encode_observation(self, observation):
        return self.pipeline.encode_observation(ObservationBatch.from_value(observation))

    def decode_actions(self, actions, *, aux=None):
        if aux is None or "raw_state" not in aux:
            raise ValueError("ACT action decoding requires aux['raw_state']")
        return PolicyOutput(actions=self.pipeline.decode_actions(actions, aux["raw_state"]))
