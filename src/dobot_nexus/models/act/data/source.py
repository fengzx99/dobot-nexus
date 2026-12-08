"""Action windows from the shared LeRobot reader."""

from pathlib import Path

from torch import distributed as dist

from dobot_nexus.data.lerobot import LeRobotSource
from dobot_nexus.data.lerobot.hub import hub_metadata_commit, is_commit_sha, is_local_dataset


def build_source(data_cfg, action_horizon):
    if data_cfg.get("format", "lerobot") != "lerobot":
        raise ValueError("ACT training requires data.format=lerobot")
    options = dict(
        data_path=str(data_cfg["path"]),
        action_key=data_cfg.get("field_mapping", {}).get("action", "action"),
        action_horizon=action_horizon,
        language_key=None,
        format_version_name=data_cfg.get("format_version", "auto"),
        fps=data_cfg.get("fps"),
        revision=data_cfg.get("revision"),
        tolerance_s=data_cfg.get("tolerance_s", 1e-4),
    )
    if (not dist.is_initialized() or Path(options["data_path"]).expanduser().is_absolute()
            or is_commit_sha(options["revision"])):
        return LeRobotSource(**options)

    # Rank zero classifies relative paths too: another rank may have a local directory
    # whose name happens to coincide with the Hub repo. Only rank zero opens a floating ref.
    pin = [None]
    if dist.get_rank() == 0:
        try:
            if not is_local_dataset(options["data_path"], options["revision"]):
                pin[0] = hub_metadata_commit(
                    options["data_path"], options["format_version_name"], options["revision"]
                )
        except Exception as exc:
            dist.broadcast_object_list([("error", str(exc))], src=0)
            raise
    dist.broadcast_object_list(pin, src=0)
    if pin[0] is None and not Path(options["data_path"]).expanduser().exists():
        raise FileNotFoundError(f"Missing local dataset on this rank: {options['data_path']}")
    if pin[0] is not None and not is_commit_sha(pin[0]):
        raise ValueError(f"Rank zero could not resolve the training dataset: {pin[0]}")
    options["revision"] = pin[0]
    return LeRobotSource(**options)
