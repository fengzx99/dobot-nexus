"""Native Action Chunking Transformer for behavior cloning."""

from .templates import train_template_path

__all__ = ["ActConfig", "ActDataAdapter", "ActModel", "train_template_path"]


def __getattr__(name):
    if name == "ActConfig":
        from .configuration_act import ActConfig

        return ActConfig
    if name == "ActDataAdapter":
        from .data_adapter_act import ActDataAdapter

        return ActDataAdapter
    if name == "ActModel":
        from .modeling_act import ActModel

        return ActModel
    raise AttributeError(name)
