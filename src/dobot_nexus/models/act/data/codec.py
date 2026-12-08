"""Value constraints shared by ACT recipes and serialized observation/action codecs."""

from collections.abc import Mapping

IMAGE_CODEC_DEFAULTS = {
    "image_size": (480, 640),
    "image_resize_mode": "resize",
    "image_norm": "imagenet",
}
_MODES = {
    "image_resize_mode": ("resize", "resize_with_pad"),
    "image_norm": ("imagenet", "none"),
    "norm_convention": ("nexus", "lerobot"),
    "normalization": ("zscore", "quantile"),
}


def validate_codec_field(name, value):
    if name in _MODES and value not in _MODES[name]:
        raise ValueError(f"ACT {name} must be {' or '.join(_MODES[name])}")
    if name == "image_size" and (
        not isinstance(value, (list, tuple)) or len(value) != 2
        or any(type(x) is not int or x <= 0 for x in value)
    ):
        raise ValueError("model.image_size must contain two positive integers [height, width]")
    if name == "camera_names" and (
        not isinstance(value, (list, tuple)) or not value
        or not all(isinstance(s, str) and s.strip() for s in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError("ACT camera_names must be a nonempty list of unique camera names")


def validate_camera_mapping(mapping):
    if not isinstance(mapping, Mapping) or not mapping or not all(
        isinstance(s, str) and s.strip() for pair in mapping.items() for s in pair
    ):
        raise ValueError("data.field_mapping.images must map public camera names to dataset fields")
