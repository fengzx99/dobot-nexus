"""Serve a Nexus policy Artifact through the OpenPI WebSocket protocol."""

from __future__ import annotations

import argparse
import logging
import os
from contextlib import nullcontext

from dobot_nexus.core.artifacts import load_manifest, resolve_artifact
from dobot_nexus.core.config import load_config
from dobot_nexus.inference import load_policy
from dobot_nexus.inference.transport.websocket import WebsocketPolicyServer

from .openpi import (
    OPENPI_TO_NEXUS_IMAGES,
    NexusOpenPiPolicy,
    build_openpi_metadata,
    policy_identity,
    validated_camera_mapping,
)


def default_camera_mapping(policy, camera_mapping=None):
    """Resolve wire names against the camera names published by the Artifact."""
    public_names = policy.spec.camera_names
    if camera_mapping is None:
        camera_mapping = policy.config.get("server", {}).get("camera_mapping")
    if camera_mapping is None:
        if set(public_names).issubset(OPENPI_TO_NEXUS_IMAGES.values()):
            camera_mapping = {
                wire: public for wire, public in OPENPI_TO_NEXUS_IMAGES.items()
                if public in public_names
            }
        else:
            camera_mapping = {name: name for name in public_names}
    return validated_camera_mapping(camera_mapping, camera_names=public_names)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--config", help="Optional inference YAML.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpu", help="Override CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-seed", dest="vary_seed", action="store_false")
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--default-prompt")
    args = parser.parse_args(argv)
    if args.port <= 0 or (args.num_steps is not None and args.num_steps <= 0):
        parser.error("port and num-steps must be positive")
    return args


def _load_policy(args: argparse.Namespace):
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    artifact = resolve_artifact(args.artifact)
    target = load_manifest(artifact).get("model", {}).get("target", "")
    if not target:
        raise ValueError(f"Artifact {artifact} is missing model.target")

    if args.config:
        overrides = [
            f"model.artifact={artifact}",
            f"model.target={target}",
            f"inference.seed={args.seed}",
        ]
        if args.device is not None:
            overrides.append(f"runtime.device={args.device}")
        if args.num_steps is not None:
            overrides.append(f"inference.num_steps={args.num_steps}")
        config = load_config(args.config, overrides, expected_task="infer")
    else:
        config = {
            "schema_version": 1,
            "task": "infer",
            "model": {"artifact": str(artifact), "target": target},
            "runtime": {"device": args.device or "cuda"},
            "inference": {"seed": args.seed},
        }
        if args.num_steps is not None:
            config["inference"]["num_steps"] = args.num_steps
    return load_policy(config)


def run_server(args: argparse.Namespace) -> None:
    policy = _load_policy(args)
    cameras = default_camera_mapping(policy)
    inference = policy.config.get("inference", {})
    adapter = NexusOpenPiPolicy(
        policy,
        camera_mapping=cameras,
        seed=args.seed,
        vary_seed=args.vary_seed,
        num_steps=args.num_steps if args.num_steps is not None else inference.get("num_steps"),
        default_prompt=args.default_prompt,
    )
    metadata = build_openpi_metadata(policy, camera_mapping=cameras)

    def prepare():
        if args.warmup:
            policy.warmup()
        return policy_identity(policy)

    WebsocketPolicyServer(
        open_connection=lambda context: nullcontext(adapter.infer),
        host=args.host,
        port=args.port,
        metadata=metadata,
        prepare=prepare,
    ).serve_forever()


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO)
    run_server(parse_args(argv))


if __name__ == "__main__":
    main()
