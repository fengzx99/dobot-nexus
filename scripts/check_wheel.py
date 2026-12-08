#!/usr/bin/env python3
"""Build, install and smoke-test a wheel outside its source checkout."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='nexus-wheel-') as directory:
        workspace = Path(directory).resolve()
        wheel_dir = workspace/'dist'
        wheel_dir.mkdir()
        source = workspace/'source'
        source.mkdir()
        for name in ('pyproject.toml', 'README.md', 'LICENSE', 'NOTICE'):
            if (root/name).is_file():
                shutil.copy2(root/name, source/name)
        ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
        shutil.copytree(root/'src', source/'src', ignore=ignore)
        # Build in an isolated source tree so old build/lib cannot leak removed modules.
        # CI pins the installed backend in its constraints.
        build = f'from setuptools.build_meta import build_wheel; build_wheel({str(wheel_dir)!r})'
        subprocess.run([sys.executable, '-c', build],
                       cwd=source, check=True, stdout=subprocess.PIPE, text=True)
        wheel = next(wheel_dir.glob('*.whl'))
        with zipfile.ZipFile(wheel) as archive:
            entries = archive.namelist()
            for name in ('modeling_act.py', 'torch_core/act.py', 'torch_core/LICENSE',
                         'torch_core/NOTICE.md', 'templates/train.yaml'):
                assert f'dobot_nexus/models/act/{name}' in entries
            assert 'dobot_nexus/models/groot/modeling_groot.py' in entries
            assert 'dobot_nexus/models/groot/modeling_recap.py' in entries
            assert 'dobot_nexus/models/groot/memory/modeling_memory.py' in entries
            for family in ('act', 'groot'):
                template = f'dobot_nexus/models/{family}/templates/train.yaml'
                checkout_template = Path(f'examples/configs/train/{family}.yaml')
                assert archive.read(template) == (root / checkout_template).read_bytes()
                checkout = workspace / 'checkout' / checkout_template
                checkout.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / checkout_template, checkout)
            assert 'dobot_nexus/models/groot/torch_core/LICENSE' in entries
            assert 'dobot_nexus/models/groot/torch_core/NOTICE.md' in entries
            assert any(p.endswith('.dist-info/licenses/LICENSE') for p in entries)
            assert any(p.endswith('.dist-info/licenses/NOTICE') for p in entries)
            recap_notice = 'dobot_nexus/algorithms/recap/NOTICE.md'
            assert recap_notice in entries
            assert b'Copyright 2026 Dobot.' in archive.read(recap_notice)
        installed = workspace/'installed'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                        '--no-compile',
                        '--target', str(installed), str(wheel)], check=True, stdout=subprocess.PIPE,
                       text=True)
        probe = r'''
import importlib.metadata, json, pathlib, sys, tempfile
from unittest.mock import patch
sys.path.insert(0, INSTALLED)
import torch
import dobot_nexus
from dobot_nexus.core.import_utils import import_from_string
from dobot_nexus.models.pi05.deploy.server import _load_policy, parse_args
assert pathlib.Path(dobot_nexus.__file__).is_relative_to(INSTALLED)
assert importlib.metadata.version('dobot-nexus') == dobot_nexus.__version__
assert importlib.metadata.metadata('dobot-nexus')['License-Expression'] == 'Apache-2.0'
targets = (
    'dobot_nexus.models.pi0.modeling_pi0:Pi0Model',
    'dobot_nexus.models.pi0.memory.modeling_memory:Pi0MemoryModel',
    'dobot_nexus.models.pi0.modeling_recap:Pi0ReCapModel',
    'dobot_nexus.models.pi05.modeling_pi05:Pi05Model',
    'dobot_nexus.models.pi05.memory.modeling_memory:Pi05MemoryModel',
    'dobot_nexus.models.pi05.modeling_recap:Pi05ReCapModel',
    'dobot_nexus.models.pi05.rltoken.modeling_stage1:Pi05RLTokenModel',
    'dobot_nexus.algorithms.rltoken.policy:RLTokenPolicy',
    'dobot_nexus.algorithms.rltoken.token_pretraining:TokenPretrainTrainer',
    'dobot_nexus.algorithms.rltoken.pretraining:RLTokenCacheTrainer',
    'dobot_nexus.algorithms.rltoken.pretraining:RLTokenPrewarmTrainer',
    'dobot_nexus.algorithms.rltoken.training:RLTokenTrainer',
)
for target in targets:
    import_from_string(target)
with patch.dict(sys.modules, {"transformers": None, "diffusers": None}):
    from dobot_nexus.core.config import load_config, save_config
    from dobot_nexus.models.act import ActConfig, ActModel, train_template_path
    for cls in (ActConfig, ActModel):
        assert pathlib.Path(sys.modules[cls.__module__].__file__).is_relative_to(INSTALLED)
    assert train_template_path().is_relative_to(INSTALLED)
    artifact = pathlib.Path('act-artifact').resolve()
    deployment = artifact / 'deployment'
    deployment.mkdir(parents=True)
    saved = load_config('act', expected_task='train')
    assert pathlib.Path(saved.exp.config_path) == train_template_path()
    saved.model.update(state_dim=7, action_dim=7, action_horizon=4, image_size=[32, 32],
                       dropout=0.0, pretrained_backbone=None)
    saved.data.field_mapping.images = {'front': 'observation.images.front'}
    saved.data.transforms.action.update(type='delta', delta_mask=[True] * 7)
    core = ActConfig.from_config(saved, mode='train').core_config()
    (deployment / 'act_config.json').write_text(json.dumps(core.to_dict()))
    (deployment / 'norm_stats.json').write_text('{}')
    save_config(saved, artifact / 'config_resolved.yaml')
    save_config({'schema_version': 2, 'model': {'target': saved.model.target},
                 'files': {'norm_stats': 'deployment/norm_stats.json'}}, artifact / 'manifest.yaml')
    checkpoint = f'model.checkpoint={artifact}'
    for template in ('act', pathlib.Path('checkout/examples/configs/train/act.yaml')):
        config = load_config(template, [checkpoint], expected_task='train')
        resolved = ActConfig.from_config(config, mode='train')
        assert (resolved.state_dim, resolved.action_dim, resolved.action_horizon) == (7, 7, 4)
        assert resolved.image_size == (32, 32) and resolved.dropout == 0.0
        assert resolved.camera_mapping == saved.data.field_mapping.images
        assert config.data.transforms.action == saved.data.transforms.action
        overrides = [checkpoint, 'model.dropout=0.1']
        config = load_config(template, overrides, expected_task='train')
        try:
            ActConfig.from_config(config, mode='train')
        except ValueError as exc:
            assert 'model.dropout' in str(exc) and 'allow_artifact_codec_override' in str(exc)
        else:
            raise AssertionError(f'{template}: explicit stock dropout accepted')
        config.model.allow_artifact_codec_override = True
        assert ActConfig.from_config(config, mode='train').dropout == 0.1
    from dobot_nexus.models.groot import (
        GrootConfig,
        GrootMemoryModel,
        GrootModel,
        GrootReCapModel,
        train_template_path,
    )
    for cls in (GrootModel, GrootMemoryModel, GrootReCapModel):
        assert pathlib.Path(sys.modules[cls.__module__].__file__).is_relative_to(INSTALLED)
    assert train_template_path().is_relative_to(INSTALLED)
    artifact = pathlib.Path('groot-artifact').resolve()
    deployment = artifact / 'deployment'
    deployment.mkdir(parents=True)
    for name in ('groot_config.json', 'backbone_config.json'):
        (deployment / name).write_text('{}')
    saved = load_config('groot', expected_task='train')
    saved.model.update(state_dim=6, action_dim=6, action_horizon=16, image_size=[16, 16],
                       embodiment_tag='libero_sim', embodiment_id=2)
    saved.data.normalization = 'zscore'
    saved.data.transforms.action.update(type='delta', delta_mask=[True, False] * 3)
    save_config(saved, artifact / 'config_resolved.yaml')
    checkpoint = f'model.checkpoint={artifact}'
    for template in ('groot', pathlib.Path('checkout/examples/configs/train/groot.yaml')):
        config = load_config(template, [checkpoint], expected_task='train')
        resolved = GrootConfig.from_config(config, mode='train')
        assert (resolved.state_dim, resolved.action_dim, resolved.action_horizon) == (6, 6, 16)
        assert resolved.image_size == (16, 16) and resolved.embodiment_id == 2
        assert config.data.normalization == 'zscore'
        assert config.data.transforms.action == saved.data.transforms.action
        overrides = [checkpoint, 'model.action_horizon=40']
        config = load_config(template, overrides, expected_task='train')
        try:
            GrootConfig.from_config(config, mode='train')
        except ValueError as exc:
            assert 'model.action_horizon' in str(exc)
            assert 'allow_artifact_codec_override' in str(exc)
        else:
            raise AssertionError(f'{template}: explicit action_horizon=40 accepted')
for target in ('dobot_nexus.models.pi05.modeling_pi05:Pi05Model',
               'dobot_nexus.models.pi05.modeling_recap:Pi05ReCapModel',
               'dobot_nexus.models.pi05.memory.modeling_memory:Pi05MemoryModel',
               'dobot_nexus.algorithms.rltoken.policy:RLTokenPolicy'):
    with tempfile.TemporaryDirectory() as artifact:
        pathlib.Path(artifact, 'manifest.yaml').write_text(
            'schema_version: 2\nmodel:\n  target: '+target+'\n')
        args = parse_args(['--artifact', artifact, '--device', 'cpu'])
        with patch('dobot_nexus.inference.load_policy', side_effect=lambda config: config):
            config = _load_policy(args)
        assert config.model.target == target
        assert pathlib.Path(config.model.artifact) == pathlib.Path(artifact).resolve()
print(json.dumps({'version': dobot_nexus.__version__, 'profiles_loaded': 4,
                  'targets_imported': len(targets), 'installed_module': dobot_nexus.__file__}))
'''
        subprocess.run([sys.executable, '-I', '-c', 'INSTALLED='+repr(str(installed))+'\n'+probe],
                       cwd=workspace, check=True, env={k: v for k, v in os.environ.items()
                                                     if k != 'PYTHONPATH'})
        print('Wheel installation smoke test passed.')


if __name__ == '__main__':
    main()
