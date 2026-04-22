"""
Tests for wardrobe_vision_engine.core.config — path resolution without GPU.
"""
import os
import importlib
from pathlib import Path
import pytest


def _reload_config(env: dict):
    """Reload config module with the given environment variables set."""
    old_env = {}
    for k, v in env.items():
        old_env[k] = os.environ.get(k)
        os.environ[k] = v
    try:
        import wardrobe_vision_engine.core.config as config
        importlib.reload(config)
        return config
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TestConfigDefaults:

    def test_project_root_is_directory(self):
        import wardrobe_vision_engine.core.config as config
        assert config.PROJECT_ROOT.is_dir()

    def test_yaml_files_exist(self):
        import wardrobe_vision_engine.core.config as config
        for attr in [
            "DEEPFASHION2_YAML",
            "DEEPFASHION2_FULL_YAML",
            "MODANET_YAML",
            "MODANET_SEG_YAML",
        ]:
            path = getattr(config, attr)
            assert path.exists(), f"{attr} ({path}) does not exist"

    def test_datasets_root_defaults_to_home(self):
        import wardrobe_vision_engine.core.config as config
        assert str(config.DATASETS_ROOT).startswith(str(Path.home()))

    def test_runs_root_defaults_to_home(self):
        import wardrobe_vision_engine.core.config as config
        assert str(config.RUNS_ROOT).startswith(str(Path.home()))

    def test_all_paths_are_path_objects(self):
        import wardrobe_vision_engine.core.config as config
        for attr in dir(config):
            if attr.isupper():
                val = getattr(config, attr)
                assert isinstance(val, Path), f"{attr} should be a Path, got {type(val)}"


class TestConfigOverrideViaEnv:

    def test_datasets_root_override(self, tmp_path):
        cfg = _reload_config({"WVE_DATASETS_ROOT": str(tmp_path)})
        assert cfg.DATASETS_ROOT == tmp_path
        assert cfg.MODANET_COCO_ROOT == tmp_path / "modanet_coco"

    def test_runs_root_override(self, tmp_path):
        cfg = _reload_config({"WVE_RUNS_ROOT": str(tmp_path)})
        assert cfg.RUNS_ROOT == tmp_path
        assert cfg.DETECT_RUNS_DIR == tmp_path / "detect"
        assert cfg.SEGMENT_RUNS_DIR == tmp_path / "segment"

    def test_deepfashion2_sub_paths(self, tmp_path):
        cfg = _reload_config({"WVE_DATASETS_ROOT": str(tmp_path)})
        assert cfg.DEEPFASHION2_YOLO_ROOT == tmp_path / "deepfashion2_yolo"
        assert cfg.DEEPFASHION2_KAGGLE_ROOT == tmp_path / "DeepFashion2_kaggle" / "DeepFashion2"

    def test_modanet_sub_paths(self, tmp_path):
        cfg = _reload_config({"WVE_DATASETS_ROOT": str(tmp_path)})
        assert cfg.MODANET_SEG2_ROOT == tmp_path / "modanet_yolo_segmentation2"
        assert cfg.MODANET_YOLO3_ROOT == tmp_path / "modanet_yolo3"
