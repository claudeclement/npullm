from pathlib import Path

from npullm.config import load_config


def test_load_config_populates_default_model_paths(tmp_path):
    cfg = load_config(tmp_path / "missing-config.json")

    models_dir = Path(cfg.models.models_dir)
    download_dir = Path(cfg.models.download_dir)
    cache_dir = Path(cfg.models.cache_dir)

    assert models_dir.name == "models"
    assert download_dir.name == "downloads"
    assert cache_dir.name == "cache"
    assert models_dir.parent.name == ".npullm"
    assert download_dir.parent.name == ".npullm"
    assert cache_dir.parent.name == ".npullm"
