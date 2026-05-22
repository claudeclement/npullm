from pathlib import Path

from npullm.cli import _expand_user_path
from npullm.config import load_config


def test_expand_user_path_handles_tilde():
    expanded = _expand_user_path("~/.npullm/models")

    assert expanded == Path("~/.npullm/models").expanduser()
    assert "~" not in str(expanded)


def test_load_config_expands_tilde_paths(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"models":{"models_dir":"~/.npullm/models","download_dir":"~/.npullm/downloads","cache_dir":"~/.npullm/cache"}}',
        encoding="utf-8",
    )

    cfg = load_config(config_path)

    assert "~" not in cfg.models.models_dir
    assert "~" not in cfg.models.download_dir
    assert "~" not in cfg.models.cache_dir
