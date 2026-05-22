from pathlib import Path

from npullm.config import AppConfig, ModelConfig, NPUConfig, ServerConfig
from npullm.model_manager import ModelManager


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        npu=NPUConfig(),
        server=ServerConfig(),
        models=ModelConfig(
            models_dir=str(tmp_path / "models"),
            download_dir=str(tmp_path / "downloads"),
            cache_dir=str(tmp_path / "cache"),
        ),
    )


def test_get_model_path_prefers_openvino_model_xml(tmp_path):
    manager = ModelManager(_make_config(tmp_path))

    model_dir = Path(manager.models_dir) / "tiny"
    model_dir.mkdir(parents=True, exist_ok=True)
    expected = model_dir / "openvino_model.xml"
    expected.write_text("<xml/>", encoding="utf-8")

    assert manager.get_model_path("tiny") == str(expected)


def test_get_model_path_uses_custom_model_dir_from_index(tmp_path):
    manager = ModelManager(_make_config(tmp_path))

    custom_dir = tmp_path / "custom-model"
    custom_dir.mkdir(parents=True, exist_ok=True)
    xml = custom_dir / "custom.xml"
    xml.write_text("<xml/>", encoding="utf-8")

    manager._index["custom"] = {"model_dir": str(custom_dir)}

    assert manager.get_model_dir("custom") == custom_dir
    assert manager.get_model_path("custom") == str(xml)
