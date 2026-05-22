from npullm.cli import get_available_models, resolve_model_path


def test_get_available_models_discovers_unindexed_openvino_dirs(tmp_path):
    models_dir = tmp_path / "models"
    exported = models_dir / "ov-distilbert-squad"
    exported.mkdir(parents=True, exist_ok=True)
    (exported / "openvino_model.xml").write_text("<xml/>", encoding="utf-8")

    models = get_available_models(models_dir)

    assert len(models) == 1
    assert models[0]["name"] == "ov-distilbert-squad"
    assert models[0]["status"] == "ready"


def test_resolve_model_path_finds_unindexed_directory(tmp_path):
    models_dir = tmp_path / "models"
    model_dir = models_dir / "ov-distilbert-squad"
    model_dir.mkdir(parents=True, exist_ok=True)
    xml_path = model_dir / "openvino_model.xml"
    xml_path.write_text("<xml/>", encoding="utf-8")

    resolved, error = resolve_model_path(models_dir, "ov-distilbert-squad")

    assert error is None
    assert resolved == xml_path


def test_resolve_model_path_accepts_explicit_model_directory(tmp_path):
    models_dir = tmp_path / "models"
    explicit = tmp_path / "manual"
    explicit.mkdir(parents=True, exist_ok=True)
    xml_path = explicit / "openvino_model.xml"
    xml_path.write_text("<xml/>", encoding="utf-8")

    resolved, error = resolve_model_path(models_dir, str(explicit))

    assert error is None
    assert resolved == xml_path
