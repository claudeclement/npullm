import json

from npullm.cli import _is_qa_model


def test_is_qa_model_true_for_question_answering_arch(tmp_path):
    model_dir = tmp_path / "ov-distilbert-squad"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_xml = model_dir / "openvino_model.xml"
    model_xml.write_text("<xml/>", encoding="utf-8")
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["DistilBertForQuestionAnswering"]}),
        encoding="utf-8",
    )

    assert _is_qa_model(model_xml) is True


def test_is_qa_model_false_without_qa_markers(tmp_path):
    model_dir = tmp_path / "tinyllama"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_xml = model_dir / "openvino_model.xml"
    model_xml.write_text("<xml/>", encoding="utf-8")
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"]}),
        encoding="utf-8",
    )

    assert _is_qa_model(model_xml) is False
