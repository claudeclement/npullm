"""Minimal end-to-end NPU smoke test for question answering with OpenVINO.

This script is intentionally independent from npullm's LLM engine and is used to
verify that the Intel NPU is operational for real model inference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openvino as ov
from transformers import AutoTokenizer

MODEL_DIR = Path.home() / ".npullm" / "models" / "ov-distilbert-squad"
MODEL_XML = MODEL_DIR / "openvino_model.xml"


def main() -> None:
    if not MODEL_XML.exists():
        raise SystemExit(
            f"Missing model at {MODEL_XML}. Export it first with: "
            "optimum-cli export openvino -m distilbert-base-cased-distilled-squad "
            f"--task question-answering {MODEL_DIR}"
        )

    core = ov.Core()
    if "NPU" not in core.available_devices:
        raise SystemExit(f"NPU not available. Devices: {core.available_devices}")

    model = core.read_model(str(MODEL_XML))

    # NPU plugin requires concrete (bounded) shapes for this model.
    reshape_map: dict[str, ov.PartialShape] = {}
    for inp in model.inputs:
        reshape_map[inp.get_any_name()] = ov.PartialShape([1, 384])
    model.reshape(reshape_map)

    compiled = core.compile_model(model, "NPU")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    question = "What is Intel AI Boost?"
    context = (
        "Intel AI Boost is the NPU integrated in Intel Core Ultra processors "
        "for efficient AI inference."
    )

    encoded = tokenizer(
        question,
        context,
        max_length=384,
        truncation=True,
        padding="max_length",
        return_tensors="np",
    )

    inputs: dict[str, np.ndarray] = {}
    for inp in compiled.inputs:
        name = inp.get_any_name()
        if name in encoded:
            arr = encoded[name]
        elif name == "token_type_ids" and "token_type_ids" not in encoded:
            arr = np.zeros_like(encoded["input_ids"], dtype=np.int64)
        else:
            arr = encoded["input_ids"]
        inputs[name] = arr.astype(np.int64)

    outputs = compiled(inputs)
    values = list(outputs.values())
    if len(values) < 2:
        raise RuntimeError(f"Unexpected outputs: {list(outputs.keys())}")

    start_logits = values[0][0]
    end_logits = values[1][0]
    start = int(np.argmax(start_logits))
    end = int(np.argmax(end_logits))
    if end < start:
        end = start

    answer_ids = encoded["input_ids"][0][start : end + 1]
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

    print("compiled_device=NPU")
    print(f"question={question}")
    print(f"answer={answer}")


if __name__ == "__main__":
    main()
