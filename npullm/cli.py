"""
CLI interface for npullm - Intel NPU LLM inference engine.

Command-line interface similar to ollama for managing and running
LLMs on Intel NPU hardware. Works standalone (no server required)
or can optionally start an API server.

Usage:
    npullm run --model <name> --prompt "text"
    npullm chat --model <name>
    npullm list
    npullm pull <name>
    npullm serve
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Default config paths
DEFAULT_CONFIG_DIR = Path.home() / ".npullm"
DEFAULT_MODEL_DIR = DEFAULT_CONFIG_DIR / "models"
DEFAULT_CONFIG_FILE = DEFAULT_CONFIG_DIR / "config.json"


def _expand_user_path(path_value: str | Path) -> Path:
    """Expand a path that may contain '~' to the current user's home."""
    return Path(path_value).expanduser()


def load_config() -> dict:
    """Load configuration from ~/.npullm/config.json."""
    config_file = _expand_user_path(os.environ.get("NPULLM_CONFIG", str(DEFAULT_CONFIG_FILE)))
    if config_file.exists():
        with open(config_file, "r") as f:
            return json.load(f)
    # Default config
    return {
        "models": {
            "models_dir": str(DEFAULT_MODEL_DIR),
        },
        "server": {
            "host": "127.0.0.1",
            "port": 8188,
        },
        "npu": {
            "device": "NPU",
        },
    }


def get_model_index(model_dir: Path) -> dict:
    """Load the model index from the models directory."""
    index_path = model_dir / ".index.json"
    if index_path.exists():
        with open(index_path, "r") as f:
            return json.load(f)
    return {}


def _discover_unindexed_models(model_dir: Path, known_names: set[str]) -> list[dict]:
    """Discover OpenVINO model folders that are not present in the index."""
    discovered = []
    if not model_dir.exists():
        return discovered

    for child in model_dir.iterdir():
        if not child.is_dir() or child.name in known_names:
            continue
        xml_path = child / "openvino_model.xml"
        if not xml_path.exists():
            continue
        size_bytes = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
        discovered.append(
            {
                "name": child.name,
                "format": "openvino",
                "size_gb": size_bytes / (1024**3),
                "quantization": "unknown",
                "parameters": "unknown",
                "architecture": "unknown",
                "status": "ready",
                "path": str(child),
            }
        )
    return discovered


def resolve_model_path(model_dir: Path, model_name: str) -> tuple[Path, str | None]:
    """Resolve a model XML path by name or explicit directory path.

    Returns:
        tuple[xml_path, error_message]
    """
    index = get_model_index(model_dir)
    meta = index.get(model_name)

    if meta:
        model_path = meta.get("model_dir") or str(model_dir / model_name)
        model_path = _expand_user_path(model_path)
        xml_path = model_path / "openvino_model.xml"
        if xml_path.exists():
            return xml_path, None

    # Fallback: allow models exported directly into models_dir without index entry.
    direct_path = model_dir / model_name
    direct_xml = direct_path / "openvino_model.xml"
    if direct_xml.exists():
        return direct_xml, None

    # Fallback: if caller passed a direct directory path as model name.
    candidate_path = _expand_user_path(model_name)
    candidate_xml = candidate_path / "openvino_model.xml"
    if candidate_xml.exists():
        return candidate_xml, None

    return Path(), f"Model '{model_name}' not found."


def _is_qa_model(model_xml: Path) -> bool:
    """Heuristically detect if a model directory contains an extractive QA model."""
    model_cfg = model_xml.parent / "config.json"
    if not model_cfg.exists():
        return False
    try:
        with open(model_cfg, "r") as f:
            cfg = json.load(f)
        archs = cfg.get("architectures", [])
        if any("QuestionAnswering" in str(a) for a in archs):
            return True
        if cfg.get("finetuning_task") == "question-answering":
            return True
        return False
    except Exception:
        return False


def _run_qa_chat(model_xml: Path, model_name: str, device: str, max_length: int = 384) -> None:
    """Run interactive QA loop for static-shape OpenVINO QA models."""
    import numpy as np
    import openvino as ov
    from transformers import AutoTokenizer

    model_dir = model_xml.parent

    print(f"Loading QA model: {model_name}...")
    print(f"  Device: {device}")
    print("-" * 60)

    try:
        core = ov.Core()
        model = core.read_model(str(model_xml))

        # NPU plugin requires bounded/static sequence dimensions.
        reshape_map = {}
        for inp in model.inputs:
            reshape_map[inp.get_any_name()] = ov.PartialShape([1, max_length])
        model.reshape(reshape_map)

        compiled = core.compile_model(model, device)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    except Exception as e:
        print(f"Error loading QA model: {e}", file=sys.stderr)
        sys.exit(1)

    print("QA chat mode detected.")
    print("Enter context once, then ask questions.")
    print("Commands: /context (change context), /show (show current context), quit/exit")
    print()

    try:
        context = input("Context: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return

    if not context:
        context = (
            "Intel AI Boost is the NPU integrated in Intel Core Ultra processors "
            "for efficient AI inference."
        )
        print("Using default context.")
        print()

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower() in ("quit", "exit", "q"):
            break
        if question == "/context":
            try:
                new_context = input("New context: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if new_context:
                context = new_context
            continue
        if question == "/show":
            print(f"Context: {context}")
            continue
        if not question:
            continue

        encoded = tokenizer(
            question,
            context,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="np",
        )

        inputs = {}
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
            print("Assistant: Unable to decode answer (unexpected outputs)")
            continue

        start_logits = values[0][0]
        end_logits = values[1][0]
        start_idx = int(np.argmax(start_logits))
        end_idx = int(np.argmax(end_logits))
        if end_idx < start_idx:
            end_idx = start_idx

        answer_ids = encoded["input_ids"][0][start_idx:end_idx + 1]
        answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

        if not answer:
            answer = "(no confident span found)"
        print(f"Assistant: {answer}")
        print("-" * 60)


def get_available_models(model_dir: Path) -> list:
    """Get list of available models from the index."""
    index = get_model_index(model_dir)
    models = []
    for name, meta in index.items():
        model_path = meta.get("model_dir")
        if not model_path:
            model_path = str(model_dir / name)
        model_path = str(_expand_user_path(model_path))
        # Check if model files exist
        xml_path = Path(model_path) / "openvino_model.xml"
        if xml_path.exists():
            models.append({
                "name": name,
                "format": meta.get("format", "openvino"),
                "size_gb": meta.get("size_bytes", 0) / (1024**3),
                "quantization": meta.get("quantization", "FP16"),
                "parameters": meta.get("parameters", "unknown"),
                "architecture": meta.get("architecture", "unknown"),
                "status": meta.get("status", "unknown"),
                "path": model_path,
            })
    models.extend(_discover_unindexed_models(model_dir, set(index.keys())))
    models.sort(key=lambda m: m["name"])
    return models


def cmd_run(args):
    """Run inference directly with OpenVINO (no server needed)."""
    from npullm.inference import NPUInferenceEngine

    model_name = args.model
    prompt = args.prompt
    max_tokens = args.max_tokens or 256
    temperature = args.temperature if args.temperature is not None else 0.7
    device = args.device or "NPU"

    # Load config
    config = load_config()
    model_dir = _expand_user_path(config.get("models", {}).get("models_dir", str(DEFAULT_MODEL_DIR)))

    xml_path, error = resolve_model_path(model_dir, model_name)
    if error:
        print(f"Error: {error}", file=sys.stderr)
        print("Run 'npullm list' to see available models.", file=sys.stderr)
        sys.exit(1)

    model_path = str(xml_path.parent)

    print(f"Loading model: {model_name}")
    print(f"  Model path: {model_path}")
    print(f"  Device: {device}")
    print(f"  Prompt: {prompt}")
    print("-" * 60)

    # Create engine and load model
    engine = NPUInferenceEngine(config)
    try:
        engine.load_model(str(xml_path), device=device)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)

    # Run inference
    try:
        result_text = ""
        for chunk in engine.generate(  # type: ignore[union-attr]
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        ):
            if chunk.get("text"):
                result_text += chunk["text"]
        print(result_text)
    except Exception as e:
        print(f"Error during inference: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_chat(args):
    """Interactive chat mode."""
    from npullm.inference import NPUInferenceEngine

    model_name = args.model
    device = args.device or "NPU"

    # Load config
    config = load_config()
    model_dir = _expand_user_path(config.get("models", {}).get("models_dir", str(DEFAULT_MODEL_DIR)))

    xml_path, error = resolve_model_path(model_dir, model_name)
    if error:
        print(f"Error: {error}", file=sys.stderr)
        print("Run 'npullm list' to see available models.", file=sys.stderr)
        sys.exit(1)

    if _is_qa_model(xml_path):
        _run_qa_chat(xml_path, model_name, device=device)
        return

    print(f"Loading model: {model_name}...")
    print(f"  Device: {device}")
    print("-" * 60)
    print("Type your messages. Type 'quit' or 'exit' to stop.")
    print()

    # Create engine and load model
    engine = NPUInferenceEngine(config)
    try:
        engine.load_model(str(xml_path), device=device)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)

    # Chat loop
    history = []
    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.strip().lower() in ("quit", "exit", "q"):
            break

        if not user_input.strip():
            continue

        # Build conversation prompt
        if history:
            full_prompt = "\n".join(history) + "\n" + user_input
        else:
            full_prompt = user_input

        print("\nAssistant: ", end="", flush=True)

        try:
            result_text = ""
            for chunk in engine.generate(  # type: ignore[union-attr]
                prompt=full_prompt,
                max_tokens=256,
                temperature=0.7,
            ):
                if chunk.get("text"):
                    result_text += chunk["text"]
            print(result_text)
            print("-" * 60)
            print()

            # Update history (keep last 10 exchanges)
            history.append(f"You: {user_input}")
            if len(history) > 20:
                history = history[-20:]

        except Exception as e:
            print(f"\nError: {e}", file=sys.stderr)
            print()


def cmd_list(args):
    """List all available models."""
    config = load_config()
    model_dir = _expand_user_path(config.get("models", {}).get("models_dir", str(DEFAULT_MODEL_DIR)))

    models = get_available_models(model_dir)

    if not models:
        print("No models found. Run 'npullm pull <name>' to download a model.")
        return

    if args.json:
        print(json.dumps(models, indent=2))
        return

    # Table format
    print(f"{'NAME':<25} {'SIZE':>8} {'QUANT':>8} {'PARAMS':>8} {'ARCH':<15} {'STATUS':>8}")
    print("-" * 75)
    for m in models:
        size = m.get("size_gb", 0)
        if size >= 1:
            size_str = f"{size:.1f}GB"
        else:
            size_str = f"{size * 1024:.0f}MB"
        print(f"{m['name']:<25} {size_str:>8} {m['quantization']:>8} {m['parameters']:>8} {m['architecture']:<15} {m['status']:>8}")


def cmd_pull(args):
    """Pull (download) a model using optimum-cli."""
    name = args.name
    config = load_config()
    model_dir = _expand_user_path(config.get("models", {}).get("models_dir", str(DEFAULT_MODEL_DIR)))

    print(f"Pulling model: {name}...")

    # Check if already downloaded
    index = get_model_index(model_dir)
    if name in index:
        print(f"Model '{name}' is already in the index.")
        meta = index[name]
        model_path = meta.get("model_dir", str(model_dir / name))
        xml_path = Path(model_path) / "openvino_model.xml"
        if xml_path.exists():
            print(f"  Model files found at: {model_path}")
            print(f"  Status: {meta.get('status', 'unknown')}")
            return

    # Download from HuggingFace using optimum-cli
    repo_map = {
        "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "qwen2.5": "Qwen/Qwen2.5-1.5B-Instruct",
        "phi3mini": "microsoft/Phi-3-mini-4k-instruct",
    }

    repo_id = repo_map.get(name, name)
    output_dir = model_dir / name

    print(f"  Repository: {repo_id}")
    print(f"  Output: {output_dir}")
    print()

    try:
        result = subprocess.run(
            [
                "optimum-cli", "export", "openvino",
                "--model", repo_id,
                str(output_dir),
                "--task", "text-generation-with-past",
                "--disable-stateful",
            ],
            capture_output=True,
            text=True,
            timeout=1800,  # 30 min max
        )

        if result.returncode != 0:
            print("Error during conversion:", file=sys.stderr)
            print(result.stderr, file=sys.stderr)
            sys.exit(1)

        print(f"\nModel '{name}' downloaded and converted successfully!")
        print(f"  Path: {output_dir}")

        # Update index
        size_bytes = sum(
            f.stat().st_size
            for f in output_dir.rglob("*")
            if f.is_file()
        )
        index[name] = {
            "name": name,
            "repo_id": repo_id,
            "format": "openvino",
            "size_bytes": size_bytes,
            "downloaded_at": time.time(),
            "converted_at": time.time(),
            "npu_ready": True,
            "quantization": "FP16",
            "parameters": "unknown",
            "architecture": name,
            "status": "ready",
        }
        index_path = model_dir / ".index.json"
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)
        print("  Index updated.")

    except subprocess.TimeoutExpired:
        print("Error: Model download timed out (30 min limit).", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_serve(args):
    """Start the API server."""
    from npullm.config import load_config as load_app_config
    from npullm.server import run_server

    config = load_app_config()

    host = args.host or config.server.host
    port = args.port or config.server.port

    print("Starting npullm server...")
    print(f"  API URL: http://{host}:{port}")
    print(f"  Model directory: {config.models.models_dir}")
    print(f"  Device: {config.npu.device}")
    print()
    print("Press Ctrl+C to stop")
    print()

    run_server(config, host, port)


def cmd_npu_smoke(args):
    """Run a minimal end-to-end NPU question-answer smoke test."""
    import numpy as np
    import openvino as ov
    from transformers import AutoTokenizer

    model_dir = _expand_user_path(args.model_dir) if args.model_dir else (Path.home() / ".npullm" / "models" / "ov-distilbert-squad")
    model_xml = model_dir / "openvino_model.xml"

    if not model_xml.exists():
        print(f"Error: Missing model at {model_xml}", file=sys.stderr)
        print("Export it with:", file=sys.stderr)
        print(
            "  optimum-cli export openvino -m distilbert-base-cased-distilled-squad "
            f"--task question-answering {model_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        core = ov.Core()
        devices = core.available_devices
        print(f"Available devices: {devices}")
        if "NPU" not in devices:
            print("Error: NPU is not available in OpenVINO runtime.", file=sys.stderr)
            sys.exit(1)

        model = core.read_model(str(model_xml))

        # NPU plugin requires concrete input shapes for this QA model.
        reshape_map = {}
        for inp in model.inputs:
            reshape_map[inp.get_any_name()] = ov.PartialShape([1, args.max_length])
        model.reshape(reshape_map)

        compiled = core.compile_model(model, "NPU")

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        encoded = tokenizer(
            args.question,
            args.context,
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="np",
        )

        inputs = {}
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
            print(f"Error: Unexpected output tensors: {list(outputs.keys())}", file=sys.stderr)
            sys.exit(1)

        start_logits = values[0][0]
        end_logits = values[1][0]
        start_idx = int(np.argmax(start_logits))
        end_idx = int(np.argmax(end_logits))
        if end_idx < start_idx:
            end_idx = start_idx

        answer_ids = encoded["input_ids"][0][start_idx:end_idx + 1]
        answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

        print("compiled_device=NPU")
        print(f"question={args.question}")
        print(f"answer={answer}")

    except Exception as e:
        print(f"NPU smoke test failed: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        prog="npullm",
        description="Intel NPU LLM inference engine (Ollama-compatible)",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # run command
    run_parser = subparsers.add_parser("run", help="Run inference on a prompt")
    run_parser.add_argument("--model", "-m", required=True, help="Model name")
    run_parser.add_argument("--prompt", "-p", required=True, help="Input prompt")
    run_parser.add_argument("--max-tokens", "-n", type=int, default=256, help="Max tokens to generate")
    run_parser.add_argument("--temperature", "-t", type=float, default=0.7, help="Sampling temperature")
    run_parser.add_argument("--device", "-d", default=None, help="Device to use (NPU, CPU)")

    # chat command
    chat_parser = subparsers.add_parser("chat", help="Interactive chat mode")
    chat_parser.add_argument("--model", "-m", required=True, help="Model name")
    chat_parser.add_argument("--device", "-d", default=None, help="Device to use (NPU, CPU)")

    # list command
    list_parser = subparsers.add_parser("list", help="List available models")
    list_parser.add_argument("--json", action="store_true", help="Output as JSON")

    # pull command
    pull_parser = subparsers.add_parser("pull", help="Download a model")
    pull_parser.add_argument("name", help="Model name or HuggingFace repo")

    # serve command
    serve_parser = subparsers.add_parser("serve", help="Start API server")
    serve_parser.add_argument("--host", default=None, help="Server host")
    serve_parser.add_argument("--port", "-p", type=int, default=None, help="Server port")

    # npu-smoke command
    smoke_parser = subparsers.add_parser("npu-smoke", help="Run end-to-end NPU QA smoke test")
    smoke_parser.add_argument(
        "--model-dir",
        default=None,
        help="Path to OpenVINO QA model directory (default: ~/.npullm/models/ov-distilbert-squad)",
    )
    smoke_parser.add_argument(
        "--question",
        default="What is Intel AI Boost?",
        help="Question to ask in the smoke test",
    )
    smoke_parser.add_argument(
        "--context",
        default="Intel AI Boost is the NPU integrated in Intel Core Ultra processors for efficient AI inference.",
        help="Context paragraph used for extractive QA",
    )
    smoke_parser.add_argument(
        "--max-length",
        type=int,
        default=384,
        help="Tokenizer and model sequence length used for static NPU reshape",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Setup logging
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Dispatch to command handler
    commands = {
        "run": cmd_run,
        "chat": cmd_chat,
        "list": cmd_list,
        "pull": cmd_pull,
        "serve": cmd_serve,
        "npu-smoke": cmd_npu_smoke,
    }

    handler = commands.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
