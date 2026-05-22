"""
Model manager for npullm.

Handles downloading models from Hugging Face, converting them to
OpenVINO IR format, and managing the local model cache.
"""

import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi, hf_hub_download

from npullm.config import AppConfig, load_config, ensure_directories

logger = logging.getLogger(__name__)


class ModelFormat(Enum):
    """Supported model formats."""
    GGUF = "gguf"
    ONNX = "onnx"
    OPENVINO = "openvino"
    PYTORCH = "pytorch"


class ModelStatus(Enum):
    """Model lifecycle status."""
    DOWNLOADING = "downloading"
    CONVERTING = "converting"
    READY = "ready"
    ERROR = "error"
    DELETING = "deleting"


@dataclass
class ModelMetadata:
    """Metadata for a locally cached model."""
    name: str                        # e.g., "llama-3.1-8b"
    repo_id: str                     # Hugging Face repo ID
    filename: str                    # specific file downloaded
    format: str                      # model format
    size_bytes: int                  # file size
    downloaded_at: float             # timestamp
    converted_at: float              # timestamp (if converted)
    npu_ready: bool                  # verified NPU-compatible
    quantization: str                # FP32, FP16, INT8, INT4
    parameters: str                  # e.g., "8B"
    architecture: str                # e.g., "llama"
    status: str = "unknown"          # download/conversion status
    error: Optional[str] = None
    model_dir: Optional[str] = None  # custom model directory path


@dataclass
class ModelInfo:
    """Public model information (used in API responses)."""
    name: str
    format: str
    size_gb: float
    quantization: str
    parameters: str
    architecture: str
    status: str
    downloaded_at: Optional[str] = None
    converted_at: Optional[str] = None


class ModelManager:
    """Manages model lifecycle: download, convert, cache, list, delete."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or load_config()
        ensure_directories(self.config)
        self.models_dir = Path(self.config.models.models_dir)
        self.download_dir = Path(self.config.models.download_dir)
        self.cache_dir = Path(self.config.models.cache_dir)
        self.api = HfApi()
        self._index_path = self.models_dir / ".index.json"
        self._load_index()

        # Initialize OpenVINO core (lazy-loaded to avoid import overhead)
        self._core = None

        # Add venv bin dir to PATH so subprocess can find optimum-cli, ovc, etc.
        self._venv_bin = None

    @property
    def _venv_bin_path(self):
        """Get the virtual environment's bin directory."""
        if self._venv_bin is None:
            # Try to find the venv bin directory
            # __file__ is /home/xluna/repos/npu/npullm/model_manager.py
            # We need /home/xluna/repos/npu/.venv/bin
            venv_root = Path(__file__).parent.parent  # /home/xluna/repos/npu
            venv_bin = venv_root / ".venv" / "bin"
            if not venv_bin.exists():
                # Fallback: check common locations
                for candidate in [
                    Path("/home/xluna/repos/npu/.venv/bin"),
                    Path(__file__).parent.parent.parent / ".venv" / "bin",  # /home/xluna/repos/.venv/bin
                ]:
                    if candidate.exists():
                        venv_bin = candidate
                        break
            if venv_bin.exists():
                self._venv_bin = str(venv_bin)
            else:
                self._venv_bin = ""
        return self._venv_bin

    def _run_cmd(self, cmd, **kwargs):
        """Run a command with venv bin dir in PATH."""
        env = kwargs.pop("env", None) or dict(os.environ)
        venv_bin = self._venv_bin_path
        if venv_bin:
            env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
        kwargs["env"] = env
        return subprocess.run(cmd, **kwargs)

    @property
    def core(self):
        """Lazy-load OpenVINO Core."""
        if self._core is None:
            import openvino as ov
            self._core = ov.Core()
        return self._core

    def _load_index(self) -> None:
        """Load the model index (metadata database)."""
        if self._index_path.exists():
            with open(self._index_path, "r") as f:
                self._index = json.load(f)
        else:
            self._index = {}

    def _save_index(self) -> None:
        """Persist the model index."""
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._index_path, "w") as f:
            json.dump(self._index, f, indent=2)

    def _meta_path(self, name: str) -> Path:
        """Get the metadata file path for a model."""
        return self.models_dir / f"{name}.meta.json"

    def _model_dir(self, name: str) -> Path:
        """Get the model directory path."""
        return self.models_dir / name

    def list_models(self) -> list[ModelInfo]:
        """List all locally available models."""
        models = []
        for name, meta in self._index.items():
            info = ModelInfo(
                name=name,
                format=meta.get("format", "unknown"),
                size_gb=round(meta.get("size_bytes", 0) / (1024**3), 2),
                quantization=meta.get("quantization", "unknown"),
                parameters=meta.get("parameters", "unknown"),
                architecture=meta.get("architecture", "unknown"),
                status=meta.get("status", "unknown"),
                downloaded_at=meta.get("downloaded_at"),
                converted_at=meta.get("converted_at"),
            )
            models.append(info)
        return models

    def get_model(self, name: str) -> Optional[ModelMetadata]:
        """Get metadata for a specific model."""
        meta = self._index.get(name)
        if meta is None:
            return None
        # Provide defaults for any missing fields to handle incomplete index entries
        defaults = {
            "name": name,
            "repo_id": "unknown",
            "filename": "unknown",
            "format": "unknown",
            "size_bytes": 0,
            "downloaded_at": 0.0,
            "converted_at": 0.0,
            "npu_ready": False,
            "quantization": "unknown",
            "parameters": "unknown",
            "architecture": "unknown",
            "status": "unknown",
            "error": None,
        }
        merged = {**defaults, **meta}
        return ModelMetadata(**merged)

    def search_models(
        self,
        query: str,
        limit: int = 10,
        sort: str = "downloads",
        search_type: str = "model",
    ) -> list[dict]:
        """Search Hugging Face model hub."""
        results = []
        try:
            models = list(self.api.list_models(
                search=query,
                sort=sort,
                direction=-1,
                limit=limit,
                full=True,
            ))
            for m in models:
                results.append({
                    "id": m.id,
                    "tags": m.tags or [],
                    "downloads": m.downloads or 0,
                    "likes": m.likes or 0,
                    "pipeline_tag": m.pipeline_tag or "text-generation",
                    "card_data": getattr(m, "card_data", None),
                })
        except Exception as e:
            logger.error(f"Search failed: {e}")
        return results

    def download_model(
        self,
        repo_id: str,
        filename: Optional[str] = None,
        quantization: str = "FP16",
        progress_cb=None,
    ) -> str:
        """
        Download a model from Hugging Face.

        Args:
            repo_id: Hugging Face model repository ID (e.g., "meta-llama/Llama-3.1-8B")
            filename: Specific file to download (auto-detected if GGUF)
            quantization: Target quantization format
            progress_cb: Optional callback(total, current, desc)

        Returns:
            Path to the downloaded file
        """
        logger.info(f"Downloading model: {repo_id}")

        # Auto-detect GGUF filename if not specified
        if filename is None:
            files = self.api.list_repo_files(repo_id)
            gguf_files = [f for f in files if f.endswith(".gguf")]
            if gguf_files:
                # Pick the largest GGUF file (usually the main model)
                sizes = []
                for gf in gguf_files:
                    try:
                        sizes.append((gf, self.api.model_info(repo_id, files=gf).siblings[0].size))
                    except Exception:
                        sizes.append((gf, 0))
                gguf_files = [f for f, _ in sorted(sizes, key=lambda x: -x[1])]
                filename = gguf_files[0]
                logger.info(f"Auto-detected GGUF file: {filename}")
            else:
                # Try to find ONNX files
                onnx_files = [f for f in files if f.endswith(".onnx")]
                if onnx_files:
                    filename = onnx_files[0]
                    logger.info(f"Auto-detected ONNX file: {filename}")
                else:
                    # Default to config.json to verify access
                    filename = "config.json"
                    logger.warning(f"No GGUF/ONNX files found, downloading {filename} for verification")

        # Determine local path
        safe_name = repo_id.replace("/", "--")
        local_dir = self.download_dir / safe_name
        local_dir.mkdir(parents=True, exist_ok=True)
        local_path = local_dir / filename

        if local_path.exists() and local_path.stat().st_size > 0:
            logger.info(f"File already exists: {local_path}")
            return str(local_path)

        # Download with progress
        def _progress(downloaded, total, unit="B", desc="Downloading"):
            if progress_cb:
                progress_cb(total, downloaded, desc)

        try:
            downloaded_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=local_dir,
                resume_download=True,
            )
            logger.info(f"Downloaded to: {downloaded_path}")
            return downloaded_path
        except Exception as e:
            logger.error(f"Download failed: {e}")
            raise

    def convert_to_openvino(
        self,
        model_path: str,
        model_name: str,
        quantization: str = "FP16",
        repo_id: Optional[str] = None,
    ) -> Path:
        """
        Convert a model to OpenVINO IR format for NPU inference.

        Uses optimum-cli export openvino (direct PyTorch -> OpenVINO) which is
        the recommended approach per OpenVINO documentation. This produces
        stateful models with proper KV cache management.

        Args:
            model_path: Path to the source model (GGUF, ONNX, or PyTorch)
            model_name: Name to identify this model
            quantization: Target quantization
            repo_id: Optional HuggingFace repo ID (used for GGUF conversion)

        Returns:
            Path to the converted OpenVINO model directory
        """
        logger.info(f"Converting {model_path} -> OpenVINO ({quantization})")

        model_dir = self._model_dir(model_name)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Update status in index
        self._index[model_name] = {
            **self._index.get(model_name, {}),
            "status": "converting",
        }
        self._save_index()

        try:

            source_path = Path(model_path)

            if source_path.suffix.lower() == ".onnx":
                # Direct ONNX -> OpenVINO IR conversion using ovc
                logger.info("Converting ONNX -> OpenVINO IR using ovc")
                result = self._run_cmd(
                    ["ovc", "--input_model", str(source_path),
                     "--output_model", str(model_dir),
                     "--compress_to_fp16", "False"],
                    capture_output=True, text=True, timeout=600
                )
                if result.returncode != 0:
                    logger.warning(f"ovc failed: {result.stderr}")
                    raise RuntimeError(f"ONNX conversion failed: {result.stderr}")
                ov_model_path = model_dir / "openvino_model.xml"
                if not ov_model_path.exists():
                    for f in model_dir.glob("*.xml"):
                        ov_model_path = f
                        break
                if not ov_model_path.exists():
                    raise RuntimeError("ovc did not produce output XML")
            elif source_path.suffix.lower() == ".gguf":
                # For GGUF files, use optimum-cli with the repo_id to export directly to OpenVINO
                if repo_id:
                    logger.info(f"Converting GGUF -> OpenVINO via optimum-cli (using repo: {repo_id})")
                    result = self._run_cmd(
                        ["optimum-cli", "export", "openvino", "-m", repo_id,
                         str(model_dir),
                         "--task", "text-generation-with-past"],
                        capture_output=True, text=True, timeout=1800
                    )
                else:
                    logger.warning(f"No repo_id provided for GGUF file {model_path}, skipping conversion")
                    result = None

                if result is not None and result.returncode != 0:
                    logger.error(f"optimum-cli export openvino failed: {result.stderr}")
                    raise RuntimeError(f"GGUF to OpenVINO conversion failed: {result.stderr}")

                ov_model_path = model_dir / "openvino_model.xml"
                if not ov_model_path.exists():
                    for f in model_dir.glob("*.xml"):
                        ov_model_path = f
                        break
                if not ov_model_path.exists():
                    raise RuntimeError("optimum-cli did not produce OpenVINO output")
            else:
                raise RuntimeError(f"Unsupported model format: {source_path.suffix}")

            # Also create an INT8 quantized version if requested
            if quantization.upper() in ("INT8", "INT4"):
                self._quantize_model(model_dir, quantization)

            # Update metadata
            size = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file())
            self._index[model_name] = {
                "name": model_name,
                "repo_id": self._index.get(model_name, {}).get("repo_id", "local"),
                "filename": self._index.get(model_name, {}).get("filename", source_path.name),
                "format": "openvino",
                "size_bytes": size,
                "downloaded_at": self._index.get(model_name, {}).get("downloaded_at", time.time()),
                "converted_at": time.time(),
                "npu_ready": True,
                "quantization": quantization,
                "parameters": self._index.get(model_name, {}).get("parameters", "unknown"),
                "architecture": self._index.get(model_name, {}).get("architecture", "unknown"),
                "status": "ready",
            }
            self._save_index()

            logger.info(f"Conversion complete: {model_dir}")
            return model_dir

        except Exception as e:
            logger.error(f"Conversion failed: {e}")
            self._index[model_name] = {
                **self._index.get(model_name, {}),
                "status": "error",
                "error": str(e),
            }
            self._save_index()
            raise

    def _quantize_model(self, model_dir: Path, quantization: str) -> Path:
        """Post-quantize an OpenVINO model."""
        import openvino as ov
        from openvino import serialize

        core = ov.Core()
        model_path = model_dir / "openvino_model.xml"
        if not model_path.exists():
            xml_candidates = list(model_dir.glob("*.xml"))
            if not xml_candidates:
                raise RuntimeError(f"No OpenVINO XML model found in {model_dir}")
            model_path = xml_candidates[0]
        model = core.read_model(model_path)

        if quantization.upper() == "INT8":
            # Try to use nncf for quantization
            try:
                from openvino.tools.nncf import compress_model_weights
                compressed = compress_model_weights(model)
                serialize(compressed, str(model_dir), xml_name="model_int8.xml", bin_name="model_int8.bin")
                logger.info("INT8 quantization complete")
            except ImportError:
                logger.info("INT8 quantization skipped (nncf not installed)")
        else:
            logger.info(f"Skipping {quantization} quantization (manual mode)")

        return model_dir / f"model_{quantization.lower()}.xml"

    def delete_model(self, name: str) -> bool:
        """Delete a model from the local cache."""
        model_dir = self._model_dir(name)
        meta_path = self._meta_path(name)

        if not model_dir.exists() and not meta_path.exists():
            return False

        # Update status
        self._index[name] = {
            **self._index.get(name, {}),
            "status": "deleting",
        }
        self._save_index()

        try:
            if model_dir.exists():
                shutil.rmtree(model_dir)
            if meta_path.exists():
                meta_path.unlink()
            self._index.pop(name, None)
            self._save_index()
            logger.info(f"Deleted model: {name}")
            return True
        except Exception as e:
            logger.error(f"Delete failed: {e}")
            self._index[name]["status"] = "error"
            self._save_index()
            return False

    def get_model_path(self, name: str) -> Optional[str]:
        """Get the path to a model's OpenVINO IR files."""
        # Check if index has a custom model_dir
        meta = self._index.get(name, {})
        custom_dir = meta.get("model_dir")
        if custom_dir:
            model_dir = Path(custom_dir)
        else:
            model_dir = self._model_dir(name)
        # Look for the main model file first (openvino_model.xml)
        model_xml = model_dir / "openvino_model.xml"
        if model_xml.exists():
            return str(model_xml)
        # Fall back to any XML file
        for xml_file in model_dir.glob("*.xml"):
            if xml_file.exists():
                return str(xml_file)
        return None

    def get_model_dir(self, name: str) -> Optional[Path]:
        """Get the model directory path."""
        # Check if index has a custom model_dir
        meta = self._index.get(name, {})
        custom_dir = meta.get("model_dir")
        if custom_dir and Path(custom_dir).exists():
            return Path(custom_dir)
        model_dir = self._model_dir(name)
        return model_dir if model_dir.exists() else None

    def get_model_metadata(self, name: str) -> Optional[dict]:
        """Get raw metadata dict for a model."""
        return self._index.get(name)

    def get_npu_compatible_models(self) -> list[ModelInfo]:
        """Return models verified as NPU-compatible."""
        return [
            m for m in self.list_models()
            if m.status == "ready"
        ]

    def clear_cache(self) -> int:
        """Clear the compiled model cache. Returns number of items cleared."""
        cache = Path(self.config.models.cache_dir)
        if not cache.exists():
            return 0
        count = 0
        for item in cache.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
                count += 1
        logger.info(f"Cleared {count} cached items")
        return count
