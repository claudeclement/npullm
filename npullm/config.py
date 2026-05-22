"""
Configuration module for npullm.

Handles loading, validation, and persistence of configuration
for the NPU LLM inference engine.
"""

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class NPUConfig:
    """NPU-specific inference configuration."""
    device: str = "NPU"           # NPU, GPU, or CPU fallback
    num_threads: int = 0           # 0 = auto-detect
    num_requests: int = 4          # concurrent requests
    max_batch_size: int = 1        # NPU works best with batch=1
    cache_dir: str = ""            # compiled model cache
    throughput: str = "LATENCY"    # LATENCY or THROUGHPUT
    precision: str = "FP32"        # FP32, FP16, INT8 (NPU dependent)
    enable_dynamic_shapes: bool = True


@dataclass
class ServerConfig:
    """API server configuration."""
    host: str = "127.0.0.1"
    port: int = 8188
    workers: int = 1
    max_concurrent: int = 8
    timeout: int = 300             # request timeout in seconds
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    api_key: Optional[str] = None  # optional auth


@dataclass
class ModelConfig:
    """Model repository configuration."""
    models_dir: str = ""           # defaults to ~/.npullm/models
    download_dir: str = ""         # defaults to ~/.npullm/downloads
    cache_dir: str = ""            # defaults to ~/.npullm/cache
    default_format: str = "FP16"   # FP32, FP16, INT8
    auto_convert: bool = True      # auto-convert GGUF to OpenVINO IR
    max_model_size_gb: float = 64.0
    allowed_quantizations: list[str] = field(
        default_factory=lambda: ["FP32", "FP16", "INT8", "INT4"]
    )


@dataclass
class AppConfig:
    """Top-level application configuration."""
    npu: NPUConfig = field(default_factory=NPUConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    log_level: str = "INFO"
    log_file: Optional[str] = None


# Default config file path
DEFAULT_CONFIG_DIR = Path.home() / ".npullm"
DEFAULT_CONFIG_FILE = DEFAULT_CONFIG_DIR / "config.json"


def _resolve_path(p: str) -> str:
    """Resolve a config path, expanding ~ and using defaults for empty strings."""
    if not p:
        return ""
    return str(Path(p).expanduser().resolve())


def _resolve_default_paths(cfg: AppConfig) -> AppConfig:
    """Fill in default paths for empty config values."""
    base = DEFAULT_CONFIG_DIR
    if not cfg.models.models_dir:
        cfg.models.models_dir = str(base / "models")
    if not cfg.models.download_dir:
        cfg.models.download_dir = str(base / "downloads")
    if not cfg.models.cache_dir:
        cfg.models.cache_dir = str(base / "cache")
    cfg.models.models_dir = _resolve_path(cfg.models.models_dir)
    cfg.models.download_dir = _resolve_path(cfg.models.download_dir)
    cfg.models.cache_dir = _resolve_path(cfg.models.cache_dir)
    return cfg


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Load configuration from JSON file or create defaults."""
    config_path = path or DEFAULT_CONFIG_FILE
    if config_path.exists():
        with open(config_path, "r") as f:
            data = json.load(f)
        npu_data = data.get("npu", {})
        server_data = data.get("server", {})
        models_data = data.get("models", {})
        cfg = AppConfig(
            npu=NPUConfig(**npu_data) if isinstance(npu_data, dict) else NPUConfig(),
            server=ServerConfig(**server_data) if isinstance(server_data, dict) else ServerConfig(),
            models=ModelConfig(**models_data) if isinstance(models_data, dict) else ModelConfig(),
            log_level=data.get("log_level", "INFO"),
            log_file=data.get("log_file"),
        )
    else:
        cfg = AppConfig()
    return _resolve_default_paths(cfg)


def save_config(cfg: AppConfig, path: Optional[Path] = None) -> Path:
    """Save configuration to JSON file."""
    config_path = path or DEFAULT_CONFIG_FILE
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    return config_path


def ensure_directories(cfg: Optional[AppConfig] = None) -> None:
    """Create all required directories."""
    if cfg is None:
        cfg = load_config()
    dirs = [
        cfg.models.models_dir,
        cfg.models.download_dir,
        cfg.models.cache_dir,
        DEFAULT_CONFIG_DIR,
    ]
    for d in dirs:
        if d:
            Path(d).mkdir(parents=True, exist_ok=True)
