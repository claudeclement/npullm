"""
Ollama-compatible API server for npullm.

Provides a drop-in replacement for the Ollama API, serving LLM inference
on Intel NPU hardware via OpenVINO.
"""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from npullm.config import AppConfig, load_config, ensure_directories
from npullm.model_manager import ModelManager
from npullm.inference import NPUInferenceEngine, InferenceRequest

logger = logging.getLogger(__name__)


@dataclass
class ModelSession:
    """Tracks an active model session in memory."""
    engine: NPUInferenceEngine
    loaded_at: float = 0.0
    last_used: float = 0.0
    request_count: int = 0
    total_tokens: int = 0


@dataclass
class ServerState:
    """Global server state."""
    config: AppConfig
    model_manager: ModelManager
    models: dict[str, ModelSession] = field(default_factory=dict)
    max_concurrent: int = 8
    loading_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self):
        self.loading_lock = asyncio.Lock()


# Global state
_state: Optional[ServerState] = None


def get_state() -> ServerState:
    global _state
    if _state is None:
        raise RuntimeError("Server not initialized")
    return _state


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage server lifecycle."""
    global _state
    config = getattr(app.state, "cfg", None) or load_config()
    ensure_directories(config)
    _state = ServerState(
        config=config,
        model_manager=ModelManager(config),
    )
    logger.info("npullm server starting on %s:%d", config.server.host, config.server.port)
    yield
    # Cleanup
    for name, session in _state.models.items():
        session.engine.unload()
    _state.models.clear()
    logger.info("npullm server shut down")


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    """Create the FastAPI application."""
    cfg = config or load_config()
    app = FastAPI(
        title="npullm",
        description="Local LLM inference on Intel NPU (Ollama-compatible API)",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.cfg = cfg

    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Auth middleware
    if cfg.server.api_key:
        @app.middleware("http")
        async def auth_middleware(request: Request, call_next):
            if request.url.path != "/api/health" and request.url.path != "/api/version":
                api_key = request.headers.get("Authorization", "").replace("Bearer ", "")
                if api_key != cfg.server.api_key:
                    raise HTTPException(status_code=401, detail="Invalid API key")
            return await call_next(request)
        logger.info("API key authentication enabled")

    # ---- Health & Version ----

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    @app.get("/api/version")
    async def version():
        import npullm
        return {"version": npullm.__version__}

    # ---- Model Management ----

    @app.get("/api/tags")
    async def list_models():
        models = get_state().model_manager.list_models()
        return {"models": [m.__dict__ for m in models]}

    @app.post("/api/pull")
    async def pull_model(request: Request):
        """Pull (download) a model from Hugging Face."""
        body = await request.json()
        name = body.get("name", "")
        if not name:
            raise HTTPException(400, "Missing 'name' field")

        # Check if already available
        existing = get_state().model_manager.get_model(name)
        model_dir = get_state().model_manager.get_model_dir(name)
        if existing and getattr(existing, "status", None) == "ready" and model_dir and model_dir.exists():
            return {"status": "already exists"}

        # Map common model names to Hugging Face base repos (with config.json)
        # optimum-cli export openvino needs base repos for direct conversion
        repo_map = {
            "llama3.1": "meta-llama/Llama-3.1-8B-Instruct",
            "llama3.1:8b": "meta-llama/Llama-3.1-8B-Instruct",
            "llama3.1:70b": "meta-llama/Llama-3.1-70B-Instruct",
            "llama3.1:405b": "meta-llama/Llama-3.1-405B-Instruct",
            "mistral": "mistralai/Mistral-Nemo-Instruct-2407",
            "mistral:7b": "mistralai/Mistral-7B-Instruct-v0.3",
            "gemma2": "google/gemma-2-9b-it",
            "gemma2:2b": "google/gemma-2-2b-it",
            "gemma2:27b": "google/gemma-2-27b-it",
            "phi3": "microsoft/Phi-3-mini-4k-instruct",
            "phi3:3.8b": "microsoft/Phi-3-mini-4k-instruct",
            "qwen2.5": "Qwen/Qwen2.5-7B-Instruct",
            "qwen2.5:7b": "Qwen/Qwen2.5-7B-Instruct",
            "qwen2.5:14b": "Qwen/Qwen2.5-14B-Instruct",
            "qwen2.5:32b": "Qwen/Qwen2.5-32B-Instruct",
            "qwen2.5:1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
            "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "tinyllama:1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "llama3.2": "meta-llama/Llama-3.2-3B-Instruct",
            "llama3.2:1b": "meta-llama/Llama-3.2-1B-Instruct",
            "llama3.2:3b": "meta-llama/Llama-3.2-3B-Instruct",
            "deepseek-r1": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            "deepseek-r1:7b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            "deepseek-r1:14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            "deepseek-r1:32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            "llama3.3": "meta-llama/Llama-3.3-70B-Instruct",
            "llama3.3:70b": "meta-llama/Llama-3.3-70B-Instruct",
        }

        # Default to using the name as repo_id or look up
        repo_id = repo_map.get(name, name)

        # Download base model for ONNX conversion
        model_manager = get_state().model_manager

        logger.info(f"Pulling {name} -> {repo_id}")

        try:
            # Use optimum-cli to download and convert in one step
            model_dir = model_manager._model_dir(name)
            model_dir.mkdir(parents=True, exist_ok=True)

            logger.info(f"Converting {repo_id} -> OpenVINO (direct)")
            result = model_manager._run_cmd(
                ["optimum-cli", "export", "openvino", "-m", repo_id,
                 str(model_dir),
                 "--task", "text-generation-with-past"],
                capture_output=True, text=True, timeout=1800
            )

            if result.returncode != 0:
                logger.error(f"optimum-cli failed: {result.stderr}")
                raise RuntimeError(f"Model conversion failed: {result.stderr}")

            # Find the OpenVINO model
            ov_model_path = model_dir / "openvino_model.xml"
            if not ov_model_path.exists():
                for f in model_dir.glob("*.xml"):
                    ov_model_path = f
                    break

            if not ov_model_path.exists():
                raise RuntimeError("OpenVINO conversion did not produce output XML")

            # Update index
            size = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file())
            model_manager._index[name] = {
                "name": name,
                "repo_id": repo_id,
                "format": "openvino",
                "size_bytes": size,
                "downloaded_at": time.time(),
                "converted_at": time.time(),
                "npu_ready": True,
                "quantization": "FP16",
                "parameters": "unknown",
                "architecture": "unknown",
                "status": "ready",
            }
            model_manager._save_index()

            return {
                "status": "success",
                "model": name,
                "path": str(model_dir),
            }
        except Exception as e:
            logger.error(f"Pull failed: {e}")
            raise HTTPException(500, str(e))

    @app.post("/api/delete")
    async def delete_model(request: Request):
        """Delete a model."""
        body = await request.json()
        name = body.get("name", "")
        if not name:
            raise HTTPException(400, "Missing 'name' field")

        # Unload if loaded
        state = get_state()
        if name in state.models:
            state.models[name].engine.unload()
            del state.models[name]

        deleted = get_state().model_manager.delete_model(name)
        if not deleted:
            raise HTTPException(404, f"Model '{name}' not found")
        return {"status": "deleted"}

    @app.post("/api/show")
    async def show_model(request: Request):
        """Show model information."""
        body = await request.json()
        name = body.get("name", "")
        meta = get_state().model_manager.get_model_metadata(name)
        if not meta:
            raise HTTPException(404, f"Model '{name}' not found")
        return meta

    # ---- Inference ----

    @app.post("/api/generate")
    async def generate(request: Request):
        """Generate text (ollama generate endpoint)."""
        body = await request.json()
        model_name = body.get("model", "llama3.1")
        prompt = body.get("prompt", "")
        stream = body.get("stream", False)
        options = body.get("options", {})

        if not prompt:
            raise HTTPException(400, "Missing 'prompt' field")

        # Ensure model is loaded
        session = await _ensure_model_loaded(model_name)

        # Build inference request
        inf_request = InferenceRequest(
            model_name=model_name,
            prompt=prompt,
            max_tokens=options.get("num_predict", 256),
            temperature=options.get("temperature", 0.7),
            top_p=options.get("top_p", 0.9),
            top_k=options.get("top_k", 50),
            repeat_penalty=options.get("repeat_penalty", 1.1),
            stop=options.get("stop", []),
            stream=stream,
        )

        if stream:
            async def stream_generator():
                try:
                    async for result in _stream_generate(session.engine, inf_request):
                        response = {
                            "model": model_name,
                            "created_at": now_iso(),
                            "response": result.get("text", ""),
                            "done": result.get("done", False),
                            "total_duration": None,
                            "load_duration": None,
                            "prompt_eval_count": session.engine.stats.prompt_tokens if not result.get("done") else session.engine.stats.prompt_tokens,
                            "prompt_eval_duration": None,
                            "eval_count": session.engine.stats.tokens_generated if result.get("done") else 0,
                            "eval_duration": None,
                        }
                        yield f"{json.dumps(response)}\n"
                except Exception as e:
                    logger.error(f"Stream error: {e}")
                    error_resp = {"error": str(e)}
                    yield f"{json.dumps(error_resp)}\n"

            return StreamingResponse(stream_generator(), media_type="application/x-ndjson")
        else:
            try:
                full_text = ""
                tokens = []
                async for result in _stream_generate(session.engine, inf_request):
                    if not result.get("done"):
                        full_text += result.get("text", "")
                        tokens.append(result.get("token"))

                session.engine._stats.prompt_time = time.time() - session.engine._stats.prompt_time
                session.engine._stats.prompt_throughput = (
                    session.engine._stats.prompt_tokens / max(session.engine._stats.prompt_time, 0.001)
                )

                return {
                    "model": model_name,
                    "created_at": now_iso(),
                    "response": full_text,
                    "done": True,
                    "total_duration": int(session.engine._stats.total_time * 1e9),
                    "load_duration": int((time.time() - session.loaded_at) * 1e9),
                    "prompt_eval_count": session.engine._stats.prompt_tokens,
                    "prompt_eval_duration": int(session.engine._stats.prompt_time * 1e9),
                    "eval_count": session.engine._stats.tokens_generated,
                    "eval_duration": int(session.engine._stats.generation_time * 1e9),
                }
            except Exception as e:
                logger.error(f"Generate error: {e}")
                raise HTTPException(500, str(e))

    @app.post("/api/chat")
    async def chat(request: Request):
        """Chat completion (ollama chat endpoint)."""
        body = await request.json()
        model_name = body.get("model", "llama3.1")
        messages = body.get("messages", [])
        stream = body.get("stream", False)
        options = body.get("options", {})

        if not messages:
            raise HTTPException(400, "Missing 'messages' field")

        # Convert messages to a prompt (handle different formats)
        prompt = _build_prompt_from_messages(messages)

        # Ensure model is loaded
        session = await _ensure_model_loaded(model_name)

        inf_request = InferenceRequest(
            model_name=model_name,
            prompt=prompt,
            max_tokens=options.get("num_predict", 256),
            temperature=options.get("temperature", 0.7),
            top_p=options.get("top_p", 0.9),
            top_k=options.get("top_k", 50),
            repeat_penalty=options.get("repeat_penalty", 1.1),
            stop=options.get("stop", []),
            stream=stream,
        )

        if stream:
            async def stream_generator():
                try:
                    async for result in _stream_generate(session.engine, inf_request):
                        if result.get("done"):
                            break
                        delta = result.get("text", "")
                        response = {
                            "model": model_name,
                            "created_at": now_iso(),
                            "message": {
                                "role": "assistant",
                                "content": delta,
                            },
                            "done": False,
                            "done_reason": None,
                        }
                        yield f"{json.dumps(response)}\n"

                    # Final message
                    final = {
                        "model": model_name,
                        "created_at": now_iso(),
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": "stop",
                    }
                    yield f"{json.dumps(final)}\n"
                except Exception as e:
                    logger.error(f"Chat stream error: {e}")
                    error_resp = {"error": str(e)}
                    yield f"{json.dumps(error_resp)}\n"

            return StreamingResponse(stream_generator(), media_type="application/x-ndjson")
        else:
            try:
                full_text = ""
                async for result in _stream_generate(session.engine, inf_request):
                    if not result.get("done"):
                        full_text += result.get("text", "")

                return {
                    "model": model_name,
                    "created_at": now_iso(),
                    "message": {
                        "role": "assistant",
                        "content": full_text,
                    },
                    "done": True,
                    "done_reason": "stop",
                }
            except Exception as e:
                logger.error(f"Chat error: {e}")
                raise HTTPException(500, str(e))

    return app


# Module-level app for uvicorn (npullm.server:app)
app = create_app()


async def _ensure_model_loaded(model_name: str) -> ModelSession:
    """Ensure a model is loaded, loading it if necessary."""
    state = get_state()

    # Check if already loaded
    if model_name in state.models:
        session = state.models[model_name]
        session.last_used = time.time()
        session.request_count += 1
        return session

    # Try to load
    async with state.loading_lock:
        # Double-check after acquiring lock
        if model_name in state.models:
            state.models[model_name].last_used = time.time()
            state.models[model_name].request_count += 1
            return state.models[model_name]

        # Find model files
        model_dir = state.model_manager.get_model_dir(model_name)
        logger.debug("model_dir for '%s': %s", model_name, model_dir)
        if not model_dir:
            raise HTTPException(404, f"Model '{model_name}' not found. Use 'npullm pull <name>' to download.")

        xml_path = state.model_manager.get_model_path(model_name)
        logger.debug("xml_path for '%s': %s", model_name, xml_path)
        if not xml_path:
            raise HTTPException(404, f"No OpenVINO model files found for '{model_name}'")

        # Create engine and load
        engine = NPUInferenceEngine(state.config)
        engine.load_model(xml_path)

        session = ModelSession(
            engine=engine,
            loaded_at=time.time(),
            last_used=time.time(),
        )
        state.models[model_name] = session
        logger.info(f"Model loaded: {model_name} on {engine.device}")

    return session


async def _stream_generate(engine: NPUInferenceEngine, request: InferenceRequest):
    """Stream generation results from the engine."""
    for result in engine.generate(
        prompt=request.prompt,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        repeat_penalty=request.repeat_penalty,
        stop=request.stop,
        stream=True,
    ):
        yield result


def _build_prompt_from_messages(messages: list[dict]) -> str:
    """Build a prompt from a list of messages (handles various formats)."""
    prompt_parts = []

    # System message handling
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            prompt_parts.append(f"<|system|>\n{content}\n<|/system|>\n\n")
        elif role == "user":
            prompt_parts.append(f"<|user|>\n{content}\n<|/user|>\n\n")
        elif role == "assistant":
            prompt_parts.append(f"<|assistant|>\n{content}\n<|/assistant|>\n\n")
        elif role == "tool":
            prompt_parts.append(f"<|tool|>\n{content}\n<|/tool|>\n\n")
        else:
            prompt_parts.append(f"{content}\n")

    # Add assistant prefix for the final response
    prompt_parts.append("<|assistant|>\n")
    return "".join(prompt_parts)


def run_server(config: Optional[AppConfig] = None, host: Optional[str] = None, port: Optional[int] = None):
    """Run the API server."""
    cfg = config or load_config()
    if host:
        cfg.server.host = host
    if port:
        cfg.server.port = port

    app = create_app(cfg)
    uvicorn.run(
        app,
        host=cfg.server.host,
        port=cfg.server.port,
        workers=cfg.server.workers,
        log_level=cfg.log_level.lower(),
    )
