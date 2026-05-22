"""
NPU inference engine for npullm.

Uses OpenVINO to run LLM inference on Intel NPU hardware.
Handles model loading, tokenization, inference loops, and streaming.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class InferenceStats:
    """Runtime statistics for an inference session."""
    model_name: str = ""
    device: str = "NPU"
    tokens_generated: int = 0
    prompt_tokens: int = 0
    total_time: float = 0.0
    prompt_time: float = 0.0
    generation_time: float = 0.0
    tokens_per_second: float = 0.0
    prompt_throughput: float = 0.0
    peak_memory_mb: float = 0.0
    npu_utilization: float = 0.0
    error: Optional[str] = None


@dataclass
class InferenceRequest:
    """An inference request with all parameters."""
    model_name: str
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repeat_penalty: float = 1.1
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    seed: Optional[int] = None
    stop: list[str] = field(default_factory=list)
    stream: bool = False
    logprobs: bool = False
    echo: bool = False


class TokenizerWrapper:
    """Unified tokenizer interface supporting multiple model families."""

    def __init__(self, tokenizer_path: str):
        self.tokenizer_path = Path(tokenizer_path)
        self._tokenizer = None
        self._load_tokenizer()

    def _load_tokenizer(self):
        """Load the appropriate tokenizer based on available files."""
        path = self.tokenizer_path

        # Try sentencepiece tokenizer first (most common for Llama, Mistral, etc.)
        sp_files = list(path.glob("tokenizer*.model"))
        if sp_files:
            import sentencepiece
            self._tokenizer = sentencepiece.SentencePieceProcessor()
            self._tokenizer.load(str(sp_files[0]))
            logger.info(f"Loaded sentencepiece tokenizer: {sp_files[0]}")
            return

        # Try transformers tokenizer
        for name in ["tokenizer.json", "tokenizer_config.json", "tokenizer.model"]:
            if (path / name).exists():
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(path)
                logger.info(f"Loaded transformers tokenizer from {path}")
                return

        raise RuntimeError(
            "No supported tokenizer found. Expected tokenizer.model (sentencepiece) "
            "or tokenizer.json + tokenizer_config.json (transformers)"
        )

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Encode text to token IDs."""
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded")
        if hasattr(self._tokenizer, "encode_as_ids"):
            # sentencepiece uses encode_as_ids/decode_ids and does not accept add_special_tokens
            return self._tokenizer.encode_as_ids(text)
        if hasattr(self._tokenizer, 'encode'):
            return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
        elif hasattr(self._tokenizer, 'encode_plus'):
            result = self._tokenizer.encode_plus(
                text,
                add_special_tokens=add_special_tokens,
                return_tensors=None,
            )
            return result["input_ids"]
        else:
            raise RuntimeError(f"Unknown tokenizer type: {type(self._tokenizer)}")

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text."""
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded")
        if hasattr(self._tokenizer, "decode_ids"):
            return self._tokenizer.decode_ids(token_ids)
        if hasattr(self._tokenizer, 'decode'):
            return self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
        else:
            raise RuntimeError(f"Unknown tokenizer type: {type(self._tokenizer)}")

    @property
    def pad_token_id(self) -> Optional[int]:
        if self._tokenizer is None:
            return None
        if hasattr(self._tokenizer, 'pad_token_id'):
            return self._tokenizer.pad_token_id
        return None

    @property
    def eos_token_id(self) -> Optional[int]:
        if self._tokenizer is None:
            return None
        if hasattr(self._tokenizer, 'eos_token_id'):
            return self._tokenizer.eos_token_id
        return None

    @property
    def bos_token_id(self) -> Optional[int]:
        if self._tokenizer is None:
            return None
        if hasattr(self._tokenizer, 'bos_token_id'):
            return self._tokenizer.bos_token_id
        return None


class NPUInferenceEngine:
    """
    OpenVINO-based inference engine optimized for Intel NPU.

    Handles model loading, inference scheduling, token generation,
    and performance monitoring. Uses stateless models with explicit
    KV cache management for maximum compatibility.
    """

    def __init__(self, config=None):
        self.config = config
        self.core = None
        self.compiled_model = None
        self.tokenizer = None
        self.model_name = ""
        self.device = "NPU"
        self._is_loaded = False
        self._stats = InferenceStats()
        self._model_inputs = []
        self._num_layers = 0
        self._num_heads = 0
        self._head_dim = 0
        self._kv_cache = None

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def stats(self) -> InferenceStats:
        return self._stats

    def load_model(self, model_path: str, device: str = "NPU") -> bool:
        """
        Load a model for inference on the specified device.

        Args:
            model_path: Path to OpenVINO model (.xml file)
            device: Device to run on (NPU, GPU, CPU)

        Returns:
            True if model loaded successfully
        """
        import openvino as ov

        self.device = device
        self.core = ov.Core()

        # Check if the requested device is available
        available_devices = self.core.available_devices
        if device not in available_devices:
            logger.warning(f"Device {device} not available. Available: {available_devices}")
            if "GPU" in available_devices:
                self.device = "GPU"
                logger.info("Falling back to GPU")
            elif "CPU" in available_devices:
                self.device = "CPU"
                logger.info("Falling back to CPU")
            else:
                raise RuntimeError(f"No inference device available. Found: {available_devices}")

        logger.info(f"Loading model from {model_path} on {self.device}")

        # Read and compile the model
        ov_model = self.core.read_model(model_path)
        self.compiled_model = self.core.compile_model(ov_model, self.device)

        # Store input/output names
        self._model_inputs = [inp.get_any_name() for inp in ov_model.inputs]
        self._model_outputs = [out.get_any_name() for out in ov_model.outputs]

        # Detect model architecture parameters from input shapes
        self._detect_architecture(ov_model)

        # Load tokenizer
        model_dir = Path(model_path).parent
        self.tokenizer = TokenizerWrapper(str(model_dir))

        self._is_loaded = True
        logger.info(f"Model loaded: {self.model_name} on {self.device}")
        logger.info(f"  Architecture: {self._num_layers} layers, {self._num_heads} heads, dim={self._head_dim}")
        logger.info(f"  Inputs: {self._model_inputs}")
        logger.info(f"  Outputs: {self._model_outputs}")

        return True

    def _detect_architecture(self, model):
        """Detect model architecture parameters from input shapes."""
        for inp in model.inputs:
            name = inp.get_any_name()
            if name.startswith("past_key_values.0.key"):
                shape = inp.partial_shape
                if len(shape) == 4:
                    dim = shape[1]
                    # Check if dimension is dynamic (OpenVINO 2026+ API)
                    is_dynamic = False
                    try:
                        # In OpenVINO 2026+, is_dynamic is a property, not a method
                        if callable(dim.is_dynamic):
                            is_dynamic = dim.is_dynamic()
                        else:
                            is_dynamic = dim.is_dynamic
                    except AttributeError:
                        # Fallback for older API
                        is_dynamic = not dim.is_fixed
                    if is_dynamic:
                        # Dynamic batch dimension - use defaults
                        pass
                    else:
                        # OpenVINO 2026+: use list(shape) to get Dimension objects
                        dims_list = list(shape)
                        if len(dims_list) > 1:
                            d1 = dims_list[1]
                            max_val = d1.get_max_length()
                            if max_val > 0:
                                self._num_heads = max_val
                        if len(dims_list) > 3:
                            d3 = dims_list[3]
                            max_val = d3.get_max_length()
                            if max_val > 0:
                                self._head_dim = max_val
                break

        # Count layers
        for inp in model.inputs:
            name = inp.get_any_name()
            if name.startswith("past_key_values."):
                try:
                    layer_num = int(name.split(".")[2])
                    if layer_num >= self._num_layers:
                        self._num_layers = layer_num + 1
                except (ValueError, IndexError):
                    pass

        if self._num_layers == 0:
            # Default for TinyLlama
            self._num_layers = 22
            self._num_heads = 4
            self._head_dim = 64

    def _init_kv_cache(self, batch_size: int = 1):
        """Initialize KV cache with zeros."""
        import numpy as np
        self._kv_cache = {}
        for i in range(self._num_layers):
            zeros_key = np.zeros((batch_size, self._num_heads, 0, self._head_dim), dtype=np.float32)
            zeros_val = np.zeros((batch_size, self._num_heads, 0, self._head_dim), dtype=np.float32)
            self._kv_cache[f'past_key_values.{i}.key'] = zeros_key
            self._kv_cache[f'past_key_values.{i}.value'] = zeros_val

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repeat_penalty: float = 1.1,
        stop: Optional[list[str]] = None,
        stream: bool = False,
    ) -> InferenceStats:
        """
        Generate text from a prompt using stateless model inference.

        For stateless models, we manage KV cache explicitly:
        1. First call: encode prompt, initialize KV cache with zeros
        2. Subsequent calls: pass previous KV cache as inputs, update from outputs

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling threshold
            repeat_penalty: Penalty for repeated tokens
            stop: Stop generation at these sequences
            stream: If True, return generator instead of final result

        Returns:
            InferenceStats with generation statistics
        """
        if not self._is_loaded or self.compiled_model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not loaded")

        stop = stop or []
        self._stats = InferenceStats(model_name=self.model_name, device=self.device)
        started_at = time.time()
        prompt_started_at = time.time()

        # Encode prompt
        import numpy as np
        input_ids = self.tokenizer.encode(prompt)
        self._stats.prompt_tokens = len(input_ids)

        # Initialize KV cache
        self._init_kv_cache()

        # Prepare initial inputs
        seq_len = len(input_ids)
        inputs = {
            'input_ids': np.array([input_ids], dtype=np.int64),
            'attention_mask': np.array([[1] * seq_len], dtype=np.int64),
            'position_ids': np.array([list(range(seq_len))], dtype=np.int64),
        }

        # Add KV cache inputs
        for key, val in self._kv_cache.items():
            inputs[key] = val

        # Run prompt processing
        output = self.compiled_model(inputs)
        logits = output['logits']
        self._stats.prompt_time = time.time() - prompt_started_at
        prompt_throughput = self._stats.prompt_tokens / max(self._stats.prompt_time, 0.001)
        self._stats.prompt_throughput = prompt_throughput

        # Update KV cache from outputs
        for i in range(self._num_layers):
            key_name = f'present.{i}.key'
            val_name = f'present.{i}.value'
            if key_name in output:
                self._kv_cache[f'past_key_values.{i}.key'] = output[key_name]
                self._kv_cache[f'past_key_values.{i}.value'] = output[val_name]

        # Token generation loop
        token_history = list(input_ids)

        def _sample_token(raw_logits):
            # Copy logits so we do not mutate model output in-place.
            import numpy as np

            scaled_logits = raw_logits / max(temperature, 0.001)

            if top_k > 0 and top_k < len(scaled_logits):
                top_k_indices = np.argpartition(scaled_logits, -top_k)[-top_k:]
                top_k_mask = np.ones_like(scaled_logits, dtype=bool)
                top_k_mask[top_k_indices] = False
                scaled_logits[top_k_mask] = -np.inf

            if 0 < top_p < 1:
                sorted_idx = np.argsort(scaled_logits)[::-1]
                sorted_logits = scaled_logits[sorted_idx]
                sorted_probs = np.exp(sorted_logits - np.max(sorted_logits))
                sorted_probs /= np.sum(sorted_probs)
                cumulative_probs = np.cumsum(sorted_probs)
                keep_count = int(np.searchsorted(cumulative_probs, top_p)) + 1
                top_p_mask = np.ones_like(scaled_logits, dtype=bool)
                top_p_mask[sorted_idx[:keep_count]] = False
                scaled_logits[top_p_mask] = -np.inf

            for tid in token_history[-10:]:
                if 0 <= tid < len(scaled_logits) and np.isfinite(scaled_logits[tid]) and scaled_logits[tid] < 0:
                    scaled_logits[tid] *= repeat_penalty

            probs = np.exp(scaled_logits - np.max(scaled_logits))
            probs_sum = probs.sum()
            if probs_sum <= 0 or not np.isfinite(probs_sum):
                return int(np.argmax(raw_logits))
            probs /= probs_sum
            return int(np.random.choice(len(probs), p=probs))

        generated = []
        last_token = _sample_token(logits[0, -1, :])
        generated.append(last_token)
        token_history = list(input_ids) + [last_token]
        current_seq_len = seq_len + 1

        if stream:
            yield {
                "token": last_token,
                "text": self.tokenizer.decode([last_token], skip_special_tokens=True),
                "done": False,
            }

        start_gen = time.time()

        for step in range(max(0, max_tokens - 1)):
            # Prepare next token input
            next_inputs = {
                'input_ids': np.array([[last_token]], dtype=np.int64),
                'attention_mask': np.array([[1] * current_seq_len], dtype=np.int64),
                'position_ids': np.array([[current_seq_len - 1]], dtype=np.int64),
            }

            # Add KV cache inputs
            for key, val in self._kv_cache.items():
                next_inputs[key] = val

            # Run inference
            output = self.compiled_model(next_inputs)
            logits = output['logits']

            # Get last token logits
            last_logits = logits[0, -1, :]
            next_token = _sample_token(last_logits)

            generated.append(next_token)
            token_history.append(next_token)
            current_seq_len += 1

            # Check stop conditions
            decoded = self.tokenizer.decode(generated[-3:], skip_special_tokens=False)
            for stop_str in stop:
                if stop_str in decoded:
                    self._stats.tokens_generated = len(generated)
                    self._stats.generation_time = time.time() - start_gen
                    self._stats.total_time = time.time() - started_at
                    self._stats.tokens_per_second = len(generated) / max(self._stats.generation_time, 0.001)
                    return self._stats

            # Update KV cache from outputs
            for i in range(self._num_layers):
                key_name = f'present.{i}.key'
                val_name = f'present.{i}.value'
                if key_name in output:
                    self._kv_cache[f'past_key_values.{i}.key'] = output[key_name]
                    self._kv_cache[f'past_key_values.{i}.value'] = output[val_name]

            # Yield for streaming
            if stream:
                yield {
                    "token": next_token,
                    "text": self.tokenizer.decode([next_token], skip_special_tokens=True),
                    "done": False,
                }

        self._stats.tokens_generated = len(generated)
        self._stats.generation_time = time.time() - start_gen
        self._stats.total_time = time.time() - started_at
        self._stats.tokens_per_second = len(generated) / max(self._stats.generation_time, 0.001)

        if stream:
            yield {"token": None, "text": "", "done": True}
        else:
            full_text = self.tokenizer.decode(generated, skip_special_tokens=True)
            yield {"text": full_text, "tokens": generated, "done": True}

    def get_device_info(self) -> dict:
        """Get information about available devices and the NPU."""
        import openvino as ov
        core = ov.Core()
        devices = {}

        for dev in core.available_devices:
            try:
                full_name = core.get_property(dev, "FULL_DEVICE_NAME")
                devices[dev] = {
                    "name": full_name,
                    "type": dev,
                }
            except Exception:
                devices[dev] = {"name": dev, "type": dev}

        return devices

    def unload_model(self):
        """Unload the model and free resources."""
        self.compiled_model = None
        self.tokenizer = None
        self._is_loaded = False
        self._stats = InferenceStats()
        self._kv_cache = None
        logger.info("Model unloaded")
