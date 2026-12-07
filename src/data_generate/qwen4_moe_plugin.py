"""vLLM 0.32 plugin mapping Qwen4Moe (Qwen4-35B-A3B) onto Qwen4Exp."""

from __future__ import annotations

_REGISTERED = False


def register_qwen4_moe() -> None:
    """Register qwen4_moe config and Qwen4Moe architectures in vLLM and Transformers."""
    global _REGISTERED
    if _REGISTERED:
        return

    from transformers import (
        AutoConfig,
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4ExpVisionConfig,
    )
    from vllm.config.engram import _NGRAM_LAYER_FIELDS
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        Qwen4ExpForCausalLMConfig,
        Qwen4ExpForConditionalGenerationConfig,
    )
    from vllm.model_executor.warmup import qwen_triton_warmup

    class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
        model_type = "qwen4_moe_text"

    class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
        model_type = "qwen4_moe_vision"

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"
        sub_configs = {
            "vision_config": Qwen4MoeVisionConfig,
            "text_config": Qwen4MoeTextConfig,
        }

    for model_type, config_cls in (
        ("qwen4_moe", Qwen4MoeConfig),
        ("qwen4_moe_text", Qwen4MoeTextConfig),
        ("qwen4_moe_vision", Qwen4MoeVisionConfig),
    ):
        try:
            AutoConfig.register(model_type, config_cls)
        except ValueError:
            pass

    ModelRegistry.register_model(
        "Qwen4MoeForConditionalGeneration",
        "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Qwen4MoeForCausalLM",
        "vllm.models.qwen4_exp:Qwen4ExpForCausalLM",
    )

    MODELS_CONFIG_MAP.setdefault(
        "Qwen4MoeForConditionalGeneration",
        Qwen4ExpForConditionalGenerationConfig,
    )
    MODELS_CONFIG_MAP.setdefault(
        "Qwen4MoeForCausalLM",
        Qwen4ExpForCausalLMConfig,
    )
    _NGRAM_LAYER_FIELDS.setdefault("Qwen4MoeForConditionalGeneration", "ple_layer_ids")
    _NGRAM_LAYER_FIELDS.setdefault("Qwen4MoeForCausalLM", "ple_layer_ids")

    qwen_triton_warmup._QWEN_MODEL_TYPES = (
        qwen_triton_warmup._QWEN_MODEL_TYPES | {"qwen4_moe", "qwen4_moe_text"}
    )
    _REGISTERED = True
