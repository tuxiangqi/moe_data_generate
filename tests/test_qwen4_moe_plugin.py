"""CPU checks for the Qwen4Moe vLLM 0.32 plugin registration."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoConfig, Qwen4ExpConfig
from vllm.config.engram import _NGRAM_LAYER_FIELDS
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    Qwen4ExpForCausalLMConfig,
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.model_executor.warmup import qwen_triton_warmup

from data_generate.qwen4_moe_plugin import register_qwen4_moe


class Qwen4MoePluginTests(unittest.TestCase):
    def test_registers_qwen4_moe_config_and_vllm_mappings_idempotently(self):
        register_qwen4_moe()
        register_qwen4_moe()

        self.assertEqual(
            MODELS_CONFIG_MAP["Qwen4MoeForConditionalGeneration"],
            Qwen4ExpForConditionalGenerationConfig,
        )
        self.assertEqual(
            MODELS_CONFIG_MAP["Qwen4MoeForCausalLM"],
            Qwen4ExpForCausalLMConfig,
        )
        self.assertIn("qwen4_moe", qwen_triton_warmup._QWEN_MODEL_TYPES)
        self.assertIn("qwen4_moe_text", qwen_triton_warmup._QWEN_MODEL_TYPES)
        self.assertEqual(
            _NGRAM_LAYER_FIELDS["Qwen4MoeForConditionalGeneration"],
            "ple_layer_ids",
        )
        self.assertEqual(
            _NGRAM_LAYER_FIELDS["Qwen4MoeForCausalLM"],
            "ple_layer_ids",
        )

        self.assertIn("Qwen4MoeForConditionalGeneration", ModelRegistry.get_supported_archs())
        self.assertIn("Qwen4MoeForCausalLM", ModelRegistry.get_supported_archs())
        model_cls = ModelRegistry.models[
            "Qwen4MoeForConditionalGeneration"
        ].load_model_cls()
        self.assertEqual(model_cls.__name__, "Qwen4ExpForConditionalGeneration")

        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4MoeForConditionalGeneration"],
                        "model_type": "qwen4_moe",
                        "text_config": {
                            "model_type": "qwen4_moe_text",
                            "hc_count": 4,
                            "hc_lowrank": 256,
                            "hidden_size": 2048,
                            "num_hidden_layers": 4,
                            "num_experts": 16,
                            "num_experts_per_tok": 2,
                            "eos_token_id": 248044,
                            "layer_types": [
                                "linear_attention",
                                "linear_attention",
                                "linear_attention",
                                "full_attention",
                            ],
                        },
                        "vision_config": {"model_type": "qwen4_moe_vision"},
                    }
                ),
                encoding="utf-8",
            )
            cfg = AutoConfig.from_pretrained(model_dir)
            self.assertIsInstance(cfg, Qwen4ExpConfig)
            self.assertEqual(
                cfg.text_config.layer_types,
                [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "indexed_attention",
                ],
            )


if __name__ == "__main__":
    unittest.main()
