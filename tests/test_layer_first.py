import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_generate.collect import (
    HIDDEN_SIZE,
    NUM_EXPERTS,
    NUM_LAYERS,
    TOP_K,
    _load_hidden_row,
    _load_scores_row,
    transpose_hidden_states_to_layer_first,
    validate_capture,
)


class LayerFirstHiddenStatesTest(unittest.TestCase):
    def test_transpose_chunked_preserves_exact_values_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows, num_capture, hidden_size = 11, 4, 16
            (folder / "layers.json").write_text(
                json.dumps({
                    "capture_layers": [0, 1, 2, 3],
                    "num_layers": 4,
                    "num_experts": 8,
                    "top_k": 2,
                    "hidden_size": hidden_size,
                }),
                encoding="utf-8",
            )
            orig = np.arange(rows * num_capture * hidden_size, dtype=np.uint16).reshape(
                (rows, num_capture, hidden_size)
            )
            orig.tofile(folder / "hidden_states.bin")

            # Use a tiny chunk size to exercise multi-chunk transposition.
            transpose_hidden_states_to_layer_first(
                folder, rows, num_capture, hidden_size=hidden_size, chunk_tokens=3
            )
            layers = json.loads((folder / "layers.json").read_text(encoding="utf-8"))
            self.assertEqual(layers["hidden_layout"], "layer_first")
            self.assertFalse((folder / "hidden_states.bin.tmp").exists())

            transposed = np.fromfile(folder / "hidden_states.bin", dtype=np.uint16).reshape(
                (num_capture, rows, hidden_size)
            )
            np.testing.assert_array_equal(transposed, orig.transpose(1, 0, 2))

            # Calling again must be a no-op.
            transpose_hidden_states_to_layer_first(
                folder, rows, num_capture, hidden_size=hidden_size, chunk_tokens=3
            )
            again = np.fromfile(folder / "hidden_states.bin", dtype=np.uint16).reshape(
                (num_capture, rows, hidden_size)
            )
            np.testing.assert_array_equal(again, orig.transpose(1, 0, 2))

    def test_validate_capture_writes_layer_first_and_load_hidden_row_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prompt_ids = [10, 11, 12]
            output_ids = [20, 21]
            rows = len(prompt_ids) + len(output_ids)
            capture_layers = [0, 2, 39]
            (folder / "layers.json").write_text(
                json.dumps({
                    "capture_layers": capture_layers,
                    "num_layers": NUM_LAYERS,
                    "num_experts": NUM_EXPERTS,
                    "top_k": TOP_K,
                    "hidden_size": HIDDEN_SIZE,
                }),
                encoding="utf-8",
            )
            np.zeros((rows, NUM_LAYERS, TOP_K), dtype=np.int32).tofile(folder / "expert_ids.bin")
            np.zeros((rows, NUM_LAYERS, NUM_EXPERTS), dtype=np.float32).tofile(folder / "expert_scores.bin")
            np.full((rows, NUM_LAYERS, TOP_K), 1.0 / TOP_K, dtype=np.float32).tofile(
                folder / "router_weights_topk.bin"
            )
            rng = np.random.default_rng(7)
            orig = rng.integers(0, 65535, size=(rows, len(capture_layers), HIDDEN_SIZE), dtype=np.uint16)
            orig.tofile(folder / "hidden_states.bin")

            validate_capture(
                folder=folder,
                prompt_ids=prompt_ids,
                output_ids=output_ids,
                eog_ids={999},
                stop_reason="eog",
                max_new_tokens=16,
                capture_layers=capture_layers,
            )
            layers = json.loads((folder / "layers.json").read_text(encoding="utf-8"))
            self.assertEqual(layers["hidden_layout"], "layer_first")
            for t in range(rows):
                np.testing.assert_array_equal(_load_hidden_row(folder, t, len(capture_layers)), orig[t])

    def test_hc4_capture_round_trips_all_streams_and_bf16_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = 3
            capture_layers = [39, 2]
            metadata = {
                "capture_layers": capture_layers,
                "hc_count": 4,
                "expert_scores_dtype": "bfloat16",
                "hidden_layout": "token_first",
            }
            (folder / "layers.json").write_text(json.dumps(metadata), encoding="utf-8")
            rng = np.random.default_rng(11)
            hidden = rng.integers(
                0, 65535, size=(rows, len(capture_layers), 4, HIDDEN_SIZE), dtype=np.uint16
            )
            hidden.tofile(folder / "hidden_states.bin")
            scores = (np.arange(rows * NUM_LAYERS * NUM_EXPERTS) % 17 - 8).astype(np.float32)
            (scores.view(np.uint32) >> 16).astype(np.uint16).tofile(folder / "expert_scores.bin")
            np.zeros((rows, NUM_LAYERS, TOP_K), dtype=np.int32).tofile(folder / "expert_ids.bin")
            np.full((rows, NUM_LAYERS, TOP_K), 1.0 / TOP_K, dtype=np.float32).tofile(
                folder / "router_weights_topk.bin"
            )

            validate_capture(
                folder, [10, 11], [20], {999}, "max_new_tokens", 1, capture_layers,
                expected_format=(4, "bfloat16"),
            )
            metadata = json.loads((folder / "layers.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["hidden_layout"], "layer_first")
            for t in range(rows):
                np.testing.assert_array_equal(_load_hidden_row(folder, t, len(capture_layers)), hidden[t])
                np.testing.assert_array_equal(
                    _load_scores_row(folder, t), scores.reshape(rows, NUM_LAYERS, NUM_EXPERTS)[t]
                )


if __name__ == "__main__":
    unittest.main()
