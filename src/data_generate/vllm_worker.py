"""vLLM v0.32 GPU worker integration for MoE collection."""

from functools import partial
import os

import torch
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

from .qwen4_moe_plugin import register_qwen4_moe
from .vllm_capture import ExpertPredictionCapturer, capture_layers_from_env

register_qwen4_moe()


def _capture_routing(
    select_experts, capture, hidden_states, router_logits, *args, **kwargs
):
    weights, ids = select_experts(hidden_states, router_logits, *args, **kwargs)
    capture(hidden_states, router_logits, ids, weights)
    return weights, ids


def _capture_monolithic(forward, select_experts, x, router_logits, input_ids=None):
    select_experts(x, router_logits, topk_indices_dtype=torch.int32, input_ids=input_ids)
    return forward(x=x, router_logits=router_logits, input_ids=input_ids)


def _capture_hc_output(capture, layer_id, layer, args, kwargs, output):
    # vLLM returns a pending MLP combine. Materialize it for this layer's
    # capture, leaving the original tuple available for vLLM's fused path.
    hidden = layer.mlp_hyper_connection.combine(*output)
    if layer.use_hc_sequence_parallel:
        hidden = sp_all_gather(hidden)[:kwargs["positions"].shape[-1]]
    if get_tp_group().is_first_rank:
        capture(layer_id, hidden)


def _verify_hc_output(forward, verify, layer_id, *args, **kwargs):
    output = forward(*args, **kwargs)
    verify(layer_id, output[0] if isinstance(output, tuple) else output)
    return output


class CaptureModelRunner(GPUModelRunner):
    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        config = self.vllm_config.model_config
        num_layers = int(config.get_total_num_hidden_layers())
        runners = [
            module
            for module in self.model.modules()
            if isinstance(module, MoERunner) and isinstance(module.router, FusedMoERouter)
        ]
        layer_ids = sorted(int(module.layer_id) for module in runners)
        if layer_ids != list(range(num_layers)):
            raise RuntimeError(
                f"Expected MoE layers 0..{num_layers - 1}, found {layer_ids}"
            )
        capture_layers = capture_layers_from_env(num_layers)
        hc_count = int(os.environ["MOE_CAPTURE_HC_COUNT"])
        self._verify_hc = os.environ.get("MOE_VERIFY_HC_CAPTURE") == "1" and get_tp_group().is_first_rank
        self._capturer = ExpertPredictionCapturer(
            max_num_batched_tokens=self.vllm_config.scheduler_config.max_num_batched_tokens,
            num_layers=num_layers,
            num_experts=int(config.get_num_experts()),
            top_k=int(config.get_num_experts_per_tok()),
            hidden_size=int(config.get_hidden_size()),
            capture_layers=capture_layers,
            hc_count=hc_count,
            expert_scores_dtype=os.environ["MOE_EXPERT_SCORES_DTYPE"],
        )
        for module in runners:
            router = module.router
            router.select_experts = partial(
                _capture_routing,
                router.select_experts,
                partial(self._capturer.capture, int(module.layer_id)),
            )
            experts = module.routed_experts
            if experts.quant_method.is_monolithic:
                experts.forward_monolithic = partial(
                    _capture_monolithic, experts.forward_monolithic, router.select_experts
                )
        if hc_count == 4:
            from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel

            backbones = [module for module in self.model.modules() if isinstance(module, Qwen4ExpModel)]
            if len(backbones) != 1 or backbones[0].config.hc_count != hc_count:
                raise RuntimeError("Four-stream capture requires one Qwen4Exp backbone with hc_count=4")
            backbone = backbones[0]
            for layer_id in capture_layers:
                layer = backbone.layers[layer_id]
                if get_tp_group().is_first_rank or layer.use_hc_sequence_parallel:
                    layer.register_forward_hook(
                        partial(_capture_hc_output, self._capturer.capture_hidden, layer_id),
                        with_kwargs=True,
                    )
                if self._verify_hc:
                    if layer.use_hc_sequence_parallel:
                        raise RuntimeError("Native HC smoke comparison requires unsharded residual rows")
                    # vLLM consumes this layer's pending combine at the next
                    # attention HC, or at the final mixer for layer 39.
                    if layer_id + 1 < num_layers:
                        consumer = backbone.layers[layer_id + 1].attn_hyper_connection
                        consumer.combine = partial(
                            _verify_hc_output, consumer.combine, self._capturer.verify_hidden, layer_id,
                        )
                    else:
                        consumer = backbone.hyper_connection_mixer
                    consumer.combine_and_mix = partial(
                        _verify_hc_output, consumer.combine_and_mix, self._capturer.verify_hidden, layer_id,
                    )

    @torch.inference_mode()
    def execute_model(
        self, scheduler_output, intermediate_tensors=None, dummy_run=False, **kwargs
    ):
        self._capturer.rows_by_layer.clear()
        self._capturer.hidden_rows_by_layer.clear()
        self._capturer.verified_hidden_rows.clear()
        self._capturer.verify_hc_step = self._verify_hc and not dummy_run
        output = super().execute_model(
            scheduler_output, intermediate_tensors, dummy_run=dummy_run, **kwargs
        )
        if not dummy_run:
            for req_id in scheduler_output.finished_req_ids:
                self._capturer.forget(req_id)
            if scheduler_output.total_num_scheduled_tokens:
                self._capturer.flush(self.execute_model_state.input_batch)
        return output


class CaptureWorker(Worker):
    def _make_model_runner(self):
        config = self.vllm_config
        parallel = config.parallel_config
        if (
            not self.use_v2_model_runner
            or not config.model_config.enforce_eager
            or config.is_mm_encoder_only
            or config.speculative_config
            or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.enable_expert_parallel
            or parallel.enable_eplb
        ):
            raise RuntimeError("MoE collection requires eager mode, GPU runner V2, and TP only")
        if hasattr(FusedMoERouter, "set_prediction_fn"):
            raise RuntimeError("Use the upstream vLLM wheel with the data_generate plugin")
        return CaptureModelRunner(config, self.device)
