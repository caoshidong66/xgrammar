"""vLLM window grammar provider for the standard DiffusionGemma sampler."""

from functools import wraps

from .backend import DiffusionGemmaWindowBackend
from .requests import adapt_json_sampling_params

__all__ = ["adapt_json_sampling_params", "bind_request_processor", "create_window_backend"]


def create_window_backend(sampler, model_config):
    return DiffusionGemmaWindowBackend(sampler, model_config, "fast_map")


def bind_request_processor(processor):
    """Adapt standard JSON on the input processor paired with the selected worker."""
    from vllm.exceptions import VLLMValidationError
    from vllm.model_executor.model_loader.utils import get_model_architecture
    from vllm.model_executor.models.diffusion_gemma import DiffusionGemmaForConditionalGeneration
    from vllm.sampling_params import SamplingParams

    model_cls, _ = get_model_architecture(processor.model_config)
    if model_cls is not DiffusionGemmaForConditionalGeneration:
        raise ValueError(
            "The selected DiffusionGemmaWorker requires the registered DiffusionGemma model"
        )
    process = processor.process_inputs

    @wraps(process)
    def process_json(request_id, prompt, params, *args, **kwargs):
        spec = params.structured_outputs if isinstance(params, SamplingParams) else None
        if spec is not None and spec.json is not None:
            try:
                params = adapt_json_sampling_params(params)
            except (TypeError, ValueError) as exc:
                raise VLLMValidationError(str(exc), parameter="structured_outputs") from exc
        return process(request_id, prompt, params, *args, **kwargs)

    processor.process_inputs = process_json
