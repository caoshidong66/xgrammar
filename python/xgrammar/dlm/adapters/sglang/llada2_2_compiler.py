"""Backend selected by the existing LLaDA2.2/SGLang stack batch driver."""

import os
from collections import OrderedDict
from types import SimpleNamespace

from ..._impl.stack_compiler.kimi_counter import compile_kimi_counter, prepare_counter_vocabulary
from ..._impl.stack_compiler.runtime import StackRequest


class StackCompiler:
    """Implements the stack compiler contract of the measured LLaDA batch option."""

    cold_source = "stack-template-head"

    def __init__(self, compiler, pieces, controls, role_end):
        self.profile = compiler._profile
        self.schema_profile = compiler._schema_profile
        self.vocabulary = prepare_counter_vocabulary(
            pieces,
            pad_token_id=self.profile.pad_token_id,
            control_token_ids=controls,
            role_end_token_id=role_end,
        )
        self.setup_seconds = 0.0
        self.limits = {
            "state_cap": int(os.environ.get("STACK_STATE_CAP", 2000000)),
            "edge_cap": int(os.environ.get("STACK_EDGE_CAP", 20000000)),
        }

    def compile(self, pairs, key, budget):
        # The host supplies its GPU publication pool and owns its original TP
        # scheduler, row compaction, sampling policy and KV refresh.
        from integration import publication

        stack = compile_kimi_counter(
            pairs,
            prepared_vocabulary=self.vocabulary,
            profile=self.schema_profile,
            max_new_tokens=budget,
            start_index=0,
            lazy_windows=True,
            template_graph=True,
            cache_first_canvas=True,
            first_canvas_horizon=32,
            first_canvas_final=False,
            first_canvas_limits=self.limits,
        )
        classes = OrderedDict()
        with StackRequest(stack) as request:
            prepared = request.prepare_cpu(32, final=False)
            try:
                head = publication.pack(prepared, self.profile.vocab_size, classes)
            finally:
                prepared.close()
        return SimpleNamespace(
            stack=stack,
            head_layout=head,
            class_cache=classes,
            key=SimpleNamespace(require_tool_call=True),
        )

    @staticmethod
    def describe(program):
        return dict(program.head_layout.info, cold_phases=program.stack.cold_metrics)
