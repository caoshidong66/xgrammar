"""Adapt the pinned host's trial step. Only the accepted canvas owns anti-loop history."""

import hashlib
import inspect
import textwrap
from functools import lru_cache

# Includes the upstream transfer rule, tie handling, force finish and anti-loop resampling.
_EXPLICIT_SHA = "8335fd9ff02f3cfb910e5b93e2ca8624b1f28ab4e4f572fe06a4ac883feac725"


@lru_cache(maxsize=2)
def prepare_trial(step):
    try:
        source = textwrap.dedent(inspect.getsource(step))
    except (OSError, TypeError):
        return None
    if hashlib.sha256(source.encode()).hexdigest() != _EXPLICIT_SHA:
        return None

    # The caller already owns the input tape and applies history to the actual
    # accepted edits. A trial may read the history but must not publish its proposal.
    source = source.replace(
        "return_step_maps, block_start, step_maps, prev_token_ids):",
        "return_step_maps, block_start, step_maps, prev_token_ids, *, known_input):",
    )
    source = source.replace("old_block = curr_input_ids.tolist()", "old_block = known_input")
    before, rest = source.split("    # --- Record history ---", 1)
    source = before + "    # --- Step maps" + rest.split("    # --- Step maps", 1)[1]
    start = source.index("    curr_input_ids[mask_transfer_index] =")
    end = source.index("    # --- Indel detection", start)
    source = (
        source[:start] + "    curr_input_ids.copy_(torch.where(edit_transfer_index, e_x,\n"
        "        torch.where(mask_transfer_index, x, curr_input_ids)))\n\n" + source[end:]
    )
    namespace = dict(step.__globals__)
    exec(compile(source, "<xgrammar-llada-proposal>", "exec"), namespace)
    return namespace[step.__name__]
