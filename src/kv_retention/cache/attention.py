"""Memory-efficient attention for both models, registered with `transformers`.

gpt-oss adds a learned sink to every attention head: one more entry in the softmax, with a
logit per head and no value. `transformers` implements it in its eager attention only,
which stores the weights of every head. Its SDPA function would leave the sink out without
an error. Here the sink is one more key. It has a logit that does not depend on the query,
because queries and keys get an additional dimension: 1 in every query, 0 in every key and
the logit in the key of the sink.
"""

import torch
from torch.nn.functional import pad, scaled_dot_product_attention
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

NAME = "kv_retention"


def attention(module, query, key, value, attention_mask, scaling=None, s_aux=None, **kwargs):
    if s_aux is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, **kwargs
        )
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    rows, columns = query.shape[-2], key.shape[-2]
    if attention_mask is None and rows > 1:
        if rows != columns:
            raise ValueError("a mask is required if there are cached tokens")
        attention_mask = torch.ones(rows, rows, dtype=torch.bool, device=query.device).tril()
        attention_mask = attention_mask[None, None]
    if attention_mask is not None:
        attention_mask = pad(attention_mask, (0, 1), value=True)

    query = pad(query, (0, 1), value=1.0)
    key = pad(key, (0, 1, 0, 1))  # one more dimension, and one more key: the sink
    key[..., -1, -1] = s_aux.to(key.dtype)[None, :] / scaling
    value = pad(value, (0, 0, 0, 1))
    output = scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, scale=scaling
    )
    return output.transpose(1, 2).contiguous(), None


AttentionInterface.register(NAME, attention)
# Without this, calls that pass no masks would lose the attention window of gpt-oss.
AttentionMaskInterface.register(NAME, sdpa_mask)
