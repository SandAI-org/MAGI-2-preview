# Explicit attention providers

With no explicit provider, Preview and Refiner retain their existing native attention/CP routes and architecture selection. Preview loads its same FA3/sink libraries when the native route is called rather than at model-module import. Refiner's rotary import and backend selection are unchanged. No checkpoint parameters, default compiler mode, sampler, or native numerical operations are changed.

An integration can replace the attention/CP boundary without replacing the model, sampler, routing, or weights. For a provider whose compiled route has not been independently verified, use eager native model blocks. The following example requires a fresh process, before any native model imports:

```python
import sys

from magi_compiler.config import CompileMode, get_compile_config

from inference.infra.attention_backends import attention_factories

if any(name in sys.modules for name in (
    "inference.model.magi2_preview", "inference.model.magi2_refiner"
)):
    raise RuntimeError("Initialize this eager integration in a fresh process before native model imports.")

# config is a caller-provided Magi2Config; configuration loading is unchanged.
compiler_config = get_compile_config()
previous_mode = compiler_config.compile_mode
try:
    compiler_config.compile_mode = CompileMode.NONE
    from inference.pipeline.pipeline import Magi2Pipeline

    with attention_factories(preview=preview_factory, refiner=refiner_factory):
        pipeline = Magi2Pipeline(config)
finally:
    compiler_config.compile_mode = previous_mode
```

The pinned MagiCompiler copies its default configuration when `@magi_compile` is applied during module import. `CompileMode.NONE` returns the original class without installing its compilation wrapper. Restoring the previous default also runs if construction fails, but the classes imported under `NONE` remain eager for this process. Changing the default only around construction or forward cannot disable wrappers already installed by a prior import. Do not reload native model modules to work around this: their custom operators are registered globally. The pinned compiler exposes no public universal uncompile API.

This temporary compiler-default change is **process-global**, not thread-local. Serialize the first native imports and initialization, or use a dedicated fresh process; unrelated concurrent decorators could otherwise capture the temporary mode. This is distinct from the `ContextVar` isolation of attention factory selections below. A provider with independently verified graph-safe execution may retain native compilation instead, importing the pipeline normally and scoping only its attention factories around construction. Ensuring that provider's compilation compatibility is the integration's responsibility.

Each factory receives the corresponding `AttentionConfig` and returns a callable. The callable is captured by each Attention instance during construction. Scope the context around model/pipeline construction on **each distributed rank**. It is not a process-wide forward monkeypatch, and changing a later construction scope does not alter existing models. `None` selects the native implementation for that stage. Nested scopes explicitly select both stages and restore their enclosing selection on exit, including exceptions. Providers must not add model parameters.

## Preview callable

```python
backend(
    q, k, v,
    *,
    cu_seqlens_q,
    cu_seqlens_k,
    cp_split_sizes,
    attn_softcap,
    attn_sinks,
) -> output
```

Q/K/V are `[1, local_tokens, heads, head_dim]` after the original inverse modality permutation and RoPE. The callable owns the native-equivalent BF16 conversion, forward/inverse CP exchange, and local sink-head selection. `cu_seqlens_q/k` contain global packed sequence boundaries or are `None`; `cp_split_sizes` is the original tensor containing potentially uneven local lengths. `attn_sinks` is the full optional `[sink_count, query_heads]` parameter. Output must be `[local_tokens, query_heads, head_dim]` in the original order.

A sink participates in the softmax denominator exactly once. It is not a value-bearing token. Preserve packed conditional/unconditional/padding sample isolation and any softcap semantics. In the native BF16 Preview path, real-key attention output is first rounded to BF16, then corrected for sinks in FP32 and rounded again to the output dtype. A mathematically equivalent single-round fusion need not reproduce that numerical contract. Native output modality permutation, sigmoid gating, and projection run after the provider returns.

## Refiner callable

```python
backend(
    q, k, v,
    *,
    cp_split_sizes,
    q_ranges=None,
    k_ranges=None,
    attn_type_map=None,
    max_seqlen_q=None,
    auto_range_merge=False,
    sparse_load=False,
) -> output
```

The input/output layout and communication ownership are the same as Preview. `cp_split_sizes` is the original list. For local attention, all sparse range/type metadata is passed unchanged from the official handler. Preserve its exact query/KV visibility and range-union semantics; do not silently replace it with dense, causal, or one-dimensional sliding-window attention. Absent `q_ranges` identifies native non-local mode: an injected provider must preserve its dense semantics or reject it explicitly, not silently fall back. With no provider, the original native dense helper remains unchanged. Native modality permutation and optional gating remain outside the provider.

Refiner continues using its existing FlashAttention rotary implementation; this API changes neither its loading nor its formula.

## Dependencies and validation boundary

The provider module itself imports neither PyTorch nor GPU backend packages. Models still require their ordinary PyTorch, Triton, MagiCompiler, and MoE dependencies. No fake GPU extension or fake model is installed. An injected provider must implement its own execution/compilation compatibility; use an eager integration until its compiled route is independently verified.

The stdlib-only tests validate factory scope, capture, rejection, thread isolation, and import laziness. Real-dependency CPU checks can validate module imports, parameter signatures, and helper dispatch with explicitly substituted GPU-kernel boundaries. They do not validate native GPU numerics, gradients, compilation, checkpoint loading, or distributed execution. Those require separate actual-device tests using the pinned runtime and real model inputs.
