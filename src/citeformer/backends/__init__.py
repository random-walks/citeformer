"""Backend implementations for citeformer.

Each backend adapts a model runtime to the common `Backend` ABC (see `base.py`).
Only the `Backend` ABC and `MockBackend` are re-exported here because they
have no optional-extra dependencies. Import the real backends directly from
their submodules — they each require the matching extra.

**Local backends (logit-layer enforcement, in-process):**

- ``citeformer.backends.hf.HFBackend`` needs ``pip install citeformer[hf]``.
- ``citeformer.backends.llamacpp.LlamaCppBackend`` needs ``[llamacpp]``.
- ``citeformer.backends.vllm.VLLMBackend`` needs ``[vllm]`` (Linux/CUDA only).

**API backends.** Enforcement runs provider-side and the mechanism differs:
Fireworks runs citeformer's GBNF, the JSON-schema backends bound citation
ids with an enum, and Anthropic uses its native Citations API. Only the
grammar backends are token-level by construction; for the schema backends
citeformer relies on the provider honouring the schema:

- ``citeformer.backends.openai.OpenAIBackend`` needs ``[openai]``.
  Strict JSON schema; OpenAI documents this as constrained decoding on
  ``gpt-4o-2024-08-06+`` and successors.
- ``citeformer.backends.anthropic.AnthropicBackend`` needs ``[anthropic]``.
  Adapter over Anthropic's native Citations API — provider enforces that
  every cite references a supplied document.
- ``citeformer.backends.gemini.GeminiBackend`` needs ``[gemini]``.
  Constrained generation via ``response_schema`` (OpenAPI-subset).
- ``citeformer.backends.mistral.MistralBackend`` needs ``[mistral]``.
  Strict JSON schema (``mistral-large-2411+``).
- ``citeformer.backends.openrouter.OpenRouterBackend`` needs ``[openrouter]``.
  Multi-provider routing on the OpenAI wire format with
  ``provider.require_parameters`` so requests only route to upstreams
  that accept the strict ``response_format``.
- ``citeformer.backends.fireworks.FireworksBackend`` needs ``[fireworks]``.
  Token-level masking on a hosted API: Fireworks's native GBNF grammar
  mode accepts citeformer's ``cite-id`` rule unchanged, so the same
  constraint that masks logits inside ``HFBackend`` runs inside the
  Fireworks runtime.
- ``citeformer.backends.together.TogetherBackend`` needs ``[together]``.
  Strict ``json_schema`` mode on Together's
  open-weight upstream models (Llama, Qwen, DeepSeek, …).

Per-backend enforcement table: ``docs/guarantees.md``.
"""

from __future__ import annotations

from citeformer.backends.base import Backend
from citeformer.backends.mock import MockBackend

__all__ = ["Backend", "MockBackend"]
