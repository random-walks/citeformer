# Guarantees

What citeformer enforces, per backend, and by which mechanism.

## How the citation rule reaches the model

The rule is always the same: a citation may only point at one of the `N` sources you passed in. How it's enforced depends on the backend.

| Backend | Where it runs | Mechanism | Token-level? |
|---|---|---|---|
| `HFBackend` | In-process | citeformer's GBNF `cite-id` rule compiled by XGrammar (or llguidance) into a `LogitsProcessor` | **Yes.** Out-of-scope tokens are masked before sampling. |
| `VLLMBackend` | In-process | Same GBNF via vLLM `GuidedDecodingParams` (XGrammar default, llguidance optional) | **Yes.** |
| `LlamaCppBackend` | In-process | Same GBNF via `LlamaGrammar.from_string` | **Yes.** |
| `FireworksBackend` | Provider | Same GBNF, unchanged, via `response_format={"type": "grammar"}` | **Yes**, provider-side: Fireworks documents grammar mode as constrained decoding. We can't observe their sampler. |
| `OpenAIBackend` | Provider | Strict JSON schema (`strict: true`); citation ids are an `enum` of `1..N` | **Yes**, provider-side: OpenAI documents strict Structured Outputs as constrained decoding. |
| `TogetherBackend` | Provider | Strict `json_schema` (inherited from `OpenAIBackend`) | **Provider-dependent.** Together constrains output to the schema; citeformer doesn't verify whether that's token masking or validation. |
| `GeminiBackend` | Provider | `response_schema` (OpenAPI subset) with integer `enum` on citation ids | **Provider-dependent.** Gemini constrains output to the schema; citeformer doesn't verify whether that's token masking or validation. |
| `MistralBackend` | Provider | Strict `json_schema` (`strict: true`) | **Provider-dependent.** Same caveat as Gemini. |
| `OpenRouterBackend` | Provider (routed) | Strict JSON schema forwarded to the upstream; `provider.require_parameters: true` by default | **Depends on the upstream.** `require_parameters` only routes to upstreams that accept the `response_format` parameter; how each upstream enforces it is up to that upstream. With `require_provider_parameters=False` an upstream may ignore the schema. |
| `AnthropicBackend` | Provider | Native Citations API: documents are passed as content blocks and Claude returns citation blocks that reference them by index | **No grammar or schema.** The guarantee is the Citations API's: citations reference supplied documents. citeformer converts them to markers. |

`MockBackend` (tests only) returns scripted text and enforces nothing.

What citeformer itself does after generation, on every backend:

- **Free-form text on the JSON-schema backends.** The schema bounds each segment's `citations` array; the segment's `text` is free-form, so the model can type a marker-shaped string into it (a literal `[7]`, say). When citeformer flattens the segments into text it escapes those strings by inserting an invisible U+2060 WORD JOINER after the opening delimiter (`[7]` becomes `[\u20607]`). The text still reads the same, but the parser no longer sees a marker there, so the only citations are the ones built from the `citations` array. The escape is applied for the active marker style. If you post-process `result.text` and want the plain characters back, `text.replace("\u2060", "")` restores them; the result then no longer round-trips through the parser.
- **Out-of-range ids.** The parser drops any marker whose id is outside `1..N` (`N` = number of sources passed in) and logs a warning on the `citeformer.citeformer` logger listing the dropped ids. The marker text stays in `result.text`, so the spans of the remaining citations are unchanged; it just isn't in `result.citations` or the reference list. This is the backstop for backends that don't enforce the range themselves (Anthropic, `MockBackend`, an upstream that ignored the schema).

Before 0.4.0 both kinds of marker ended up in `result.citations`.

## What holds on every backend

| Property | Status |
|---|---|
| Reference list renders deterministically | **Yes.** The model never touches it; six hand-written formatters (APA 7, MLA 9, Chicago author-date, IEEE, Nature, Vancouver). |
| Every citation in `result.citations` has a matching reference, and vice versa | **Yes.** Out-of-range ids are dropped by the parser; the rest are coupled at render time. |
| Claim is actually supported by the cited source | **Checked** by NLI entailment via `verify()`. |
| Sentence without a citation is actually non-factual | **Flagged** by the NLI coverage check in `verify()`. |

All ten backends produce the same `GenerationResult`, so verify / render / streaming work the same way across them.

## What's *not* enforced

- **Claim truth.** citeformer enforces that *if* a claim is cited, the citation points at a real source; and via `verify()`, that the source entails the claim. It does *not* verify the source itself is correct. Garbage in, cited garbage out.
- **Policy appropriateness.** You pick a `citation_policy` (`required`, `quotes_only`, `auto`). citeformer enforces the grammar that policy implies — it doesn't decide for you whether that policy is right for your domain.
- **Retrieval quality.** citeformer is downstream of your retriever. If you retrieved irrelevant chunks, the model has to cite them anyway (or hit the coverage-flag branch of `verify()`).
- **Natural sentence length under REQUIRED.** The `REQUIRED` policy bounds per-sentence content at 240 characters (configurable) to guarantee progression on small models — see [ADR-009](decisions/009-bounded-content-required.md) for the structural fix to the [ADR-007](decisions/007-required-policy-progression-gap.md) stall. Sentences that would naturally run longer get clipped mid-clause, with the citation landing at clip point. Tune `max_content_chars` higher for very long-sentence technical writing, or pass `None` to disable bounding entirely.

## Why the distinction matters

- **In-process grammar** (HF, vLLM, llama.cpp): the sampler never sees an out-of-scope token, and you can inspect the whole path.
- **Provider-side grammar or schema** (Fireworks, OpenAI, Together, Gemini, Mistral, OpenRouter): the rule is handed to someone else's runtime. When the provider honours it, the returned citation ids are in scope. You are trusting their implementation; citeformer escapes markers typed into the free-form text and drops out-of-range ids either way.
- **Provider-native** (Anthropic Citations API): the provider's own citation system is the guarantee. We adapt its shape into `GenerationResult` and add no enforcement on top.

For most applications the downstream result is the same: the cite ids you get back are in scope. The difference matters if you're writing a threat model or need to audit the enforcement yourself.

## Live evidence

- [Adversarial](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-1--adversarial-100--0-fabrication): prompt explicitly demands `[7]` and `[8]` when only 6 sources are in scope. Baseline complies (100% fab); citeformer structurally can't (0%). Local HF backend.
- [40-run multi-prompt sweep](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-5--multi-prompt-sweep-structural-guarantee-is-prompt-invariant): 0.0 ± 0.0 fabrication across every (prompt, model, seed) cell. Local HF backend.
- [OpenAI + Anthropic live-API tests](https://github.com/random-walks/citeformer/blob/main/tests/integration/test_api_backends_live.py): env-gated integration suite that hits production endpoints and verifies the structural invariant holds end-to-end.

## Further reading

- [Architecture](reference/architecture.md) — the 6-layer design, the piggyback map, and the per-backend enforcement section.
- [Contracts](reference/contracts.md) — the three §10 invariants that govern versioning.
- [PREPRINT](https://github.com/random-walks/citeformer/blob/main/PREPRINT.md) — longer design + evaluation write-up.
