# Architecture

citeformer is deliberately thin. The hard technical work — token masking, CSL rendering, PDF extraction, NLI — already lives in well-maintained dependencies. Our job is to compose them behind a single honest API.

## Six-layer dependency order

```
CLI → orchestration (Citeformer) → verify → render → backends → grammar → core
```

Upper layers depend only on lower. A render module must never import from backends; a backend must never reach up into orchestration. Break this and the refactor radius explodes.

## Piggyback-first

Before writing new code, ask: is this already done by one of these?

| We piggyback on | For |
| --- | --- |
| **XGrammar** / **llguidance** | Grammar-level token masking at generation time |
| **transformers** (HF) | Running local causal LMs |
| **vLLM** | High-throughput inference with `--guided-decoding-backend` |
| **llama.cpp** (`llama-cpp-python`) | CPU / Apple Silicon inference with GBNF grammars |
| **openai** / **anthropic** / **google-genai** / **mistralai** | API-provider generation clients (the `openai` SDK is also the wire client for OpenRouter) |
| **lark** | Authoring the citation grammar before handing off to the decoder |
| **httpx** + **diskcache** | Metadata fetchers (Crossref, arXiv) with polite caching |
| **pypdf** / **grobid-client-python** | PDF text extraction — pypdf default, GROBID opt-in for cleaner scientific-paper parsing |
| **readability-lxml** | URL extraction |
| **DeBERTa-v3-MNLI** (via transformers) | NLI entailment for `verify()` |
| **pydantic** + **typer** + **rich** | Types, CLI, pretty output |

The parts citeformer owns are the glue plus the render layer: the citation grammar shape (§10.1), the CSL-JSON source metadata contract (§10.2), the output pydantic models (§10.3), the inline-marker-to-reference coupling, the orchestration loop, and the six hand-written CSL formatters (APA 7, MLA 9, Chicago author-date, IEEE, Nature, Vancouver — see [ADR-004](../decisions/004-citeproc-rewrite.md)). Everything else is a composition.

## Phase plan

v0.1.0 first shipped on 2026-04-24; the current release is whatever `src/citeformer/_version.py` says, with history in `CHANGELOG.md`. Each phase below was a mergeable milestone with its own exit criterion; see the frozen genesis at [`docs/spec/v0.md`](../spec/v0.md) for the original plan.

| Phase | Scope | Exit criterion |
|---|---|---|
| **P0** | Scaffolding: pyproject, CI, docs skeleton, .claude/ | `make lint && make test && make docs-build` green; v0.0.1 publishes to TestPyPI |
| **P1** | Core types: `Source`, `Citation`, `Reference`, `GenerationResult`, `Policy`, `Backend` ABC | Contracts locked; mock backend works end-to-end |
| **P2** | HF backend with grammar-level logit enforcement (the flagship) | Smoke test: given N sources, model cannot emit `[N+k]` for any `k > 0`, across 100+ prompts |
| **P3** | Deterministic CSL reference rendering (home-grown, see [ADR-004](../decisions/004-citeproc-rewrite.md)) | APA 7, MLA 9, Chicago author-date, IEEE, Nature, Vancouver render cleanly on the fixture set |
| **P4** | Metadata adapters: DOI, arXiv, PDF, URL, BibTeX, Zotero | VCR-backed CI tests plus a live smoke script |
| **P5** | vLLM and llama.cpp backends | All three local backends pass the same conformance suite |
| **P6** | NLI verification + hand-curated AI-papers benchmark | Coverage report shows support-rate gains; see `benchmarks/README.md` |
| **Polish** | REQUIRED progression fix ([ADR-009](../decisions/009-bounded-content-required.md)), real CLI, examples as living reports | ADR-009 integration test passes; `citeformer` CLI covers generate/verify/render; `examples/` has runnable scripts with findings READMEs |
| **Expansion** | Marker-shape enum ([ADR-011](../decisions/011-configurable-marker-styles.md)), OpenAI + Anthropic + Gemini + Mistral API backends, threshold calibration, multi-prompt + ALCE benchmarks, literature-review notebook, HF Space demo, GROBID PDF extractor | Seven backends pass a shared contract; 40-run multi-prompt sweep reports 0.0 ± 0.0 fabrication; PREPRINT.md describes the v0.1 design + evaluation |
| **P7 (shipped)** | v0.1.0 on PyPI + GitHub Release | `pip install citeformer==0.1.0` works; docs built on RTD; CI green across Python 3.11–3.14 |
| **v0.2.0 (shipped)** | Gemini + Mistral backends, richer PDF extraction, ALCE harness | See `CHANGELOG.md` |
| **v0.3.x (shipped)** | Async surface end-to-end (ADRs 014–017), OpenRouter + Fireworks + Together backends (ten total), token usage on results; patch releases for docs and metadata | See `CHANGELOG.md` |

Next-up (scope TBD): full-ALCE reproducibility (ASQA / QAMPARI / ELI5), per-chunk NLI during generation, streaming refinements on API backends, and a possible `citeformer-ts` sibling if ecosystem demand materialises.

## Tiered enforcement — where the masking runs

v0.1 framed the API/local split as "schema-tier vs logit-tier". That's still roughly right, but the more useful question is **where the constraint runs and what form it takes**: an in-process grammar, the same grammar inside a provider, a JSON schema handed to a provider, or a provider's own citation system. The per-backend table with what each mechanism covers is in [Guarantees](../guarantees.md); this is the implementation view:

| Backend             | Where the masking runs       | Mechanism                                    | Notes |
|---------------------|------------------------------|----------------------------------------------|-------|
| `HFBackend`         | In-process                   | XGrammar `LogitsProcessor`                   | The flagship — you own the runtime. |
| `VLLMBackend`       | In-process                   | XGrammar / llguidance via `GuidedDecodingParams` | Linux/CUDA only. |
| `LlamaCppBackend`   | In-process                   | Native GBNF (`Llama(grammar=...)`)           | CPU + Metal + CUDA. |
| `OpenAIBackend`     | Provider runtime             | Strict JSON schema                           | OpenAI documents strict mode as constrained decoding on `gpt-4o-2024-08-06+` and successors ([Aug 2024 announcement](https://openai.com/index/introducing-structured-outputs-in-the-api/)). Bounds the `citations` array; segment text is free-form, and marker-shaped strings in it are escaped when segments are flattened (same for every JSON-schema backend). |
| `AnthropicBackend`  | Provider runtime             | Native Citations API + `cache_control`       | Provider enforces that every cite references a supplied document. Prompt-caching on by default — repeat-source RAG bills cache-read prices on subsequent calls. |
| `OpenRouterBackend` | Provider runtime (per upstream) | Strict JSON via OpenAI wire format        | Routes to Anthropic / OpenAI / Google / Mistral / Groq / Fireworks / Together / Cohere. `provider.require_parameters: true` (default) only routes to upstreams that accept the `response_format` parameter; how each upstream enforces it is up to that upstream. |
| `FireworksBackend`  | Provider runtime             | **Native GBNF** (`type: grammar`)            | Token-level masking on a hosted API: citeformer's `cite-id` GBNF rule is dropped in unchanged via Fireworks's [grammar mode](https://docs.fireworks.ai/structured-responses/structured-output-grammar-based). Same constraint that masks logits inside `HFBackend`, just running on Fireworks's GPUs. |
| `TogetherBackend`   | Provider runtime             | Strict `json_schema`                         | Together's `json_schema` mode on open-weight upstreams (Llama / Qwen / DeepSeek / …). citeformer doesn't verify whether it's token masking. |
| `GeminiBackend`     | Provider runtime             | `response_schema` (OpenAPI subset)           | Gemini 1.5+ / 2.x structured output. citeformer doesn't verify whether it's token masking. |
| `MistralBackend`    | Provider runtime             | `response_format` strict JSON                | `mistral-large-2411+`. citeformer doesn't verify whether it's token masking. |

All ten backends produce the same `GenerationResult`; the orchestration, verify, and render layers are backend-agnostic. Choosing between in-process and provider-side enforcement is partly operational (host the model or pay someone to) and partly about trust: in-process you can inspect the whole path, provider-side you rely on the provider's implementation.

The bibliography pipeline is unchanged regardless: references are rendered deterministically by our home-grown formatters, never by the model.

### Token usage + cost

API-backend `GenerationResult` carries a `usage: TokenUsage | None` field with `input_tokens`, `output_tokens`, optional `cache_creation_input_tokens` / `cache_read_input_tokens` (Anthropic prompt-caching), and `cost_credits` (OpenRouter exposes a per-call cost in OR credits — 1 credit ≈ $1 USD by default but the unit is credits, not dollars; other providers leave it `None` and consumers price tokens themselves). Local backends leave `usage = None` — token accounting is meaningless when you control the runtime.
