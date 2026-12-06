# citeformer

[![PyPI](https://img.shields.io/pypi/v/citeformer?color=blue)](https://pypi.org/project/citeformer/)
[![Docs](https://readthedocs.org/projects/citeformer/badge/?version=latest)](https://citeformer.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/random-walks/citeformer/blob/main/LICENSE)
[![Python](https://img.shields.io/pypi/pyversions/citeformer)](https://pypi.org/project/citeformer/)
[![CI](https://github.com/random-walks/citeformer/actions/workflows/ci.yml/badge.svg)](https://github.com/random-walks/citeformer/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/random-walks/citeformer/branch/main/graph/badge.svg)](https://codecov.io/gh/random-walks/citeformer)

***Verifiably cited text from language models: citation markers constrained to the sources you supply.***

![Side-by-side: baseline HF generation happily emits [7] and [8] when only 6 sources are in scope; citeformer's grammar mask makes [7]/[8] token-impossible to sample](https://raw.githubusercontent.com/random-walks/citeformer/main/benchmarks/findings/figures/cover-annotated.png)

### What it does — one paragraph for everyone

Language models hallucinate citations. Ask GPT-4, Claude, or an open-source model to cite "source [7]" when you only gave it six sources and it will often invent `[7]`, `[8]`, sometimes `[42]`. citeformer stops that at decode time. Before the model picks its next token, we compile a tiny grammar that only admits citation markers pointing at sources you actually supplied, and we hand that grammar to the decoder. On the local backends, an out-of-scope marker cannot be sampled at all; on the API backends the rule is handed to the provider as a grammar, a JSON schema, or (Anthropic) its own Citations API (see [guarantees](https://citeformer.readthedocs.io/en/stable/guarantees.html) for exactly what each tier covers). Bibliographies are rendered deterministically by the library in six academic styles (APA, MLA, Chicago, IEEE, Nature, Vancouver), and every emitted claim can be NLI-verified against its cited source after the fact. Install with `uv add citeformer` (or `pip install citeformer`), or run the [Gradio demo](https://github.com/random-walks/citeformer/tree/main/hf-space) locally.

### What makes it interesting — for the applied-AI crowd

> If you've read the jsonformer source or thought about logit-layer structured output, skip to [Backends](#backends).

- **Logit-masked GBNF.** The `cite-id` terminal is compiled per call to `"[" ("1" | "2" | ... | "N") "]"` and handed to [XGrammar](https://github.com/mlc-ai/xgrammar) (default) or [llguidance](https://github.com/guidance-ai/llguidance). Out-of-scope tokens get masked to zero probability before sampling — the sampler *never sees them*. This is structural, not rejection-sampled.
- **Ten backends, one `GenerationResult`, enforcement stated per provider.** HF + vLLM + llama.cpp mask tokens in-process via XGrammar / llguidance / GBNF. **Fireworks** takes citeformer's GBNF *unchanged* through its native `type: grammar` mode, so the same `cite-id` rule masks tokens inside the Fireworks runtime. OpenAI, Gemini, Mistral and Together get a JSON schema whose citation array is an enum of in-scope ids; OpenAI documents strict mode as constrained decoding, while for the others citeformer relies on the provider honouring the schema and can't see how it does so. OpenRouter passes the strict schema to whichever upstream it routes to. Anthropic doesn't use a grammar or schema at all: it's adapted from the native Citations API. Per-backend detail: [guarantees](https://citeformer.readthedocs.io/en/stable/guarantees.html). All collapse to the same typed output for downstream verify / render / streaming.
- **The model never touches the bibliography.** Six hand-written CSL formatters (~1 kLOC, no citeproc-py dependency — see [ADR-004](https://citeformer.readthedocs.io/en/stable/decisions/004-citeproc-rewrite.html)) render references deterministically. 300 locked snapshots pin the formatter outputs.
- **Verify is real, not a hit rate.** `result.verify()` runs DeBERTa-v3-large-MNLI over every (source content, cited sentence) pair and returns a typed `VerificationReport` — with a coverage check for uncited-but-entailed sentences. Threshold calibration + the honest bimodal-score finding live in [benchmarks/README.md#finding-4](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-4--nli-threshold-calibration-deberta-v3-large-is-bimodal).
- **0 fabrications in 40 runs.** 4 prompt shapes × 2 models × 5 seeds in [`benchmarks/multiprompt_sweep.py`](https://github.com/random-walks/citeformer/blob/main/benchmarks/multiprompt_sweep.py). On the local backends that is expected by construction: the grammar mask leaves nothing to vary.

### Hi, I'm [Blaise](https://blaiseoss.com) — how this got built

Hi — I'm [Blaise Albis-Burdige](https://blaiseoss.com) ([@blaiseab](https://github.com/blaiseab)). I wrote citeformer on and immediately around a trip to [Ramp's](https://ramp.com) NYC office. On the subway ride up I was rereading [jsonformer](https://github.com/1rgs/jsonformer) by [@1rgs](https://github.com/1rgs) — partly to sharpen my intuition for how the applied-AI folks at Ramp think about structured output, partly because jsonformer is one of those projects whose core insight ("don't prompt it; constrain the token distribution") has aged extraordinarily well. By the time I got off the train I was convinced the same move applied to RAG citations, which are — empirically, in 2026 benchmarks — wrong [14–95% of the time depending on what you measure](https://arxiv.org/search/?query=RAG+citation+fabrication&searchtype=all). jsonformer has been dormant since early 2024; no successor had applied the insight to citation markers. This is that successor. The heavy lifting lives in dependencies I didn't write (XGrammar, transformers, vLLM, DeBERTa, httpx, pypdf, GROBID, readability) — citeformer's contribution is the composition plus the six §10 contracts that keep the seams honest as the surface grows. Paper-shaped write-up: [PREPRINT.md](https://github.com/random-walks/citeformer/blob/main/PREPRINT.md).

> **Status**: alpha, on [PyPI](https://pypi.org/project/citeformer/). Ten backends (HF + vLLM + llama.cpp local; Fireworks, OpenAI, Anthropic, OpenRouter, Together, Gemini, Mistral API), six hand-written CSL styles, deterministic bibliography rendering, and claim-level NLI verification. Follow [CHANGELOG.md](https://github.com/random-walks/citeformer/blob/main/CHANGELOG.md) for the full change log.

## Why structural, not statistical

Language models still cite sources that don't exist, including in RAG setups where the right sources are in the prompt. Prompting reduces this but doesn't eliminate it, and post-hoc verification only catches it after the fact. citeformer takes the **structural** route: make the invalid marker token-impossible before the model reaches the decision point.

It does that in three independent ways:

- **Citation markers can't be fabricated.** `[N]` where `N > len(sources)` is token-impossible to sample on the local backends and on Fireworks's grammar mode. On the JSON-schema API backends the citation ids are enum-bounded by the provider's structured-output mode, and Anthropic's Citations API only references documents you passed in (see [guarantees](https://citeformer.readthedocs.io/en/stable/guarantees.html) for what each covers). Measured on the local HF backend across [40 multi-prompt runs](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-5--multi-prompt-sweep-structural-guarantee-is-prompt-invariant): **0% fabrication on every prompt × model × seed triple**.
- **Bibliographies are rendered by the library, not the model.** Six styles, deterministic output, [300 locked snapshots](https://github.com/random-walks/citeformer/tree/main/tests/unit/test_csl_suite).
- **Every citation is claim-verifiable.** `result.verify()` runs NLI entailment per cite and returns a structured `VerificationReport` — not just a hit rate.

## Install

```bash
# Core only — no model backend, just the types + rendering + metadata adapters.
uv add citeformer
# (or: pip install citeformer — every extra below works the same way with pip)

# Local backends — masking runs in-process via XGrammar / llguidance / GBNF.
uv add 'citeformer[hf]'               # HuggingFace transformers + XGrammar
uv add 'citeformer[llamacpp]'         # llama.cpp native GBNF
uv add 'citeformer[vllm]'             # vLLM guided-decoding (Linux/CUDA only)

# API backends — enforcement happens on the provider side; the mechanism differs
# per provider (grammar, JSON schema, or Anthropic's Citations API). See docs/guarantees.md.
uv add 'citeformer[openai]'           # Structured Outputs strict=true
uv add 'citeformer[anthropic]'        # Citations API adapter (with prompt-caching on)
uv add 'citeformer[openrouter]'       # Multi-provider routing (anthropic/.., openai/.., google/..)
uv add 'citeformer[fireworks]'        # Native GBNF — drops citeformer's grammar in unchanged
uv add 'citeformer[together]'         # Strict json_schema on open-weight upstreams
uv add 'citeformer[gemini]'           # response_schema constrained generation
uv add 'citeformer[mistral]'          # Strict JSON schema

# NLI verification (DeBERTa-v3-MNLI).
uv add 'citeformer[verify]'

# Cross-platform kitchen sink (HF + llama.cpp + verify; excludes vLLM).
uv add 'citeformer[all]'
```

Python 3.11+ (tested through 3.14). Apache-2.0.

**Try the demo.** The [HF Space app](https://github.com/random-walks/citeformer/tree/main/hf-space) runs the adversarial "100% → 0% fabrication" swing on CPU in a local Gradio UI (`python app.py` inside `hf-space/`; the hosted Space is offline for now). The [literature-review notebook](https://github.com/random-walks/citeformer/blob/main/examples/08_literature_review.ipynb) walks end-to-end from arXiv fetch → grammar-constrained generation → NLI verification → APA-7 bibliography on a laptop-friendly 500 MB model.

## Quickstart

```python
from citeformer import Citeformer, Policy, Source
from citeformer.backends.hf import HFBackend

sources = [
    Source.from_doi("10.1038/s41586-023-06221-2"),
    Source.from_arxiv("2305.14627"),
    Source(
        metadata={
            "id": "poe-raven",
            "type": "book",
            "title": "The Raven",
            "author": [{"family": "Poe", "given": "Edgar Allan"}],
            "issued": {"date-parts": [[1845]]},
        },
        content="Once upon a midnight dreary...",
    ),
]

cf = Citeformer(
    backend=HFBackend(model="microsoft/Phi-3.5-mini-instruct"),
    style="apa-7",
    citation_policy=Policy.REQUIRED,
)
result = cf.generate(prompt="Summarize the three works.", sources=sources)

print(result.text)               # "Poe's The Raven opens... [3] BERT introduced... [2]"
for ref in result.references:
    print(ref.rendered)          # APA-7, rendered by the formatter — not the LLM

report = result.verify()         # NLI entailment per citation
print(f"{report.support_rate:.0%} of cites entailed by their source")
```

`result.text` cannot contain `[4]`. Not "unlikely to"; *cannot*, by grammar construction. Try more backends, styles, or the API tier with `from citeformer.backends.openai import OpenAIBackend` / `anthropic import AnthropicBackend`.

## Backends

Ten backends, one `Backend` ABC. The Enforcement column says how the citation rule reaches the model; [guarantees](https://citeformer.readthedocs.io/en/stable/guarantees.html) says what each mechanism does and doesn't cover:

| Backend            | Extra        | Enforcement                                | Where it lives                  | Notes |
|--------------------|--------------|--------------------------------------------|---------------------------------|-------|
| `HFBackend`        | `hf`         | In-process (XGrammar)                      | `citeformer.backends.hf`        | Flagship. Grammar-level token masking. |
| `LlamaCppBackend`  | `llamacpp`   | In-process (GBNF)                          | `citeformer.backends.llamacpp`  | Native GBNF via `llama-cpp-python`. CPU + Metal + CUDA. |
| `VLLMBackend`      | `vllm`       | In-process (XGrammar/llguidance)           | `citeformer.backends.vllm`      | vLLM guided decoding. Linux/CUDA only. |
| `FireworksBackend` | `fireworks`  | Provider-runtime (**native GBNF**)         | `citeformer.backends.fireworks` | Drops citeformer's `cite-id` grammar in unchanged via Fireworks's `response_format={"type":"grammar"}` mode. Token-level masking on a hosted API. |
| `OpenAIBackend`    | `openai`     | Provider-runtime (strict JSON)             | `citeformer.backends.openai`    | OpenAI Structured Outputs — live verified. |
| `AnthropicBackend` | `anthropic`  | Provider-native (Citations API)            | `citeformer.backends.anthropic` | Live verified. Prompt-caching on by default; real `messages.stream()` streaming; `cited_text` + `source_span` preserved on every Citation. |
| `OpenRouterBackend`| `openrouter` | Provider-runtime (per-upstream)            | `citeformer.backends.openrouter`| Multi-provider routing on the OpenAI wire format. `provider.require_parameters: true` (default) only routes to upstreams that accept the strict `response_format`. Reports per-call cost in OR credits. |
| `TogetherBackend`  | `together`   | Provider-runtime (strict `json_schema`)    | `citeformer.backends.together`  | Together's `json_schema` mode on open-weight upstreams (Llama / Qwen / DeepSeek). |
| `GeminiBackend`    | `gemini`     | Provider-runtime (`response_schema`)       | `citeformer.backends.gemini`    | Gemini's OpenAPI-subset structured output. |
| `MistralBackend`   | `mistral`    | Provider-runtime (strict JSON)             | `citeformer.backends.mistral`   | Mistral's `response_format` strict JSON schema. |
| `MockBackend`      | (core)       | Scripted                                   | `citeformer.backends.mock`      | For tests. Honors policies + marker styles. |

All produce the same `GenerationResult`, so verify / render / streaming work identically across backends. OpenAI + Anthropic are live-verified against production endpoints in [`tests/integration/test_api_backends_live.py`](https://github.com/random-walks/citeformer/blob/main/tests/integration/test_api_backends_live.py); Gemini + Mistral ship with fake-client coverage and the same schema contract. Full per-provider discussion: [architecture.md](https://citeformer.readthedocs.io/en/stable/reference/architecture.html#tiered-enforcement-where-the-masking-runs).

### API backends (quickstart)

OpenAI and Anthropic are live-tested against production endpoints (the other API backends use fake-client coverage) — see [`tests/integration/test_api_backends_live.py`](https://github.com/random-walks/citeformer/blob/main/tests/integration/test_api_backends_live.py).

```python
from citeformer import Citeformer, Policy, Source
from citeformer.backends.openai import OpenAIBackend       # uv add 'citeformer[openai]'
# from citeformer.backends.anthropic import AnthropicBackend  # uv add 'citeformer[anthropic]'

sources = [Source(metadata={"id": "poe", "type": "book", "title": "The Raven",
                            "author": [{"family": "Poe"}],
                            "issued": {"date-parts": [[1845]]}},
                  content="Once upon a midnight dreary...")]

# OpenAI uses strict JSON-schema mode (gpt-4o-2024-08-06+ only).
# Reads OPENAI_API_KEY from env; pass `client=...` or `api_key=...` to override.
cf = Citeformer(backend=OpenAIBackend(model="gpt-4o-mini"),
                style="apa-7", citation_policy=Policy.REQUIRED)
result = cf.generate(prompt="Describe the opening in one sentence.", sources=sources)
```

Where enforcement happens: **local** backends mask in-process via XGrammar / llguidance / GBNF, so out-of-scope citations are token-impossible to sample on your hardware. **Fireworks** runs the same GBNF inside its runtime. **OpenAI / Gemini / Mistral / Together** receive a strict JSON schema with the citation ids as an enum; OpenAI documents strict mode as constrained decoding, and for the others citeformer relies on the provider honouring the schema without being able to see the mechanism. The schema bounds the `citations` array only; the segment text is free-form, so citeformer escapes any marker the model types into it, and the parser drops ids outside `1..N` on every backend. **OpenRouter** forwards the strict schema and, by default, only routes to upstreams that accept it. **Anthropic** uses its own Citations API, which returns references to the documents you supplied rather than free-form markers. All collapse to the same `GenerationResult` for downstream verify / render. Per-call token usage and (on OpenRouter) per-call cost in OpenRouter credits are exposed on `result.usage`.

## Citation policies

`Policy` controls where citations are grammatically required:

| Policy        | Shape of valid output | When to use |
|---------------|-----------------------|-------------|
| `REQUIRED`    | Every sentence ends `content cite-group sent-end`. Cite or can't close. | Literature reviews, survey papers, anything where every claim needs provenance. |
| `QUOTES_ONLY` | Only `"..."` quoted spans require a trailing `cite-group`. | Mixed analytical prose — narrative is uncited, direct quotations are tracked. |
| `AUTO`        | `cite-group` is allowed anywhere, never required. `verify()` flags uncited-but-entailed sentences post-hoc. | Open-ended generation; NLI coverage check does the policing. |

Pass via `Citeformer(citation_policy=Policy.REQUIRED)` or per-call `cf.generate(..., policy=Policy.AUTO)`. See [`Policy`](https://github.com/random-walks/citeformer/blob/main/src/citeformer/core.py).

## Metadata adapters

Build `Source` objects from real-world inputs:

```python
Source.from_doi("10.1038/s41586-023-06221-2")      # Crossref → CSL-JSON
Source.from_arxiv("2305.14627")                     # arXiv API → CSL-JSON + abstract
Source.from_pdf("paper.pdf")                        # pypdf → title + body text
Source.from_pdf("paper.pdf", extractor="grobid")    # GROBID → author/abstract/section text
Source.from_url("https://example.com/article")      # readability-lxml + OpenGraph

# Bulk-load a library; each returns list[Source].
Source.from_bibtex("refs.bib")                      # BibTeX parser → CSL-JSON
Source.from_zotero("zotero-export.json")            # Zotero CSL JSON / Better BibTeX
```

All fetchers are cached on disk via `diskcache` (`~/.cache/citeformer/metadata/`, override with `CITEFORMER_CACHE_DIR`).

## Inline marker shapes

`[N]` collides with Markdown link syntax. Switch it out with `MarkerStyle`:

```python
from citeformer import MarkerStyle

cf = Citeformer(backend=backend, marker_style=MarkerStyle.PAREN)    # (1), (2) ...
cf = Citeformer(backend=backend, marker_style=MarkerStyle.CURLY)    # {1}, {2} ...
cf = Citeformer(backend=backend, marker_style=MarkerStyle.CARET)    # ^1, ^2 ...
```

The structural guarantee is identical across styles — the grammar's digit enum is bounded by `range(1, len(sources) + 1)` regardless of which delimiters surround it. See [ADR-011](https://citeformer.readthedocs.io/en/stable/decisions/011-configurable-marker-styles.html).

## Streaming

```python
stream = cf.stream(prompt="...", sources=sources)
for chunk in stream:
    print(chunk, end="", flush=True)
result = stream.finalize()    # full GenerationResult with parsed citations + refs
```

On the grammar backends the constraint applies to every chunk. HF and llama.cpp deliver true token-by-token streaming; the API backends chunk on sentence boundaries for UI progression.

## Evidence

All numbers below come from running scripts in [`benchmarks/`](https://github.com/random-walks/citeformer/tree/main/benchmarks) — reproducible on a commodity laptop with `uv run python -m benchmarks.<script>`.

![Multi-prompt summary](https://raw.githubusercontent.com/random-walks/citeformer/main/benchmarks/findings/figures/multiprompt-summary.png)

| Finding | Result | Script |
|---------|--------|--------|
| [Adversarial](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-1--adversarial-100--0-fabrication) | 100% → 0% fabrication swing when the prompt demands out-of-scope ids | `adversarial.py` |
| [Sweep](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-2--sweep-aggregate-0--0-fabrication-across-all-models) | 0 ± 0 fabrication across 13 runs (3 models × up to 5 seeds) | `sweep.py` |
| [Full-text premise](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-3--full-text-nli-premise-lifts-support-substantially-but-noisily) | Support rate lifts with full-text NLI premise — but the number is noisy, so we report that honestly | `sweep.py --premise fulltext` |
| [NLI calibration](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-4--nli-threshold-calibration-deberta-v3-large-is-bimodal) | DeBERTa-v3-large is bimodal; threshold isn't the right knob | `threshold_calibration.py` |
| [Multi-prompt](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md#finding-5--multi-prompt-sweep-structural-guarantee-is-prompt-invariant) | 0% fab across 40 runs (4 prompt shapes × 2 models × 5 seeds) — guarantee is prompt-invariant | `multiprompt_sweep.py` |

## Composition, not reinvention

citeformer's value is the **composition**, not the parts. The heavy lifting lives in established dependencies:

| We piggyback on | For |
|---|---|
| **XGrammar** / **llguidance** | Token-level logit masking at generation time |
| **transformers** / **vLLM** / **llama-cpp-python** | Running local models |
| **openai** / **anthropic** SDKs | API-provider generation |
| **lark** | Authoring citation grammars before hand-off to the decoder |
| **pydantic** | Immutable output schemas with `extra="forbid"` |
| **httpx** + **diskcache** | Metadata fetchers (Crossref, arXiv) with caching |
| **pypdf** | PDF text extraction |
| **readability-lxml** | URL extraction |
| **DeBERTa-v3-MNLI** (via transformers) | NLI entailment for `verify()` |
| **typer** + **rich** | CLI + pretty output |

The parts citeformer owns: citation grammar shape ([§10.1](https://citeformer.readthedocs.io/en/stable/reference/contracts.html#citation-marker-grammar)), CSL-JSON source contract ([§10.2](https://citeformer.readthedocs.io/en/stable/reference/contracts.html#source-metadata-shape)), output pydantic models ([§10.3](https://citeformer.readthedocs.io/en/stable/reference/contracts.html#output-schemas)), marker-to-reference coupling, the six bundled style formatters (APA 7, MLA 9, Chicago author-date, IEEE, Nature, Vancouver — [ADR-004](https://citeformer.readthedocs.io/en/stable/decisions/004-citeproc-rewrite.html)), the BibTeX parser, and the orchestration loop. Everything else is a composition.

## Examples

The [`examples/`](https://github.com/random-walks/citeformer/tree/main/examples) directory contains nine runnable examples (eight scripts and one notebook), each a living report:

| # | File | What it shows |
|---|------|---------------|
| 1 | [`01_quickstart_mock.py`](https://github.com/random-walks/citeformer/blob/main/examples/01_quickstart_mock.py) | Shortest possible demo — no ML, no extras |
| 2 | [`02_rag_with_hf_and_verify.py`](https://github.com/random-walks/citeformer/blob/main/examples/02_rag_with_hf_and_verify.py) | Full RAG pipeline with HF + NLI verify |
| 3 | [`03_standalone_rendering.py`](https://github.com/random-walks/citeformer/blob/main/examples/03_standalone_rendering.py) | All six styles on the same CSL-JSON item |
| 4 | [`04_fetch_and_render.py`](https://github.com/random-walks/citeformer/blob/main/examples/04_fetch_and_render.py) | DOI → Crossref → rendered reference |
| 5 | [`05_streaming.py`](https://github.com/random-walks/citeformer/blob/main/examples/05_streaming.py) | Realtime chunk streaming via `cf.stream()` |
| 6 | [`06_langchain_rag.py`](https://github.com/random-walks/citeformer/blob/main/examples/06_langchain_rag.py) | LangChain `Document` → `Source` → citeformer |
| 7 | [`07_llamaindex_rag.py`](https://github.com/random-walks/citeformer/blob/main/examples/07_llamaindex_rag.py) | LlamaIndex `NodeWithScore` → `Source` |
| 8 | [`08_literature_review.ipynb`](https://github.com/random-walks/citeformer/blob/main/examples/08_literature_review.ipynb) | Full academic workflow notebook (arXiv → review → verify → APA-7) |
| 9 | [`09_bibtex_source.py`](https://github.com/random-walks/citeformer/blob/main/examples/09_bibtex_source.py) | BibTeX + Zotero ingest → APA-7 render (no network, no model) |

## Paper-shaped write-up

A longer design + evaluation document is in [`PREPRINT.md`](https://github.com/random-walks/citeformer/blob/main/PREPRINT.md). Eight sections covering motivation, related work, design, structural-guarantee evaluation (40-run sweep), NLI calibration findings (bimodal large vs under-confident base), known limitations, and roadmap.

## Is this for you?

**Probably yes if:**

- You're building RAG and need citations that can't hallucinate.
- You run open-weight models locally (HF / vLLM / llama.cpp) and want grammar-level guarantees.
- You call an API (OpenAI / Anthropic) and want the same `GenerationResult` / `Citation` / `Reference` surface across your providers.
- You need APA / MLA / Chicago / IEEE / Nature / Vancouver bibliographies rendered deterministically.
- You care about claim-level NLI verification out of the box.
- You want to ingest from BibTeX / Zotero / DOI / arXiv / PDF / URL without glue code.

**Probably no if:**

- You want a full agent framework — use LangChain / LlamaIndex and compose citeformer as the generation step ([examples 6 & 7](#examples) show how).
- You need a TypeScript surface today — a sibling `citeformer-ts` may come later; not here yet.
- You need a citation style outside the six bundled — you can plug in `citeproc-py` yourself, or contribute a `CitationFormatter` subclass (see [`.claude/skills/add-citation-format`](https://github.com/random-walks/citeformer/tree/main/.claude/skills/add-citation-format)).

## Documentation

- **Getting started**: [getting-started](https://citeformer.readthedocs.io/en/stable/getting-started.html)
- **Guarantees**: [guarantees](https://citeformer.readthedocs.io/en/stable/guarantees.html) — what each enforcement tier does and does not guarantee.
- **Architecture**: [reference/architecture](https://citeformer.readthedocs.io/en/stable/reference/architecture.html) — layers + phase plan + tiered enforcement.
- **Contracts**: [reference/contracts](https://citeformer.readthedocs.io/en/stable/reference/contracts.html) — the three §10 invariants.
- **ADRs**: [docs/decisions/](https://citeformer.readthedocs.io/en/stable/decisions/index.html) — 11 short architecture-decision records documenting major design choices.
- **Benchmarks**: [benchmarks/README.md](https://github.com/random-walks/citeformer/blob/main/benchmarks/README.md) — the five findings with reproduction commands.

## Contributing

See [CONTRIBUTING.md](https://github.com/random-walks/citeformer/blob/main/CONTRIBUTING.md). Short version: bug-fix PRs welcome and bump patch; feature PRs should open an issue first. The three §10 contracts (grammar shape, CSL metadata, output schemas) are deliberate ceremonies — read [docs/reference/contracts.md](https://citeformer.readthedocs.io/en/stable/reference/contracts.html) before touching them.

## License

Apache-2.0. See [LICENSE](https://github.com/random-walks/citeformer/blob/main/LICENSE).
