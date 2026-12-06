"""Regression tests for two citation-integrity gaps fixed in 0.4.0.

1. On the JSON-schema backends (OpenAI, Together, OpenRouter, Gemini,
   Mistral) only the ``citations`` array is schema-constrained. A
   marker-shaped string the model types into a segment's free-form
   ``text`` (e.g. a literal ``[7]``) used to be parsed as a citation.
   ``_flatten_segments`` now escapes those strings so the only citations
   are the ones built from the ``citations`` array.
2. ``Citeformer._parse_citations`` used to keep ids outside ``1..N`` in
   ``result.citations`` (they were only skipped when rendering
   references). It now drops them and logs a warning.

Every backend is driven through a ``SimpleNamespace`` stand-in client; no
network calls.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from citeformer import Citeformer, MarkerStyle, Policy, Source
from citeformer.backends.base import Backend
from citeformer.backends.gemini import GeminiBackend
from citeformer.backends.mistral import MistralBackend
from citeformer.backends.mock import MockBackend
from citeformer.backends.openai import OpenAIBackend, _flatten_segments
from citeformer.backends.openrouter import OpenRouterBackend
from citeformer.backends.together import TogetherBackend

_PARSER_LOGGER = "citeformer.citeformer"


@pytest.fixture
def sources() -> list[Source]:
    return [
        Source(
            metadata={"id": f"s{i}", "type": "book", "title": f"Source {i}"},
            content=f"Body text for source {i}.",
        )
        for i in range(1, 4)
    ]


# ----- Fake clients ----------------------------------------------------------


def _openai_client(content: str) -> Any:
    def _create(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=None,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))


def _openai_async_client(content: str) -> Any:
    async def _create(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=None,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))


def _gemini_client(content: str) -> Any:
    def _generate(**_kwargs: Any) -> Any:
        return SimpleNamespace(text=content)

    return SimpleNamespace(models=SimpleNamespace(generate_content=_generate))


def _mistral_client(content: str) -> Any:
    def _complete(**_kwargs: Any) -> Any:
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(complete=_complete))


_BACKENDS: dict[str, Callable[[str], Backend]] = {
    "openai": lambda c: OpenAIBackend(model="gpt-4o-mini", client=_openai_client(c)),
    "together": lambda c: TogetherBackend(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        client=_openai_client(c),
    ),
    "openrouter": lambda c: OpenRouterBackend(model="openai/gpt-4o-mini", client=_openai_client(c)),
    "gemini": lambda c: GeminiBackend(model="gemini-2.0-flash", client=_gemini_client(c)),
    "mistral": lambda c: MistralBackend(model="mistral-large-latest", client=_mistral_client(c)),
}

# The model was told to cite only 1..3 and the schema's ``citations`` enum
# held it to that, but it typed "[7]" (out of range) and "[2]" (in range,
# yet not in the constrained array) into the free-form text.
_INJECTED = json.dumps(
    {
        "segments": [
            {"text": "Alpha claim, as shown in [7].", "citations": [1]},
            {"text": "Beta claim [2] holds.", "citations": []},
        ]
    }
)


# ----- 1. Free-form text markers on the JSON-schema backends -----------------


@pytest.mark.parametrize("name", sorted(_BACKENDS))
def test_marker_typed_into_segment_text_is_not_a_citation(name: str, sources: list[Source]) -> None:
    """Regression: on 0.3.3 this produced citations [7, 1, 2]."""
    cf = Citeformer(backend=_BACKENDS[name](_INJECTED), citation_policy=Policy.AUTO)
    result = cf.generate(prompt="hi", sources=sources)
    assert [c.source_id for c in result.citations] == [1]
    assert [r.source_id for r in result.references] == [1]


@pytest.mark.parametrize("name", sorted(_BACKENDS))
def test_marker_typed_into_segment_text_is_not_a_citation_when_streaming(
    name: str, sources: list[Source]
) -> None:
    cf = Citeformer(backend=_BACKENDS[name](_INJECTED), citation_policy=Policy.AUTO)
    stream = cf.stream(prompt="hi", sources=sources)
    result = stream.finalize()
    assert [c.source_id for c in result.citations] == [1]


@pytest.mark.parametrize("name", sorted(_BACKENDS))
def test_escaped_text_renders_as_the_model_wrote_it(name: str, sources: list[Source]) -> None:
    """The escape is a zero-width U+2060; removing it gives the original text."""
    text = _BACKENDS[name](_INJECTED).generate(prompt="hi", sources=sources, policy=Policy.AUTO)
    assert "⁠" in text
    assert text.replace("⁠", "") == "Alpha claim, as shown in [7] [1]. Beta claim [2] holds."


async def test_openai_native_agenerate_neutralises_text_markers(sources: list[Source]) -> None:
    backend = OpenAIBackend(model="gpt-4o-mini", async_client=_openai_async_client(_INJECTED))
    cf = Citeformer(backend=backend, citation_policy=Policy.AUTO)
    result = await cf.agenerate(prompt="hi", sources=sources)
    assert [c.source_id for c in result.citations] == [1]


@pytest.mark.parametrize(
    "marker_style,typed,emitted",
    [
        (MarkerStyle.BRACKET, "[7]", "[1]"),
        (MarkerStyle.PAREN, "(7)", "(1)"),
        (MarkerStyle.CURLY, "{7}", "{1}"),
        (MarkerStyle.CARET, "^7", "^1"),
    ],
)
def test_flatten_neutralises_typed_markers_for_every_style(
    marker_style: MarkerStyle, typed: str, emitted: str
) -> None:
    raw = json.dumps({"segments": [{"text": f"Claim {typed} here.", "citations": [1]}]})
    out = _flatten_segments(raw, marker_style=marker_style)
    parsed = Citeformer._parse_citations(out, marker_style, n_sources=3)
    assert [c.source_id for c in parsed] == [1]
    assert out.replace("⁠", "") == f"Claim {typed} here {emitted}."


def test_flatten_leaves_text_without_markers_untouched() -> None:
    raw = json.dumps({"segments": [{"text": "Arrays [a, b] and (x) stay.", "citations": [2]}]})
    out = _flatten_segments(raw, marker_style=MarkerStyle.BRACKET)
    assert out == "Arrays [a, b] and (x) stay [2]."


# ----- 2. Out-of-range ids are dropped by the parser -------------------------


def test_parser_drops_out_of_range_ids_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    text = "Zero [0]. One [1]. Three [3]. Four [4]. Ninety-nine [99]."
    with caplog.at_level(logging.WARNING, logger=_PARSER_LOGGER):
        parsed = Citeformer._parse_citations(text, MarkerStyle.BRACKET, n_sources=3)
    assert [c.source_id for c in parsed] == [1, 3]
    # Spans of the kept citations still index into the unchanged text.
    assert [text[c.span[0] : c.span[1]] for c in parsed] == ["[1]", "[3]"]
    assert "Dropped 3 out-of-range citation marker(s) [0, 4, 99]" in caplog.text


def test_parser_without_n_sources_keeps_every_marker() -> None:
    parsed = Citeformer._parse_citations("A [99].", MarkerStyle.BRACKET)
    assert [c.source_id for c in parsed] == [99]


def test_parser_logs_nothing_when_all_ids_in_range(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=_PARSER_LOGGER):
        Citeformer._parse_citations("A [1][3].", MarkerStyle.BRACKET, n_sources=3)
    assert caplog.text == ""


def test_parser_keeps_rich_alignment_when_dropping() -> None:
    """Rich metadata lines up by marker order over *all* markers, so dropping
    one must not shift the metadata of the ones after it."""
    rich = [
        {"cited_text": "a", "source_span": (0, 1), "document_title": "A"},
        {"cited_text": "bogus", "source_span": (0, 1), "document_title": "X"},
        {"cited_text": "c", "source_span": (2, 3), "document_title": "C"},
    ]
    parsed = Citeformer._parse_citations(
        "x [1] y [9] z [2].", MarkerStyle.BRACKET, rich=rich, n_sources=2
    )
    assert [(c.source_id, c.cited_text) for c in parsed] == [(1, "a"), (2, "c")]


def test_generate_drops_out_of_range_ids(
    sources: list[Source], caplog: pytest.LogCaptureFixture
) -> None:
    """Regression: on 0.3.3 ``result.citations`` held [1, 7]."""
    cf = Citeformer(backend=MockBackend(responses={"q": "Real [1]. Fake [7]."}))
    with caplog.at_level(logging.WARNING, logger=_PARSER_LOGGER):
        result = cf.generate(prompt="q", sources=sources)
    assert [c.source_id for c in result.citations] == [1]
    assert result.text == "Real [1]. Fake [7]."  # text is left as generated
    assert "[7]" in caplog.text


def test_stream_finalize_drops_out_of_range_ids(sources: list[Source]) -> None:
    cf = Citeformer(backend=MockBackend(responses={"q": "Real [1]. Fake [7]."}))
    result = cf.stream(prompt="q", sources=sources).finalize()
    assert [c.source_id for c in result.citations] == [1]


async def test_agenerate_drops_out_of_range_ids(sources: list[Source]) -> None:
    cf = Citeformer(backend=MockBackend(responses={"q": "Real [1]. Fake [0]."}))
    result = await cf.agenerate(prompt="q", sources=sources)
    assert [c.source_id for c in result.citations] == [1]


async def test_astream_finalize_drops_out_of_range_ids(sources: list[Source]) -> None:
    cf = Citeformer(backend=MockBackend(responses={"q": "Real [1]. Fake [4]."}))
    result = await cf.astream(prompt="q", sources=sources).finalize()
    assert [c.source_id for c in result.citations] == [1]
