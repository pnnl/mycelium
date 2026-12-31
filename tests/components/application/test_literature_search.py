"""Test contract: PubMed search returns bounded records and explicit failures.

How: inject deterministic ESearch and ESummary transports, inspect the exact
provider requests, and assert the normalized attribution, provenance, retry,
timeout, no-result, and validation envelopes.
Out of scope: live NCBI connectivity and Claude's model-driven tool choice.
"""

from __future__ import annotations

import json
import http.client
import threading
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from opal import literature_search as literature
from opal.literature_search import (
    MAX_PROVIDER_RESPONSE_BYTES,
    ProviderFailure,
    PubMedClient,
    RequestRateLimiter,
)

pytestmark = pytest.mark.gate


class _NoWaitLimiter:
    def wait(self) -> None:
        pass


@pytest.mark.eval_domain
def test_pubmed_search_returns_bounded_attributable_records(monkeypatch):
    """One search plus one batched summary request returns at most the requested records with durable identifiers."""
    monkeypatch.delenv("NCBI_EUTILS_EMAIL", raising=False)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    calls: list[tuple[str, float]] = []
    responses = [_search_response(), _summary_response()]

    def transport(url: str, timeout: float) -> bytes:
        calls.append((url, timeout))
        return json.dumps(responses.pop(0)).encode()

    result = _search_with_transport(transport, max_results=2)
    first_query = _query_parameters(calls[0][0])
    second_query = _query_parameters(calls[1][0])

    assert result["status"] == "ok"
    assert result["provider"] == "pubmed"
    assert result["total_results"] == 45
    assert result["returned_results"] == 2
    assert result["provenance"]["pmids"] == ["42297250", "42212640"]
    assert result["provenance"]["submitted_query"] == (
        "Methylotuvimicrobium buryatense methane oxidation"
    )
    assert result["provenance"]["executed_query"] == (
        "Methylotuvimicrobium buryatense methane oxidation"
    )
    assert len(result["provenance"]["search_attempts"]) == 1
    assert result["provenance"]["query_translation"] == (
        '"Methylotuvimicrobium"[All Fields] AND "buryatense"[All Fields]'
    )
    assert result["records"][0] == {
        "title": "Methanotroph physiology in continuous culture.",
        "authors": ["Doe J", "Rao P"],
        "year": 2025,
        "journal": "Applied and Environmental Microbiology",
        "doi": "10.1128/aem.00123-25",
        "pmid": "42297250",
        "canonical_url": "https://pubmed.ncbi.nlm.nih.gov/42297250/",
        "provider": "pubmed",
        "query": "Methylotuvimicrobium buryatense methane oxidation",
        "retrieved_at": "2026-08-17T19:00:00+00:00",
    }
    assert len(calls) == 2
    assert first_query["retmax"] == ["2"]
    assert first_query["sort"] == ["relevance"]
    assert first_query["tool"] == ["opal_ppi"]
    assert "email" not in first_query and "api_key" not in first_query
    assert second_query["id"] == ["42297250,42212640"]


def test_no_results_is_explicit_and_skips_summary_request():
    """A zero-count PubMed response returns no_results without fabricating records or making a second request."""
    calls = []

    def transport(url: str, _timeout: float) -> bytes:
        calls.append(url)
        return json.dumps({
            "esearchresult": {
                "count": "0",
                "idlist": [],
                "querytranslation": "unlikely query",
            }
        }).encode()

    result = _search_with_transport(transport, question="unlikely[Title]")

    assert result["status"] == "no_results"
    assert result["records"] == []
    assert result["total_results"] == 0
    assert result["returned_results"] == 0
    assert len(result["provenance"]["search_attempts"]) == 1
    assert len(calls) == 1


def test_natural_language_zero_result_uses_bounded_relaxed_queries():
    """A prose question passes when a relaxed species-condition query finds records."""
    calls = []
    responses = iter([
        _empty_search_response("over-constrained original"),
        _empty_search_response("cleaned terms still over-constrained"),
        _search_response(),
        _summary_response(),
    ])

    def transport(url: str, _timeout: float) -> bytes:
        calls.append(url)
        return json.dumps(next(responses)).encode()

    result = _search_with_transport(
        transport,
        question=(
            "What does the literature report about oxygen-limited metabolism "
            "in Methylomicrobium buryatense?"
        ),
        max_results=2,
    )
    executed_terms = [_query_parameters(url).get("term") for url in calls[:3]]

    assert result["status"] == "ok"
    assert executed_terms == [
        [
            "What does the literature report about oxygen-limited metabolism "
            "in Methylomicrobium buryatense?"
        ],
        [
            "oxygen-limited AND metabolism AND "
            '"Methylomicrobium buryatense"'
        ],
        ['"Methylomicrobium buryatense" AND oxygen-limited'],
    ]
    assert result["provenance"]["executed_query"] == (
        '"Methylomicrobium buryatense" AND oxygen-limited'
    )
    assert len(result["provenance"]["search_attempts"]) == 3
    assert result["records"][0]["query"] == result["provenance"]["executed_query"]
    assert len(calls) == 4


def test_natural_language_relaxation_stops_after_four_empty_searches():
    """An empty prose search makes four attributable attempts without summaries."""
    calls = []

    def transport(url: str, _timeout: float) -> bytes:
        calls.append(url)
        return json.dumps(_empty_search_response("no matches")).encode()

    result = _search_with_transport(
        transport,
        question=(
            "Find publications explaining an unknown respiratory mechanism "
            "in an imaginary methanotroph under impossible conditions?"
        ),
    )

    assert result["status"] == "no_results"
    assert len(calls) == 4
    assert len(result["provenance"]["search_attempts"]) == 4
    assert all(
        attempt["total_results"] == 0
        for attempt in result["provenance"]["search_attempts"]
    )
    assert all("esearch.fcgi" in url for url in calls)


def test_relaxation_preserves_a_distinctive_three_term_scientific_phrase():
    """A dense mechanism query preserves its strongest three-term phrase."""
    calls = []
    responses = iter([
        _empty_search_response("over-constrained original"),
        _empty_search_response("all terms still over-constrained"),
        _search_response(),
        _summary_response(),
    ])

    def transport(url: str, _timeout: float) -> bytes:
        calls.append(url)
        return json.dumps(next(responses)).encode()

    result = _search_with_transport(
        transport,
        question=(
            "particulate methane monooxygenase electron donor quinone Complex I"
        ),
        max_results=2,
    )
    executed_terms = [_query_parameters(url).get("term") for url in calls[:3]]

    assert result["status"] == "ok"
    assert executed_terms[-1] == ['"particulate methane monooxygenase"']
    assert result["provenance"]["executed_query"] == (
        '"particulate methane monooxygenase"'
    )


@pytest.mark.parametrize(
    ("question", "max_results", "message"),
    [
        ("", 5, "must contain"),
        ("x" * 501, 5, "500-character"),
        ("valid\x00query", 5, "control characters"),
        ("valid query", 0, "from 1 to 10"),
        ("valid query", 11, "from 1 to 10"),
    ],
)
def test_malformed_inputs_return_validation_errors_without_provider_calls(
    question,
    max_results,
    message,
):
    """Invalid queries and result bounds produce a stable malformed_query envelope before any provider call."""
    calls = []
    client = PubMedClient(
        transport=lambda url, timeout: calls.append((url, timeout)),
        rate_limiter=_NoWaitLimiter(),
    )

    result = json.loads(
        literature.literature_search(question, max_results, client=client)
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "malformed_query"
    assert message in result["error"]["message"]
    assert result["records"] == []
    assert calls == []


@pytest.mark.parametrize(
    ("status_code", "code", "retryable", "expected_calls"),
    [
        (429, "rate_limited", True, 2),
        (503, "provider_unavailable", True, 2),
        (403, "unsupported_access", False, 1),
        (400, "provider_failure", False, 1),
    ],
)
@pytest.mark.eval_core
def test_http_failures_have_explicit_provider_codes(
    status_code,
    code,
    retryable,
    expected_calls,
):
    """Transient HTTP failures retry once while access and request failures return immediately with distinct codes."""
    calls = []

    def transport(url: str, _timeout: float) -> bytes:
        calls.append(url)
        raise urllib.error.HTTPError(url, status_code, "provider error", None, None)

    result = _search_with_transport(transport)

    assert result["status"] == "error"
    assert result["error"]["code"] == code
    assert result["error"]["retryable"] is retryable
    assert result["records"] == []
    assert len(calls) == expected_calls


def test_timeout_and_malformed_provider_payloads_remain_distinct():
    """A provider timeout is retryable, while invalid JSON is a non-retryable malformed-response failure."""
    timeout_result = _search_with_transport(
        lambda _url, _timeout: (_ for _ in ()).throw(TimeoutError()),
    )
    malformed_result = _search_with_transport(
        lambda _url, _timeout: b"not json",
    )

    assert timeout_result["error"] == {
        "code": "provider_timeout",
        "message": "PubMed did not respond before the search timeout.",
        "retryable": True,
    }
    assert malformed_result["error"] == {
        "code": "malformed_provider_response",
        "message": "PubMed returned a response that could not be interpreted.",
        "retryable": False,
    }


@pytest.mark.parametrize(
    "network_error",
    [
        ConnectionResetError("reset"),
        http.client.IncompleteRead(b"partial"),
        http.client.RemoteDisconnected("closed"),
        OSError("read failure"),
    ],
    ids=["connection-reset", "incomplete-read", "remote-disconnect", "os-error"],
)
def test_mid_response_network_failures_return_retryable_provider_envelopes(
    network_error,
):
    """Connection failures raised while reading a response retry once and remain structured MCP results."""
    calls = []

    def transport(url: str, _timeout: float) -> bytes:
        calls.append(url)
        raise network_error

    result = _search_with_transport(transport)

    assert result["status"] == "error"
    assert result["error"]["code"] == "provider_unavailable"
    assert result["error"]["retryable"] is True
    assert len(calls) == 2


def test_total_timeout_includes_time_waiting_for_provider_rate_capacity():
    """A search whose rate-limit wait consumes its deadline fails before opening a network connection."""
    clock = {"now": 0.0}
    calls = []

    class ExpiringLimiter:
        def wait(self) -> None:
            clock["now"] = 3.0

    client = PubMedClient(
        timeout_seconds=2,
        transport=lambda url, timeout: calls.append((url, timeout)),
        rate_limiter=ExpiringLimiter(),
        monotonic=lambda: clock["now"],
    )

    result = json.loads(literature.literature_search("valid query", client=client))

    assert result["error"]["code"] == "provider_timeout"
    assert calls == []


def test_production_transport_rejects_oversized_provider_responses(monkeypatch):
    """The urllib transport reads only the configured cap plus one byte and rejects a larger PubMed payload."""
    requested_sizes = []

    class OversizedResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size: int) -> bytes:
            requested_sizes.append(size)
            return b"x" * size

    monkeypatch.setattr(
        literature.urllib.request,
        "urlopen",
        lambda request, timeout: OversizedResponse(),
    )

    with pytest.raises(ProviderFailure) as error:
        literature._open_url("https://example.org/pubmed", 1.0)

    assert error.value.code == "malformed_provider_response"
    assert requested_sizes == [MAX_PROVIDER_RESPONSE_BYTES + 1]


def test_provider_credentials_are_optional_and_never_enter_provenance(monkeypatch):
    """Configured NCBI contact fields reach requests but API secrets are absent from returned provenance."""
    monkeypatch.setenv("NCBI_EUTILS_EMAIL", "opal@example.org")
    monkeypatch.setenv("NCBI_API_KEY", "secret-provider-key")
    urls = []
    responses = [_search_response(), _summary_response()]

    def transport(url: str, _timeout: float) -> bytes:
        urls.append(url)
        return json.dumps(responses.pop(0)).encode()

    result = _search_with_transport(transport, max_results=1)
    request_query = _query_parameters(urls[0])

    assert request_query["email"] == ["opal@example.org"]
    assert request_query["api_key"] == ["secret-provider-key"]
    assert "secret-provider-key" not in json.dumps(result)


def test_rate_limiter_interval_arithmetic_uses_the_configured_rate():
    """Sequential request reservations advance a fake clock by the configured interval."""
    clock = {"now": 0.0}
    sleeps = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    limiter = RequestRateLimiter(
        2.0,
        monotonic=lambda: clock["now"],
        sleep=sleep,
    )

    limiter.wait()
    limiter.wait()
    limiter.wait()

    assert sleeps == [0.5, 0.5]
    assert clock["now"] == 1.0


def test_process_rate_limiter_serializes_concurrent_reservations():
    """Threads reaching the limiter together reserve distinct provider intervals under one lock."""
    clock = {"now": 0.0}
    sleeps = []
    start_barrier = threading.Barrier(6)

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    limiter = RequestRateLimiter(
        2.0,
        monotonic=lambda: clock["now"],
        sleep=sleep,
    )

    def reserve() -> None:
        start_barrier.wait()
        limiter.wait()

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(reserve) for _ in range(6)]
        for future in futures:
            future.result()

    assert sleeps == [0.5] * 5
    assert clock["now"] == 2.5


def test_pubmed_error_record_cannot_become_a_blank_successful_citation():
    """An ESummary error stub returns an explicit record-unavailable failure instead of an empty citation."""
    responses = iter([
        {
            "esearchresult": {
                "count": "1",
                "idlist": ["123"],
                "querytranslation": "test query",
            }
        },
        {
            "result": {
                "uids": ["123"],
                "123": {"uid": "123", "error": "cannot get document summary"},
            }
        },
    ])

    result = _search_with_transport(
        lambda _url, _timeout: json.dumps(next(responses)).encode()
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "provider_record_unavailable"
    assert result["records"] == []


def test_pubmed_query_messages_are_preserved_and_fatal_errors_are_classified():
    """ESearch warnings remain in provenance while a provider query error becomes malformed_query."""
    warning_payload = {
        "esearchresult": {
            "count": "0",
            "idlist": [],
            "querytranslation": "corrected query",
            "warninglist": {"phrasesignored": ["the"]},
            "errorlist": {"phrasesnotfound": ["unknown-term"]},
        }
    }
    warning_result = _search_with_transport(
        lambda _url, _timeout: json.dumps(warning_payload).encode()
    )
    error_result = _search_with_transport(
        lambda _url, _timeout: json.dumps({
            "esearchresult": {"ERROR": "Invalid query syntax"}
        }).encode()
    )

    assert warning_result["status"] == "no_results"
    assert warning_result["provenance"]["provider_messages"] == {
        "warninglist": {"phrasesignored": ["the"]},
        "errorlist": {"phrasesnotfound": ["unknown-term"]},
    }
    assert error_result["error"]["code"] == "malformed_query"
    assert "Invalid query syntax" in error_result["error"]["message"]


def test_literature_search_is_core_public_and_investigator_capability(monkeypatch, tmp_path):
    """The canonical executor is exposed directly to clients and to every investigator without becoming a specialist pack."""
    from opal.capability_registry import BACKGROUND, MCP_PUBLIC, capabilities_for
    from opal.knowledge_store import KnowledgeStore
    from opal.tool_executors import build_tool_executors, background_tool_definitions
    from opal import tool_executors

    monkeypatch.setattr(
        tool_executors,
        "run_literature_search",
        lambda question, max_results: json.dumps({
            "status": "ok",
            "query": question,
            "returned_results": max_results,
        }),
    )
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    executors = build_tool_executors(
        store,
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )

    result = json.loads(executors["literature_search"]("topic", 3))

    assert "literature_search" in capabilities_for(MCP_PUBLIC)
    assert "literature_search" in capabilities_for(BACKGROUND)
    assert "literature_search" in {
        definition["function"]["name"]
        for definition in background_tool_definitions(
            SimpleNamespace(specialist_capability_packs=())
        )
    }
    assert result == {
        "status": "ok",
        "query": "topic",
        "returned_results": 3,
    }


def test_fastmcp_wrapper_preserves_full_records_in_the_session_log(monkeypatch):
    """The public server wrapper delegates once and logs the complete structured provider result."""
    import server

    result = json.dumps({
        "status": "ok",
        "records": [{
            "pmid": "42297250",
            "title": "Complete record",
            "canonical_url": "https://pubmed.ncbi.nlm.nih.gov/42297250/",
        }],
    })
    executions = []
    logged = []
    def execute(workspace_id, tool_name, **arguments):
        executions.append((workspace_id, tool_name, arguments))
        return result

    monkeypatch.setattr(server, "_execute_workspace_tool", execute)
    monkeypatch.setattr(
        server,
        "_log_tool",
        lambda *arguments: logged.append(arguments),
    )

    returned = server.literature_search("workspace", "lummy", "question", 3)

    assert returned == result
    assert executions == [(
        "workspace",
        "literature_search",
        {"question": "question", "max_results": 3},
    )]
    assert logged[0][:5] == (
        "workspace",
        "lummy",
        "literature_search",
        {"question": "question", "max_results": 3},
        result,
    )


def test_fastmcp_schema_exposes_routing_and_input_bounds():
    """The MCP schema routes literature directly and requires concise bounded PubMed expressions."""
    import server

    tool = server.mcp._tool_manager._tools["literature_search"]
    properties = tool.parameters["properties"]
    description = " ".join(tool.description.split())

    assert "even when the user does not name PubMed" in description
    assert "not unrestricted web search" in description
    assert (
        "concise PubMed expression rather than passing complete prose"
        in description
    )
    assert "Parenthesize synonyms joined with OR" in description
    assert "without inventing citations" in description
    assert properties["question"]["minLength"] == 1
    assert properties["question"]["maxLength"] == 500
    assert properties["max_results"]["minimum"] == 1
    assert properties["max_results"]["maximum"] == 10
    assert (
        "not the user's complete prose question"
        in properties["question"]["description"]
    )


def _search_with_transport(
    transport,
    max_results: int = 5,
    question: str = "Methylotuvimicrobium buryatense methane oxidation",
) -> dict:
    client = PubMedClient(
        timeout_seconds=2,
        retries=1,
        transport=transport,
        rate_limiter=_NoWaitLimiter(),
        sleep=lambda _seconds: None,
        now=lambda: datetime(2026, 8, 17, 19, 0, tzinfo=timezone.utc),
    )
    return json.loads(
        literature.literature_search(
            question,
            max_results,
            client=client,
        )
    )


def _query_parameters(url: str) -> dict[str, list[str]]:
    return urllib.parse.parse_qs(urllib.parse.urlparse(url).query)


def _search_response() -> dict:
    return {
        "esearchresult": {
            "count": "45",
            "idlist": ["42297250", "42212640", "41473998"],
            "querytranslation": (
                '"Methylotuvimicrobium"[All Fields] AND '
                '"buryatense"[All Fields]'
            ),
        }
    }


def _empty_search_response(query_translation: str) -> dict:
    return {
        "esearchresult": {
            "count": "0",
            "idlist": [],
            "querytranslation": query_translation,
        }
    }


def _summary_response() -> dict:
    return {
        "result": {
            "uids": ["42297250", "42212640"],
            "42297250": {
                "uid": "42297250",
                "title": "Methanotroph physiology in continuous culture.",
                "authors": [{"name": "Doe J"}, {"name": "Rao P"}],
                "pubdate": "2025 Dec",
                "fulljournalname": "Applied and Environmental Microbiology",
                "source": "Appl Environ Microbiol",
                "articleids": [
                    {"idtype": "pubmed", "value": "42297250"},
                    {"idtype": "doi", "value": "10.1128/aem.00123-25"},
                ],
            },
            "42212640": {
                "uid": "42212640",
                "title": "Copper control in M. buryatense.",
                "authors": [{"name": "Smith A"}],
                "sortpubdate": "2024/01/01 00:00",
                "source": "Microbiology",
                "articleids": [
                    {"idtype": "pubmed", "value": "42212640"},
                ],
            },
        }
    }
