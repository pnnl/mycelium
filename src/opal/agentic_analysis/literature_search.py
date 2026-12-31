"""Retrieve bounded, attributable literature records from PubMed.

The module treats PubMed as a structured provider rather than as unrestricted
web search. It performs one exact ESearch request, retries sentence-like
zero-result inputs with a bounded set of deterministic relaxations, and then
uses one batched ESummary request. Results retain every executed query and
provider translation so callers can distinguish exact from relaxed matches.

Use ``literature_search`` for the production tool path. ``PubMedClient`` is the
testable provider boundary; its transport, clock, and rate limiter are
injectable so component tests never require network access.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable


PROVIDER = "pubmed"
MAX_QUERY_CHARACTERS = 500
MAX_RESULTS = 10
DEFAULT_RESULTS = 5
DEFAULT_TIMEOUT_SECONDS = 12.0
DEFAULT_RETRIES = 1
MAX_SEARCH_ATTEMPTS = 4
MAX_PROVIDER_RESPONSE_BYTES = 2_000_000

_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
_YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")
_QUERY_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9.+-]*")
_QUERY_TERM_PATTERN = re.compile(
    r'"[^"]+"'
    r"|(?i:\bcomplex\s+[ivx]+\b)"
    r"|\b[A-Z][a-z]{2,}\s+[a-z][a-z0-9-]{2,}\b"
    r"|[A-Za-z][A-Za-z0-9.+-]*"
)
_NATURAL_LANGUAGE_PREFIXES = (
    "are there",
    "can you",
    "find ",
    "get ",
    "how ",
    "show ",
    "tell ",
    "what ",
    "which ",
    "why ",
)
_QUERY_STOPWORDS = frozenset({
    "a", "about", "also", "an", "and", "any", "are", "as", "at", "be",
    "been", "but", "by", "can", "condition", "conditions", "context", "could",
    "does", "experiment", "find", "for", "from", "function", "get", "give", "has",
    "have", "how", "i", "in", "into",
    "is", "it", "literature", "me", "of", "on", "or", "our", "paper",
    "papers", "please", "prior", "publication", "publications", "published",
    "report", "reported", "research", "show", "some", "study", "tell", "the",
    "their", "there", "these", "this", "through", "to", "using", "was",
    "were", "what", "when", "where", "which", "who", "why", "with", "work",
    "would", "you", "your",
})


@dataclass(frozen=True)
class ProviderFailure(Exception):
    """A provider failure safe to expose through the structured tool result."""

    code: str
    message: str
    retryable: bool

    def __str__(self) -> str:
        return self.message


class RequestRateLimiter:
    """Serialize provider request starts to a conservative process-wide rate."""

    def __init__(
        self,
        requests_per_second: float,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        self._minimum_interval = 1.0 / requests_per_second
        self._monotonic = monotonic
        self._sleep = sleep
        self._next_request_at = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Wait until the next provider request may begin, then reserve it."""
        with self._lock:
            now = self._monotonic()
            delay = self._next_request_at - now
            if delay > 0:
                self._sleep(delay)
                now = self._monotonic()
            self._next_request_at = now + self._minimum_interval


_GLOBAL_RATE_LIMITER = RequestRateLimiter(3.0)


class PubMedClient:
    """Execute bounded PubMed ESearch and ESummary requests."""

    def __init__(
        self,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        retries: int = DEFAULT_RETRIES,
        transport: Callable[[str, float], bytes] | None = None,
        rate_limiter: RequestRateLimiter | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] | None = None,
    ):
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if retries < 0 or retries > 2:
            raise ValueError("retries must be between 0 and 2")
        self._timeout_seconds = float(timeout_seconds)
        self._retries = int(retries)
        self._transport = transport or _open_url
        self._rate_limiter = rate_limiter or _GLOBAL_RATE_LIMITER
        self._monotonic = monotonic
        self._sleep = sleep
        self._now = now or (lambda: datetime.now(timezone.utc))

    def search(self, question: str, max_results: int = DEFAULT_RESULTS) -> dict:
        """Return normalized PubMed records or one explicit status envelope."""
        submitted_query = _validate_query(question)
        result_limit = _validate_result_limit(max_results)
        retrieved_at = self._now().astimezone(timezone.utc).isoformat()
        deadline = self._monotonic() + self._timeout_seconds

        search_attempts, executed_query, search_result = self._search_until_match(
            submitted_query,
            result_limit,
            deadline,
        )
        pmids = search_result["idlist"][:result_limit]
        total_results = int(search_result["count"])
        query_translation = str(search_result.get("querytranslation") or "")
        provider_messages = search_result["provider_messages"]
        if not pmids:
            return _result_envelope(
                status="no_results",
                query=submitted_query,
                executed_query=executed_query,
                retrieved_at=retrieved_at,
                total_results=total_results,
                records=[],
                query_translation=query_translation,
                provider_messages=provider_messages,
                search_attempts=search_attempts,
            )

        summary_payload = self._request_json(
            _ESUMMARY_URL,
            _summary_parameters(pmids),
            deadline,
        )
        records = _normalize_summaries(
            summary_payload,
            pmids=pmids,
            query=executed_query,
            retrieved_at=retrieved_at,
        )
        return _result_envelope(
            status="ok" if records else "no_results",
            query=submitted_query,
            executed_query=executed_query,
            retrieved_at=retrieved_at,
            total_results=total_results,
            records=records,
            query_translation=query_translation,
            provider_messages=provider_messages,
            search_attempts=search_attempts,
        )

    def _search_until_match(
        self,
        submitted_query: str,
        result_limit: int,
        deadline: float,
    ) -> tuple[list[dict], str, dict]:
        attempts = []
        queries = _search_queries(submitted_query)
        for query in queries:
            payload = self._request_json(
                _ESEARCH_URL,
                _search_parameters(query, result_limit),
                deadline,
            )
            result = _search_result(payload)
            attempts.append(_search_attempt(query, result))
            if result["idlist"]:
                return attempts, query, result
        return attempts, queries[-1], result

    def _request_json(
        self,
        endpoint: str,
        parameters: dict[str, str | int],
        deadline: float,
    ) -> dict:
        url = _provider_url(endpoint, parameters)
        for attempt in range(self._retries + 1):
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                raise ProviderFailure(
                    "provider_timeout",
                    "PubMed did not respond before the search timeout.",
                    True,
                )
            self._rate_limiter.wait()
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                raise ProviderFailure(
                    "provider_timeout",
                    "PubMed did not respond before the search timeout.",
                    True,
                )
            try:
                body = self._transport(url, remaining)
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("top-level response is not an object")
                return payload
            except urllib.error.HTTPError as error:
                failure = _http_failure(error.code)
            except (TimeoutError, socket.timeout):
                failure = ProviderFailure(
                    "provider_timeout",
                    "PubMed did not respond before the search timeout.",
                    True,
                )
            except urllib.error.URLError as error:
                if isinstance(error.reason, (TimeoutError, socket.timeout)):
                    failure = ProviderFailure(
                        "provider_timeout",
                        "PubMed did not respond before the search timeout.",
                        True,
                    )
                else:
                    failure = ProviderFailure(
                        "provider_unavailable",
                        "PubMed could not be reached.",
                        True,
                    )
            except (OSError, http.client.HTTPException):
                failure = ProviderFailure(
                    "provider_unavailable",
                    "PubMed closed the connection before returning a complete response.",
                    True,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                raise ProviderFailure(
                    "malformed_provider_response",
                    "PubMed returned a response that could not be interpreted.",
                    False,
                )

            if not failure.retryable or attempt == self._retries:
                raise failure
            remaining = deadline - self._monotonic()
            retry_delay = min(0.25 * (attempt + 1), max(0.0, remaining))
            if retry_delay > 0:
                self._sleep(retry_delay)

        raise AssertionError("provider retry loop exhausted without a result")


def literature_search(
    question: str,
    max_results: int = DEFAULT_RESULTS,
    *,
    client: PubMedClient | None = None,
) -> str:
    """Return a JSON literature result without hallucinated fallback records."""
    now = datetime.now(timezone.utc).isoformat()
    query = question.strip() if isinstance(question, str) else ""
    try:
        result = (client or PubMedClient()).search(question, max_results)
    except ValueError as error:
        result = _error_envelope(
            code="malformed_query",
            message=str(error),
            retryable=False,
            query=query,
            retrieved_at=now,
        )
    except ProviderFailure as error:
        result = _error_envelope(
            code=error.code,
            message=error.message,
            retryable=error.retryable,
            query=query,
            retrieved_at=now,
        )
    return json.dumps(result, indent=2)


def _validate_query(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must contain a PubMed search query")
    query = question.strip()
    if len(query) > MAX_QUERY_CHARACTERS:
        raise ValueError(
            f"question exceeds the {MAX_QUERY_CHARACTERS}-character limit"
        )
    if any(ord(character) < 32 for character in query):
        raise ValueError("question contains unsupported control characters")
    return query


def _validate_result_limit(max_results: int) -> int:
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ValueError("max_results must be an integer from 1 to 10")
    if not 1 <= max_results <= MAX_RESULTS:
        raise ValueError("max_results must be from 1 to 10")
    return max_results


def _search_queries(submitted_query: str) -> list[str]:
    queries = [submitted_query]
    if not _looks_like_natural_language(submitted_query):
        return queries
    for candidate in _relaxed_query_candidates(submitted_query):
        if candidate not in queries:
            queries.append(candidate)
        if len(queries) == MAX_SEARCH_ATTEMPTS:
            break
    return queries


def _looks_like_natural_language(query: str) -> bool:
    normalized = query.strip().lower()
    word_count = len(_QUERY_WORD_PATTERN.findall(query))
    starts_like_request = normalized.startswith(_NATURAL_LANGUAGE_PREFIXES)
    has_pubmed_syntax = bool(re.search(r"\[[A-Za-z]+\]|\b(?:AND|OR|NOT)\b", query))
    return not has_pubmed_syntax and (
        "?" in query or starts_like_request or word_count >= 3
    )


def _relaxed_query_candidates(query: str) -> list[str]:
    terms = _distinct_content_terms(query)
    if not terms:
        return []

    candidates = []
    concise_terms = terms[:8]
    if len(concise_terms) >= 2:
        candidates.append(_join_query_terms(concise_terms))

    ranked_terms = sorted(terms, key=_term_specificity, reverse=True)
    anchor = ranked_terms[0]
    scientific_phrase = _three_term_scientific_phrase(terms)
    if scientific_phrase is not None:
        candidates.append(scientific_phrase)
    companion = _companion_for_anchor(terms, anchor)
    if companion is not None:
        candidates.append(_join_query_terms([anchor, companion]))
    candidates.append(anchor)
    return candidates


def _distinct_content_terms(query: str) -> list[str]:
    terms = []
    seen = set()
    for match in _QUERY_TERM_PATTERN.finditer(query):
        term = _normalize_query_term(match.group(0))
        key = term.casefold()
        if not term or key in seen:
            continue
        seen.add(key)
        terms.append(term)
    return terms


def _normalize_query_term(raw_term: str) -> str:
    term = " ".join(raw_term.strip().split())
    words = _QUERY_WORD_PATTERN.findall(term)
    if not words:
        return ""
    if all(word.casefold() in _QUERY_STOPWORDS for word in words):
        return ""
    if len(words) > 1:
        return f'"{" ".join(words)}"'
    word = words[0].strip(".+-")
    if word.casefold() in _QUERY_STOPWORDS:
        return ""
    return word


def _join_query_terms(terms: list[str]) -> str:
    return " AND ".join(terms)


def _term_specificity(term: str) -> tuple[int, int]:
    words = _QUERY_WORD_PATTERN.findall(term)
    character_count = sum(len(word) for word in words)
    return character_count, len(words)


def _three_term_scientific_phrase(terms: list[str]) -> str | None:
    windows = []
    for index in range(len(terms) - 2):
        window = terms[index:index + 3]
        if any(term.startswith('"') for term in window):
            continue
        windows.append(window)
    if not windows:
        return None

    best_window = windows[0]
    best_score = _phrase_specificity(best_window)
    for window in windows[1:]:
        score = _phrase_specificity(window)
        if score > best_score:
            best_window = window
            best_score = score
    return f'"{" ".join(best_window)}"'


def _phrase_specificity(terms: list[str]) -> int:
    return sum(_term_specificity(term)[0] for term in terms)


def _companion_for_anchor(terms: list[str], anchor: str) -> str | None:
    anchor_index = terms.index(anchor)
    following_terms = terms[anchor_index + 1:]
    if following_terms:
        return max(following_terms, key=_term_specificity)
    preceding_terms = terms[:anchor_index]
    if preceding_terms:
        return max(preceding_terms, key=_term_specificity)
    return None


def _search_attempt(query: str, search_result: dict) -> dict:
    return {
        "query": query,
        "query_translation": str(search_result.get("querytranslation") or ""),
        "total_results": int(search_result["count"]),
        "provider_messages": search_result["provider_messages"],
    }


def _search_parameters(query: str, max_results: int) -> dict[str, str | int]:
    parameters: dict[str, str | int] = {
        "db": "pubmed",
        "retmode": "json",
        "retmax": max_results,
        "sort": "relevance",
        "term": query,
        "tool": "opal_ppi",
    }
    return _with_provider_credentials(parameters)


def _summary_parameters(pmids: list[str]) -> dict[str, str | int]:
    parameters: dict[str, str | int] = {
        "db": "pubmed",
        "retmode": "json",
        "id": ",".join(pmids),
        "tool": "opal_ppi",
    }
    return _with_provider_credentials(parameters)


def _with_provider_credentials(
    parameters: dict[str, str | int],
) -> dict[str, str | int]:
    configured = dict(parameters)
    email = os.getenv("NCBI_EUTILS_EMAIL", "").strip()
    api_key = os.getenv("NCBI_API_KEY", "").strip()
    if email:
        configured["email"] = email
    if api_key:
        configured["api_key"] = api_key
    return configured


def _provider_url(endpoint: str, parameters: dict[str, str | int]) -> str:
    return f"{endpoint}?{urllib.parse.urlencode(parameters)}"


def _open_url(url: str, timeout_seconds: float) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "OPAL-PPI/1.0 (PubMed literature retrieval)"},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        body = response.read(MAX_PROVIDER_RESPONSE_BYTES + 1)
    if len(body) > MAX_PROVIDER_RESPONSE_BYTES:
        raise ProviderFailure(
            "malformed_provider_response",
            "PubMed returned a response larger than the supported limit.",
            False,
        )
    return body


def _http_failure(status_code: int) -> ProviderFailure:
    if status_code == 429:
        return ProviderFailure(
            "rate_limited",
            "PubMed rate-limited the search. Retry later.",
            True,
        )
    if status_code in {401, 403}:
        return ProviderFailure(
            "unsupported_access",
            "PubMed rejected this server's access configuration.",
            False,
        )
    if status_code >= 500:
        return ProviderFailure(
            "provider_unavailable",
            "PubMed is temporarily unavailable.",
            True,
        )
    return ProviderFailure(
        "provider_failure",
        f"PubMed rejected the request with HTTP status {status_code}.",
        False,
    )


def _search_result(payload: dict) -> dict:
    value = payload.get("esearchresult")
    if not isinstance(value, dict):
        raise ProviderFailure(
            "malformed_provider_response",
            "PubMed search response omitted esearchresult.",
            False,
        )
    fatal_error = value.get("ERROR") or value.get("error")
    if fatal_error:
        message = str(fatal_error).strip()[:500]
        raise ProviderFailure(
            "malformed_query",
            f"PubMed rejected the query: {message}",
            False,
        )
    ids = value.get("idlist")
    count = value.get("count")
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise ProviderFailure(
            "malformed_provider_response",
            "PubMed search response contained invalid identifiers.",
            False,
        )
    try:
        parsed_count = int(count)
    except (TypeError, ValueError):
        raise ProviderFailure(
            "malformed_provider_response",
            "PubMed search response contained an invalid result count.",
            False,
        ) from None
    if (parsed_count == 0 and ids) or (parsed_count > 0 and not ids):
        raise ProviderFailure(
            "malformed_provider_response",
            "PubMed search response contained inconsistent result identifiers.",
            False,
        )
    return {
        **value,
        "idlist": ids,
        "count": parsed_count,
        "provider_messages": _provider_messages(value),
    }


def _provider_messages(search_result: dict) -> dict:
    messages = {}
    for field in ("warninglist", "errorlist"):
        value = search_result.get(field)
        if isinstance(value, dict) and value:
            messages[field] = value
        elif value:
            messages[field] = str(value)[:500]
    return messages


def _normalize_summaries(
    payload: dict,
    *,
    pmids: list[str],
    query: str,
    retrieved_at: str,
) -> list[dict]:
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ProviderFailure(
            "malformed_provider_response",
            "PubMed summary response omitted result records.",
            False,
        )
    records = []
    for pmid in pmids:
        source = result.get(pmid)
        if not isinstance(source, dict):
            continue
        provider_error = str(source.get("error") or "").strip()
        if provider_error:
            raise ProviderFailure(
                "provider_record_unavailable",
                f"PubMed could not return a summary for PMID {pmid}.",
                False,
            )
        records.append(_normalize_summary(source, pmid, query, retrieved_at))
    if len(records) != len(pmids):
        raise ProviderFailure(
            "malformed_provider_response",
            "PubMed omitted one or more summaries for its matched identifiers.",
            False,
        )
    return records


def _normalize_summary(
    source: dict,
    pmid: str,
    query: str,
    retrieved_at: str,
) -> dict:
    article_ids = source.get("articleids")
    identifiers = article_ids if isinstance(article_ids, list) else []
    doi = _article_identifier(identifiers, "doi")
    authors_value = source.get("authors")
    authors = authors_value if isinstance(authors_value, list) else []
    author_names = [
        str(author.get("name")).strip()
        for author in authors
        if isinstance(author, dict) and str(author.get("name") or "").strip()
    ]
    pubdate = str(
        source.get("pubdate")
        or source.get("sortpubdate")
        or source.get("epubdate")
        or ""
    )
    year_match = _YEAR_PATTERN.search(pubdate)
    title = str(source.get("title") or "").strip()
    journal = str(source.get("fulljournalname") or source.get("source") or "").strip()
    return {
        "title": title,
        "authors": author_names,
        "year": int(year_match.group(0)) if year_match else None,
        "journal": journal,
        "doi": doi or None,
        "pmid": pmid,
        "canonical_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        "provider": PROVIDER,
        "query": query,
        "retrieved_at": retrieved_at,
    }


def _article_identifier(identifiers: list, identifier_type: str) -> str:
    for identifier in identifiers:
        if not isinstance(identifier, dict):
            continue
        if str(identifier.get("idtype") or "").lower() != identifier_type:
            continue
        return str(identifier.get("value") or "").strip()
    return ""


def _result_envelope(
    *,
    status: str,
    query: str,
    executed_query: str,
    retrieved_at: str,
    total_results: int,
    records: list[dict],
    query_translation: str,
    provider_messages: dict,
    search_attempts: list[dict],
) -> dict:
    pmids = [record["pmid"] for record in records]
    return {
        "status": status,
        "provider": PROVIDER,
        "query": query,
        "retrieved_at": retrieved_at,
        "total_results": total_results,
        "returned_results": len(records),
        "records": records,
        "provenance": {
            "database": "pubmed",
            "submitted_query": query,
            "executed_query": executed_query,
            "search_attempts": search_attempts,
            "query_translation": query_translation,
            "provider_messages": provider_messages,
            "pmids": pmids,
            "search_endpoint": _ESEARCH_URL,
            "summary_endpoint": _ESUMMARY_URL,
        },
    }


def _error_envelope(
    *,
    code: str,
    message: str,
    retryable: bool,
    query: str,
    retrieved_at: str,
) -> dict:
    return {
        "status": "error",
        "provider": PROVIDER,
        "query": query,
        "retrieved_at": retrieved_at,
        "total_results": 0,
        "returned_results": 0,
        "records": [],
        "error": {
            "code": code,
            "message": message,
            "retryable": retryable,
        },
    }
