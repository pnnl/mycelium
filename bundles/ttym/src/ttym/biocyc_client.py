"""
Minimal BioCyc web-services client.

v0.1: session establishment (login) + kb-version health check.
Credentials are read from environment: BIOCYC_USERNAME, BIOCYC_PASSWORD.
"""

from __future__ import annotations

import os
import re
import time

import requests
from dotenv import load_dotenv

from ttym.ptools_parser import (
    ObjectNotFoundError,
    parse_object,
    parse_object_list,
    parse_xmlquery_response,
)

__all__ = ["BioCycClient", "BioCycError", "ObjectNotFoundError"]

BASE_URL = "https://websvc.biocyc.org"
LOGIN_URL = f"{BASE_URL}/credentials/login/"
MIN_REQUEST_INTERVAL = 1.0  # seconds; BioCyc fair-use: avg <=1 req/sec

_VALID_XMLQUERY_FNS: frozenset[str] = frozenset(
    {
        "gene-to-reactions",
        "gene-to-proteins",
        "gene-to-pathways",
        "gene-to-compounds",
        "genes-in-same-operon",
        "genes-regulating-gene",
        "genes-regulated-by-gene",
        "pathway-to-reactions",
        "pathway-to-genes",
        "pathway-to-proteins",
        "pathway-to-compounds",
        "reaction-to-genes",
        "reaction-to-proteins",
        "reaction-to-pathways",
        "reaction-to-compounds",
        "protein-to-genes",
        "protein-to-reactions",
        "protein-to-pathways",
        "protein-to-compounds",
        "containers-of",
    }
)
_FRAME_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-]*$")

_CLASS_ROUTE = {
    "Genes": "gene",
    "Proteins": "protein",
    "Compounds": "compound",
    "Pathways": "pathway",
    "Reactions": "reaction",
}
VALID_CLASSES = set(_CLASS_ROUTE)
VALID_DETAIL = {"none", "low", "full"}
VALID_RELATIONS = {
    # transcription unit / operon (no BioVelo equivalent)
    "transcription-unit-genes",
    "transcription-units-of-gene",
    # gene product (semantically distinct from gene-to-proteins: monomer vs active enzyme)
    "all-products-of-gene",
    # protein complex (monomers-of-protein is broken on BioVelo xmlquery endpoint)
    "monomers-of-protein",
}


class BioCycError(RuntimeError):
    """Raised for auth failures or unexpected API responses."""


class BioCycClient:
    """Authenticated client for querying BioCyc web-service endpoints."""

    def __init__(self, username: str | None = None, password: str | None = None):
        """Create a BioCyc client using explicit or environment credentials."""
        self.username = username or os.getenv("BIOCYC_USERNAME")
        self.password = password or os.getenv("BIOCYC_PASSWORD")
        if not self.username or not self.password:
            raise BioCycError(
                "Missing credentials: set BIOCYC_USERNAME and BIOCYC_PASSWORD "
                "(e.g. in a .env file)."
            )
        self._session: requests.Session | None = None
        self._last_request_ts = 0.0

    # --- session / auth ---------------------------------------------------

    def login(self) -> None:
        """Establish a session and store auth cookies."""
        s = requests.Session()
        resp = s.post(
            LOGIN_URL,
            data={"email": self.username, "password": self.password},
            timeout=30,
        )
        if resp.status_code != 200:
            raise BioCycError(
                f"Login failed (HTTP {resp.status_code}). Check credentials."
            )
        if not s.cookies:
            raise BioCycError("Login returned no session cookies.")
        self._session = s

    @property
    def session(self) -> requests.Session:
        """Return a live session, logging in lazily when needed."""
        if self._session is None:
            self.login()
        assert self._session is not None
        return self._session

    def close(self) -> None:
        """Close the HTTP session and drop auth cookies."""
        if self._session is not None:
            self._session.close()  # closes pooled TCP connections
            self._session.cookies.clear()
            self._session = None

    # context-manager support
    def __enter__(self) -> BioCycClient:
        """Open a logged-in session when entering a context manager."""
        self.login()
        return self

    def __exit__(self, *exc) -> None:
        """Close any active session when exiting a context manager."""
        self.close()

    # --- low-level GET with throttle + re-auth ----------------------------

    def _get(self, path: str, params: dict | None = None) -> requests.Response:
        """Perform a throttled GET request with one re-auth retry on 401/403."""
        # simple client-side rate limit
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - elapsed)

        url = f"{BASE_URL}/{path.lstrip('/')}"
        resp = self.session.get(url, params=params, timeout=30)

        # session may have expired -> re-auth once and retry
        if resp.status_code in (401, 403):
            self.login()
            resp = self.session.get(url, params=params, timeout=30)

        self._last_request_ts = time.monotonic()
        return resp

    @staticmethod
    def _is_subscription_required_response(resp: requests.Response) -> bool:
        """Return True when BioCyc returns a subscription-required HTML page."""
        headers = getattr(resp, "headers", {})
        content_type_raw = (
            headers.get("content-type") if hasattr(headers, "get") else ""
        )
        content_type = (
            content_type_raw.lower() if isinstance(content_type_raw, str) else ""
        )
        if "text/html" not in content_type:
            return False
        url_raw = getattr(resp, "url", "")
        location = url_raw.lower() if isinstance(url_raw, str) else ""
        text_raw = getattr(resp, "text", "")
        body = text_raw if isinstance(text_raw, str) else str(text_raw)
        body_head = body[:500].lower()
        return (
            "subscription-req-msg" in location
            or "subscription required" in body_head
            or "biocyc-subscription-req-msg" in body_head
        )

    @staticmethod
    def _ensure_xml_response(
        resp: requests.Response, endpoint: str, orgid: str
    ) -> None:
        """Validate that an XML endpoint returned XML, not an HTML gate page."""
        if BioCycClient._is_subscription_required_response(resp):
            raise BioCycError(
                f"{endpoint} requires subscription access for orgid={orgid}. "
                "BioCyc returned an HTML subscription page instead of XML."
            )

        headers = getattr(resp, "headers", {})
        content_type_raw = (
            headers.get("content-type") if hasattr(headers, "get") else ""
        )
        content_type = (
            content_type_raw.lower() if isinstance(content_type_raw, str) else ""
        )
        if "xml" in content_type:
            return

        text_raw = getattr(resp, "text", "")
        body = text_raw if isinstance(text_raw, str) else str(text_raw)

        # Tests often mock responses without headers; trust XML-looking payloads.
        body_head = body.lstrip()[:200].lower()
        if not content_type and (
            body_head.startswith("<?xml") or "<ptools-xml" in body_head
        ):
            return

        preview = " ".join(body[:120].split())
        raise BioCycError(
            f"Unexpected {endpoint} content-type {content_type or '<missing>'} "
            f"for orgid={orgid}; expected XML. Response preview: {preview!r}"
        )

    # --- health check -----------------------------------------------------

    def get_kb_version(self, orgid: str = "ECOLI") -> str:
        """Return the KB version string for a PGDB (confirms auth works)."""
        resp = self._get("kb-version", params={"orgid": orgid})
        if resp.status_code != 200:
            raise BioCycError(f"kb-version failed (HTTP {resp.status_code}).")
        try:
            return resp.json()["kb-version"]
        except (ValueError, KeyError) as e:
            raise BioCycError(f"Unexpected kb-version response: {resp.text!r}") from e

    # --- search biocyc -----------------------------------------------------

    def search_biocyc(
        self,
        query: str,
        orgid: str = "ECOLI",
        object_class: str = "Genes",
    ) -> list[dict]:
        """
        Resolve a name / symbol / accession to BioCyc frame IDs.

        Returns a list of {"frame_id": str, "common_name": str, "url": str}.
        An empty list means no match in the given PGDB (i.e. absence signal).
        """
        # --- input validation ---
        assert isinstance(query, str) and query.strip(), (
            "query must be a non-empty string"
        )
        assert isinstance(orgid, str) and orgid.strip(), (
            "orgid must be a non-empty string"
        )
        assert object_class in VALID_CLASSES, (
            f"object_class must be one of {sorted(VALID_CLASSES)}, got {object_class!r}"
        )

        resp = self._get(
            f"{orgid}/name-search",
            params={"object": query, "class": object_class, "fmt": "json"},
        )
        if resp.status_code != 200:
            raise BioCycError(
                f"name-search failed (HTTP {resp.status_code}) for {query!r}."
            )

        # BioCyc returns the literal string EMPTY-RESULT when nothing matches
        if resp.text.strip() == "EMPTY-RESULT":
            return []

        try:
            payload = resp.json()
        except ValueError as e:
            raise BioCycError(
                f"Unexpected non-JSON search response for {query!r}: {resp.text!r}"
            ) from e

        # RESULTS may be missing OR explicitly null -> treat as no matches
        rows = payload.get("RESULTS") or []
        results = []
        for row in rows:
            frame_id = row.get("OBJECT-ID")
            if not frame_id:
                continue
            results.append(
                {
                    "frame_id": frame_id,
                    "common_name": row.get("COMMON-NAME", ""),
                    "url": self._object_url(orgid, frame_id, object_class),
                }
            )
        return results

    @staticmethod
    def _object_url(orgid: str, frame_id: str, object_class: str) -> str:
        """Build the class-correct, human-resolvable BioCyc URL for citation."""
        # Always use NEW-IMAGE format for consistency
        return f"https://biocyc.org/{orgid}/NEW-IMAGE?object={frame_id}"

    # --- get biocyc object-----------------------------------------------------

    def get_biocyc_object(
        self,
        frame_id: str,
        orgid: str = "ECOLI",
        detail: str = "full",
    ) -> dict:
        """
        Retrieve one BioCyc object's annotation, parsed from ptools-XML.

        Returns:
            dict: Flat annotation payload with keys frame_id, orgid,
            object_class, common_name, synonyms, comment, references,
            ec_number, locations, chemical_formula, and url.

        Raises:
            ObjectNotFoundError: If the frame does not exist (HTTP 404 or an <Error> element in the response).
            BioCycError: On other HTTP or parse failures.
        """
        assert isinstance(frame_id, str) and frame_id.strip(), (
            "frame_id must be a non-empty string"
        )
        assert isinstance(orgid, str) and orgid.strip(), (
            "orgid must be a non-empty string"
        )
        assert detail in VALID_DETAIL, (
            f"detail must be one of {sorted(VALID_DETAIL)}, got {detail!r}"
        )

        resp = self._get(
            "getxml",
            params={"id": f"{orgid}:{frame_id}", "detail": detail},
        )
        if resp.status_code == 404:
            raise ObjectNotFoundError(f"{orgid}:{frame_id} not found (HTTP 404).")
        if resp.status_code != 200:
            raise BioCycError(
                f"getxml failed (HTTP {resp.status_code}) for {orgid}:{frame_id}."
            )
        self._ensure_xml_response(resp, endpoint="getxml", orgid=orgid)
        return parse_object(resp.text)  # defensive <Error> check lives inside

    # --- get biocyc object relations -----------------------------------

    def get_related_objects(
        self,
        frame_id: str,
        relation: str,
        orgid: str = "ECOLI",
        detail: str = "low",
    ) -> list[dict]:
        """
        Traverse a relationship from one object to a set of related objects.

        `relation` is one of VALID_RELATIONS (an apixml API function).

        Returns:
            list[dict]: Lightweight refs in the form
            [{frame_id, orgid, object_class, common_name, synonyms, url}, ...].
            An empty list means the relation yielded no objects.

        Raises:
            ObjectNotFoundError: If the source frame does not exist.
            BioCycError: On other HTTP or parse failures.
        """
        assert isinstance(frame_id, str) and frame_id.strip(), (
            "frame_id must be a non-empty string"
        )
        assert isinstance(orgid, str) and orgid.strip(), (
            "orgid must be a non-empty string"
        )
        assert relation in VALID_RELATIONS, (
            f"relation must be one of {sorted(VALID_RELATIONS)}, got {relation!r}"
        )
        assert detail in VALID_DETAIL, (
            f"detail must be one of {sorted(VALID_DETAIL)}, got {detail!r}"
        )

        resp = self._get(
            "apixml",
            params={"fn": relation, "id": f"{orgid}:{frame_id}", "detail": detail},
        )
        if resp.status_code == 404:
            raise ObjectNotFoundError(f"{orgid}:{frame_id} not found (HTTP 404).")
        if resp.status_code != 200:
            raise BioCycError(
                f"apixml {relation} failed (HTTP {resp.status_code}) for {orgid}:{frame_id}."
            )
        self._ensure_xml_response(resp, endpoint="apixml", orgid=orgid)
        return parse_object_list(resp.text)

    # --- BioVelo xmlquery ------------------------------------------------

    def _xmlquery(
        self,
        fn: str,
        orgid: str,
        frame_id: str,
        detail: str = "low",
    ) -> tuple[list[dict], list[str]]:
        """Query the BioVelo xmlquery endpoint.

        Raises:
            ValueError: If fn is not in _VALID_XMLQUERY_FNS or frame_id contains invalid chars.
            BioCycError: If the response contains an error element.
        """
        if fn not in _VALID_XMLQUERY_FNS:
            raise ValueError(f"fn {fn!r} not in allowed set")
        if not _FRAME_ID_RE.fullmatch(frame_id):
            raise ValueError(f"frame_id {frame_id!r} contains invalid characters")
        query = f"[x:x<-{fn}({orgid.lower()}~{frame_id})]"
        resp = self._get("xmlquery", params={"detail": detail, "query": query})
        self._ensure_xml_response(resp, endpoint="xmlquery", orgid=orgid)
        return parse_xmlquery_response(resp.text)


if __name__ == "__main__":
    load_dotenv()
    with BioCycClient() as client:
        print(f"Connected. KB version: {client.get_kb_version()}")
