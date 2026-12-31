# Design Document: `get_gene_context` MCP Tool

## Overview

A composite MCP tool that fetches a gene's full biological context — product, reactions (with substrates), and pathway membership — in a single tool invocation, replacing the current 10+ sequential tool calls required for multi-hop gene queries.

---

## Design

### Tool signature

```python
@mcp.tool()
def get_gene_context(
    frame_id: str,
    orgid: str = "ECOLI",
    include_substrate_detail: bool = False,
) -> dict:
    """Return a gene's full biological context: product, reactions, and pathways.

    Requires the gene's BioCyc frame_id (use search_biocyc first to resolve a
    name or symbol to a frame_id). This tool does not resolve names internally;
    it composes the existing atomic tools and assumes the caller has already
    identified the correct frame.

    include_substrate_detail=False (default): substrate entries contain
    frame_id, common_name, and url only.
    include_substrate_detail=True: each substrate is fetched in full
    (adds one HTTP call per substrate).

    Returns a structured dict including an audit_log of every HTTP call made.
    If the gene is not found, returns {"found": false, "frame_id": ..., "orgid": ...}.
    """
```

**Rationale for requiring frame_id (not resolving internally):**  
This tool composes atomic BioCyc operations. Name resolution is itself an atomic operation (`search_biocyc`) and belongs at the call site, not hidden inside a composite. Keeping resolution external preserves composability, makes the call chain auditable, and avoids silent fallback behaviour when search returns multiple candidates.

### Response schema

```json
{
  "found": true,
  "gene": {
    "frame_id": "ACNB",
    "orgid": "ECOLI",
    "common_name": "acnB",
    "synonyms": ["b0118", "JW0114"],
    "comment": "...",
    "references": [{"pubmed_id": "..."}, ...],
    "url": "https://biocyc.org/ECOLI/NEW-IMAGE?object=ACNB"
  },
  "products": [
    {
      "frame_id": "ACNB-MONOMER",
      "common_name": "aconitase B",
      "ec_number": "4.2.1.3",
      "comment": "...",
      "references": [...],
      "url": "..."
    }
  ],
  "reactions": [
    {
      "frame_id": "ACO-RXN",
      "common_name": "aconitate hydratase",
      "comment": "...",
      "references": [...],
      "url": "...",
      "substrates": [
        {"frame_id": "CITRATE", "common_name": "citrate", "url": "..."},
        {"frame_id": "CIS-ACONITATE", "common_name": "cis-aconitate", "url": "..."}
      ]
    }
  ],
  "pathways": [
    {
      "frame_id": "TCA",
      "common_name": "TCA cycle I (prokaryotic)",
      "comment": "...",
      "references": [...],
      "url": "..."
    }
  ],
  "kb_version": "27.0",
  "warnings": [],
  "audit_log": [
    {"step": "gene",      "endpoint": "getxml",  "params": {"id": "ECOLI:ACNB", "detail": "full"},               "status": "ok"},
    {"step": "products",  "endpoint": "apixml",  "params": {"fn": "all-products-of-gene", "id": "ECOLI:ACNB"},   "status": "ok"},
    {"step": "product:0", "endpoint": "getxml",  "params": {"id": "ECOLI:ACNB-MONOMER", "detail": "full"},        "status": "ok"},
    {"step": "reactions", "endpoint": "apixml",  "params": {"fn": "reactions-of-gene", "id": "ECOLI:ACNB"},       "status": "ok"},
    {"step": "rxn:0",     "endpoint": "getxml",  "params": {"id": "ECOLI:ACO-RXN", "detail": "full"},             "status": "ok"},
    {"step": "substrates:rxn:0", "endpoint": "apixml", "params": {"fn": "substrates-of-reaction", "id": "ECOLI:ACO-RXN"}, "status": "ok"},
    {"step": "pathways",  "endpoint": "apixml",  "params": {"fn": "pathways-of-gene", "id": "ECOLI:ACNB"},        "status": "ok"},
    {"step": "pathway:0", "endpoint": "getxml",  "params": {"id": "ECOLI:TCA", "detail": "full"},                 "status": "ok"},
    {"step": "kb_version","endpoint": "kb-version", "params": {"orgid": "ECOLI"},                                 "status": "ok"}
  ]
}
```

`audit_log` entries use `"status": "ok"`, `"warning"`, or `"error"`. Failed sub-fetches produce a warning entry and are omitted from the corresponding array; they do not abort the tool.

### Internal call sequence

All HTTP calls go through the existing `BioCycClient._get()` with its 1 s rate limit.

```
1.  kb-version(ECOLI)                                → provenance string
2.  getxml(ACNB, detail=full)                        → gene object
3.  apixml(all-products-of-gene, ACNB)               → product stubs
4.  getxml(product_1, detail=full)                   → product object      [first product only — see D2]
5.  apixml(reactions-of-gene, ACNB)                  → reaction stubs
6.  getxml(rxn_1, detail=full)                       → reaction object     ┐ one per reaction
7.  apixml(substrates-of-reaction, rxn_1)            → substrate stubs     ┘ (always fetched)
    [if include_substrate_detail=True:]
8.  getxml(substrate_1, detail=full)                 → full substrate      ─ one per substrate
9.  apixml(pathways-of-gene, ACNB)                   → pathway stubs
10. getxml(pathway_1, detail=full)                   → pathway object      ─ one per pathway
```

Total HTTP calls (default): typically 9–14. With `include_substrate_detail=True`: +1 per substrate (typically +4–8).

LLM tool invocations: 1 (vs. 10+). End-to-end wall time: ~15–20 s (vs. ~40–60 s).

### Where the code lives

| File | Change |
|------|--------|
| `src/ttym/biocyc_client.py` | Add `get_gene_context()` method on `BioCycClient` |
| `src/ttym/mcp_server.py` | Add `@mcp.tool()` wrapper calling `client.get_gene_context()` |
| `tests/test_get_gene_context.py` | New test file (see Test Strategy) |

The composite logic lives in `BioCycClient`, not in `mcp_server.py`. The MCP layer stays thin.

---

## Human Design Decisions

**D1 — Substrate detail level. CONFIRMED.**  
Default: stubs (frame_id, name, url) via `apixml(substrates-of-reaction, detail=low)`. Full substrate objects available via `include_substrate_detail=True` parameter (adds one `getxml` call per substrate).

**D2 — Product scope. CONFIRMED with TODO.**  
Only the first product returned by `all-products-of-gene` is fetched in full. Genes with isoforms, frameshifts, or alternate start sites will have additional products silently omitted.  
> **TODO:** Before implementing, confirm whether any high-priority E. coli genes have multiple functionally distinct products that should be retrieved. If so, consider a `max_products` parameter. For now, implementation fetches index 0 only and adds a warning if additional product stubs exist.

**D3 — Pathway depth. CONFIRMED.**  
Pathways are returned with their own annotation (comment, references, url) but without member genes or compounds. A separate pathway-expansion tool will be added in a future iteration.

**D4 — Error granularity. CONFIRMED.**  
If any sub-fetch fails (404 or `BioCycError`), the failed object is omitted from its array and a warning is added to `"warnings"`. The tool never raises; it always returns a dict. A complete failure on the top-level gene fetch returns `{"found": false, ...}`.

**D5 — `kb_version` inclusion. CONFIRMED.**  
The response includes `kb_version` to support provenance in source-backed answers ("data from EcoCyc v27.0").

---

## Tradeoffs

| Concern | Current (10 tools) | `get_gene_context` (1 tool) |
|---------|-------------------|-----------------------------|
| LLM tool calls | ~10 | 1 |
| LLM reasoning turns | 6–8 | 1–2 |
| Token overhead | ~5,000–8,000 | ~1,500–3,000 |
| Wall time (end-to-end) | ~40–60 s | ~15–20 s (~2–3× faster) |
| HTTP call time only | ~12–15 s | ~12–15 s (identical) |
| Composability | High — each tool can be used alone | Lower — composite is all-or-nothing |
| Debuggability | Easy — can inspect each step | Harder — but `audit_log` restores visibility |
| Flexibility | LLM decides what to fetch | Fixed traversal depth |
| Blast radius of a bug | Limited to one fetch | Affects the whole context result |

End-to-end wall time improves (~2–3×) because the current workflow interleaves LLM inference (~2–3 s per turn) with each HTTP call. With `get_gene_context`, those intermediate reasoning turns are eliminated: HTTP calls execute serially in Python with no model latency between them. The HTTP call count and 1 s rate limit are unchanged; the savings come from removing LLM round-trips.

The `audit_log` addresses the debuggability regression: every HTTP call's endpoint, params, and status are recorded in the response, making the composite tool as auditable as the manual multi-step workflow.

---

## Security and Safety

**S1 — No new attack surface.**  
`get_gene_context` calls the same `BioCycClient` methods as the existing tools. No new HTTP endpoints, no new auth paths, no new input parsing.

**S2 — Input validation. CONFIRMED.**  
`frame_id` and `orgid` are passed directly into `BioCycClient.get_biocyc_object()` and `get_related_objects()`, which already assert non-empty strings. The MCP wrapper must not bypass these assertions. No user-supplied input reaches a shell or SQL context; all values flow to HTTP query parameters only, handled by the `requests` library.

**S3 — Partial-failure containment.**  
A 404 or `BioCycError` on any sub-fetch must be caught internally, recorded in `audit_log` with `"status": "error"`, and added to `"warnings"`. It must never propagate as an unhandled exception that crashes the MCP server process.

**S4 — Response size. CONFIRMED.**  
If the total number of reactions + pathways fetched would exceed **50**, truncate to 50, add a warning, and note the count of omitted objects. This prevents pathological cases from flooding the LLM context window.

**S5 — Credentials.**  
No change to credential handling. The tool uses the singleton `BioCycClient` already initialized with `BIOCYC_USERNAME` / `BIOCYC_PASSWORD` from environment.

**S6 — Rate limiting.**  
The 1 s per-request rate limit is preserved. `get_gene_context` must not attempt to bypass or parallelize HTTP calls without an explicit decision to revise the rate-limiting strategy (which would require reviewing BioCyc's fair-use terms).

---

## Test Development Strategy (Red → Green)

Tests live in `tests/test_get_gene_context.py` and follow the existing fixture-based pattern in the test suite. All HTTP calls are mocked; no network access in tests.

### Phase 1 — Red (write tests before implementation)

Write all tests against the intended interface. All fail because the method does not exist yet.

```
tests/
  fixtures/
    gene_acnb.xml              # gene getxml response
    protein_acnb.xml           # getxml for ACNB-MONOMER
    products_acnb.xml          # apixml all-products-of-gene response
    products_acnb_multi.xml    # apixml response with >1 product stub (D2 TODO test)
    reaction_aco.xml           # getxml for ACO-RXN
    substrates_aco.xml         # apixml substrates-of-reaction response (stubs)
    substrate_citrate.xml      # getxml for CITRATE (full, for include_substrate_detail tests)
    pathways_acnb.xml          # apixml pathways-of-gene response
    pathway_tca.xml            # getxml for TCA cycle
    reactions_51.xml           # apixml response with 51 reaction stubs (S4 truncation test)
```

**Test cases (all initially failing):**

| Test | Assertion |
|------|-----------|
| `test_happy_path_acnb` | Returns gene, 1 product with EC, 2 reactions each with substrate stubs, 1 pathway, kb_version |
| `test_gene_not_found` | Returns `{"found": false}` when gene getxml returns 404 |
| `test_product_not_found` | Returns gene + `warnings` entry; `products` is `[]` |
| `test_reaction_fetch_fails` | Reaction omitted from `reactions`; `warnings` contains its frame_id |
| `test_no_reactions` | `reactions: []` when `reactions-of-gene` returns empty |
| `test_no_pathways` | `pathways: []` when `pathways-of-gene` returns empty |
| `test_substrate_stubs_default` | Each reaction includes `substrates` with frame_id, common_name, url — no chemical_formula |
| `test_include_substrate_detail_true` | With flag=True, substrates include chemical_formula and comment from full fetch |
| `test_include_substrate_detail_false` | With flag=False (default), no extra getxml calls issued for substrates |
| `test_only_first_product_fetched` | When `products_acnb_multi.xml` has 2 stubs, only 1 full fetch is made; warning added |
| `test_audit_log_present` | Response contains `audit_log` key |
| `test_audit_log_records_all_steps` | `audit_log` contains one entry per HTTP call made, each with `step`, `endpoint`, `params`, `status` |
| `test_audit_log_records_warning_on_failure` | When a sub-fetch fails, `audit_log` entry has `"status": "error"` |
| `test_truncation_at_50` | With 51 reactions mocked, `reactions` is capped at 50, `warnings` notes truncation |
| `test_kb_version_in_response` | Top-level `kb_version` field is present and non-empty |
| `test_mcp_tool_wraps_client` | MCP `get_gene_context` tool delegates to `BioCycClient.get_gene_context` and returns result unchanged |

### Phase 2 — Green (implement to pass tests)

1. Add `get_gene_context()` to `BioCycClient` in `biocyc_client.py`.
2. Add `@mcp.tool()` wrapper in `mcp_server.py`.
3. Run `pytest tests/test_get_gene_context.py` until all pass.
4. Run full suite (`pytest`) to confirm no regressions.

### Phase 3 — Refactor

Once green: review for duplication with existing fetch-and-catch patterns. Extract repeated logic into a private `_safe_fetch` helper if it appears in three or more places.

---

## Version Control Strategy

```
git config user.name  "Developer"
git config user.email "dev@example.com"
```

### Branch

```
git checkout -b feature/get-gene-context
```

### Commits (one per phase, signed off against passing tests)

| Commit message | Contents |
|----------------|----------|
| `test: add failing tests for get_gene_context` | `tests/test_get_gene_context.py` + fixture files only; no implementation |
| `feat: implement get_gene_context on BioCycClient` | `src/ttym/biocyc_client.py` changes; tests go green |
| `feat: expose get_gene_context as MCP tool` | `src/ttym/mcp_server.py` wrapper; MCP tool test goes green |
| `docs: add get_gene_context design document` | This file |
| `docs: update biocyc skill for get_gene_context` | `.claude/skills/biocyc/SKILL.md` |

No force-pushes. No squash until after human gate review.

---

## Final Human Gate

Before merging to `main`, a human reviewer must verify the following checklist. This gate exists because `get_gene_context` changes the observable LLM behaviour of the system and requires live-API validation that no automated test can substitute for.

### Design decision sign-off

- [x] **D1** — substrate stubs by default; `include_substrate_detail=True` for full objects
- [x] **D2** — first product only; warning emitted when additional product stubs exist
- [x] **D3** — pathway expansion excluded; separate tool planned
- [x] **D4** — partial failures omit the object and add to `warnings`; tool never raises
- [x] **D5** — `kb_version` included in response
- [x] **S2** — no user input reaches shell or SQL context
- [x] **S4** — truncation threshold is 50 reactions + pathways combined

### Automated checks

- [ ] All tests in `tests/test_get_gene_context.py` pass.
- [ ] Full test suite (`pytest`) passes with no regressions.
- [ ] `audit_log` entries reviewed in at least one test output to confirm format.

### End-to-end live validation (human required)

A human must run the tool against the live BioCyc API and review the result before merge. Automated tests use fixtures and cannot catch BioCyc schema changes or data surprises.

**Procedure:**

1. Start the MCP server locally with valid credentials.
2. Call `search_biocyc("acnB", "ECOLI", "Genes")` and note the returned `frame_id`.
3. Call `get_gene_context(frame_id, "ECOLI")` with default parameters.
4. Review the response against the EcoCyc acnB page (https://ecocyc.org/gene?orgid=ECOLI&id=EG12316) and verify:
   - Gene name, synonyms, and b-number are correct.
   - At least one protein product is returned with the correct EC number (4.2.1.3).
   - Both aconitate hydratase reactions are present.
   - Substrates list citrate, cis-aconitate, and isocitrate.
   - TCA cycle pathway is present.
   - `kb_version` matches the current EcoCyc release.
   - `audit_log` lists every HTTP call with correct endpoints and `"status": "ok"`.
   - `warnings` is empty for this well-characterised gene.
5. Repeat with `lacZ` as a second well-characterised gene.
6. Sign off below once both validations pass.

**Validation sign-off:**

> Validated by: ___________________  Date: ___________  
> acnB response correct: [ ]  lacZ response correct: [ ]  
> Notes: _______________________________________________
