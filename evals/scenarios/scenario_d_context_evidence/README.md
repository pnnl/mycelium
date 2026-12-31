# Scenario D — context evidence retrieval

This snapshot contains one shared finding, the matching Project Memory route,
and a real audit-only notebook. The exact differential output lives only in
the notebook's selected evidence cell so a chat regression can verify that
OPAL uses `get_context_evidence` rather than paraphrasing the routing summary.

The user names the context key and asks for the exact stored computation. The
production agent must request the bounded notebook TOC before selected cells,
must not rerun analysis, and must cite the context key in its answer.
