"""Execute explicit browser requests inside the process that serves their evaluation workspace.

Each supplied evaluation copy uses its catalog registry and the standard background worker
thread, wake callback, claim, recovery and execution methods. The worker scans a bounded
page of browser task publications per tick. Other queue kinds and historical investigations
are outside this worker's discovery path. Use serving_browser_workers around the server.
"""
from contextlib import ExitStack, contextmanager

from opal.background_worker import BackgroundWorker
from opal.core_utils import workspace_llm_scope
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.tool_executors import (
    background_finding_normalizer, background_tool_definitions,
    background_tool_instructions, build_tool_executors,
)


def build_browser_investigator(ctx):
    """Construct the configured production investigator with this copy's executors and store."""
    config = ctx.project_config
    instructions = background_tool_instructions(config)
    instructions.extend(config.background_investigator.get("instructions", []))
    return make_investigator(
        tool_executors=build_tool_executors(ctx.store, data_dir=str(ctx.data_dir),
                                           schema_dir=str(ctx.schema_dir), project_config=config),
        tool_definitions=background_tool_definitions(config),
        knowledge_store=ctx.store,
        workspace_instructions=instructions,
        finding_content_normalizer=background_finding_normalizer(config),
    )


_PAGE_SIZE = 32
_BROWSER_PREFIX = "browser-investigation:"
# Under the operation index's binary collation, semicolon immediately follows colon.
_BROWSER_END = "browser-investigation;"
# Page the existing operation index first, then inspect the status of those rows.
# A large historical queue cannot starve a browser task or expand one tick's page.
_PAGE_SQL = """
    SELECT page.operation, page.id, queue.status
    FROM (
        SELECT operation, id, output, active FROM entries
        WHERE operation > ? AND operation < ?
        ORDER BY operation LIMIT ?
    ) AS page
    LEFT JOIN work_queue AS queue ON queue.entry_id = page.id AND queue.kind = 'investigation'
        AND page.active = 1 AND page.output = 'task'
    ORDER BY page.operation
"""


def _browser_page(connection, cursor):
    return list(connection.execute(_PAGE_SQL, (cursor, _BROWSER_END, _PAGE_SIZE)))


class BrowserWorker(BackgroundWorker):
    def __init__(self, catalog, workspace_id, *, build=build_browser_investigator):
        self.catalog = catalog
        self.workspace_id = workspace_id
        self.cursor = _BROWSER_PREFIX
        registry = catalog.registries[workspace_id]
        config = dict(registry.reload_project_config(workspace_id).background_worker)
        config.update(enabled=True, poll_interval_s=5)
        super().__init__(registry, build, config=config)

    def tick(self):
        """Check one page under the current workspace credential; invalid credentials fail before claims."""
        ctx = self.catalog.context(self.workspace_id)
        config = self._current_project_config(self.workspace_id, ctx)
        with workspace_llm_scope(self.workspace_id, config):
            with ctx.store.locked():
                index = ctx.store._index
                index.ensure()
                rows = _browser_page(index.connection, self.cursor)
            completed = 0
            ran_pending = False
            for operation, task_id, status in rows:
                if status == "pending" and ran_pending:
                    self.wake()
                    return completed
                self.cursor = operation
                if status in ("executing", "pending"):
                    outcome = self.run_browser_task(ctx, task_id)
                    completed += int(outcome == "completed")
                    ran_pending |= status == "pending"
            if len(rows) == _PAGE_SIZE:
                self.wake()
            else:
                self.cursor = _BROWSER_PREFIX
            return completed


@contextmanager
def serving_browser_workers(catalog, *, execute, build=build_browser_investigator):
    """Start opted-in workers and finish any claimed work before returning the leased stores."""
    with ExitStack() as cleanup:
        if execute:
            for workspace_id in catalog.registries:
                store = catalog.context(workspace_id).store
                with store.locked():
                    store._writer.claim()
            for workspace_id, registry in catalog.registries.items():
                worker = BrowserWorker(catalog, workspace_id, build=build)
                cleanup.callback(registry.set_background_waker, None)
                cleanup.callback(worker.stop, timeout=None)
                worker.start()
        yield
