"""Project the current scientific model and linked work for one authorized workspace member.

Each request reads the model, visible store records and membership index under the store's
writer lock. Qualifications travel with the claim and its current version. BrowserReader
serves overview, search, topic, record and task routes without starting work or delivery.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import re
import json

from opal.optimization.browser_record_reader import (RECORD_TYPES, bounded_claim, digest, project_record, record_token,
                                        view_token, wording, record_part)
from opal.optimization.browser_work_reader import work_items, private_system_tasks
from opal.knowledge.mycelium_model import build_model_view, topic_view
from opal.networking.pollinate_batch import ELIGIBLE_ENTRY_TYPES

MAX_BYTES = 65536
PAGE = 24


class _Snapshot:
    def __init__(self, ctx, viewer):
        from opal.knowledge.planning_integrity import intact
        from opal.knowledge.planning_view import unavailable_records

        excluded = unavailable_records(ctx, viewer)
        self.ctx, self.viewer, self.workspace_id = ctx, viewer, ctx.workspace_id
        self.model = build_model_view(ctx.store, ctx.project_config, viewer)
        self.all = {entry.entry_id: entry for entry in ctx.store.read_entries(viewer=viewer)
                    if entry.entry_id not in excluded
                    and ctx.store._index.context_lineage(entry.entry_id, viewer, "team", None)[0]
                    and intact(ctx.store, entry)}
        self.science = getattr(ctx.project_config, "raw", {}).get("science_demo") is True
        types = RECORD_TYPES | {"dataset"} if self.science else RECORD_TYPES
        self.records = {i: e for i, e in self.all.items() if e.entry_type in types}
        self.threads = {t["thread_id"]: t["entry_id"] for t in self.model.threads if t["entry_id"] in self.records}
        self.members = defaultdict(list)
        self._load_members()
        self.incoming = defaultdict(list)
        self.edges = []
        for model_edge in self.model.edges:
            if any(i not in self.all for i in (model_edge["entry_id"], model_edge["target_id"], model_edge["source_id"])):
                continue
            edge = self._current_edge(model_edge)
            self.incoming[edge["target_id"]].append(edge)
            self.edges.append(edge)
        self.model = replace(self.model, edges=tuple(self.edges))
        self.relationships = {edge["entry_id"]: edge for edge in self.edges}
        private = private_system_tasks(ctx.store, viewer, self.all)
        self.all.update({key: task for key, task in private.items() if key not in excluded})
        from opal.knowledge.scientific_premises import premise_state
        self.premises = premise_state(ctx.store)
        self.work = work_items(self)

    def _current_edge(self, edge):
        target = self.all[edge["target_id"]]
        relation = self.all[edge["entry_id"]]
        contribution = self.all[edge["source_id"]].metadata.get("browser_contribution") or {}
        expected = relation.metadata.get("target_token")
        if not expected and contribution.get("target_id") == target.entry_id:
            expected = contribution.get("target_token")
        current = record_token(self.workspace_id, target, pending_review=self.pending_review(target))
        return dict(edge, target_token=expected,
                    needs_reassessment=bool(edge["needs_reassessment"] or (expected and expected != current)))

    def _load_members(self):
        query = ("SELECT m.thread_id, m.entry_id, m.kind, e.id FROM members m "
                 "JOIN entries e ON e.position=m.position ORDER BY m.position DESC, m.rowid DESC")
        for thread, member, kind, origin in self.ctx.store._index.connection.execute(query):
            if thread in self.threads and member in self.records and not self.records[member].stale and origin in self.all:
                self.members[thread].append((member, kind))

    def material(self, entry):
        state = entry.metadata.get("thread_state", {})
        stable = state.get("thread_id")
        if self.threads.get(stable) == entry.entry_id:
            return [i for i, kind in self.members[stable] if kind == "material"]
        return [i for i in state.get("material_evidence_ids", []) if i in self.records]

    def pending_review(self, entry):
        if entry.entry_type == "thread":
            lineage = self.ctx.store._index.context_lineage
            # Legacy threads copied a review bit once. Only planning versions
            # have their own independently releasable review state.
            keys = list(self.material(entry))
            if entry.metadata.get("planning_version") == 1:
                keys.append(entry.entry_id)
            return any(lineage(key, self.viewer, "team", None)[1]["pending_review"] for key in keys)
        return bool(entry.metadata.get("pending_review"))

    def item(self, entry_id, *, detail=False):
        if entry_id not in self.records:
            raise KeyError("not_found")
        record = bounded_claim(project_record(self, self.records[entry_id]), detail=detail)
        if self.science:
            from opal.optimization.science_demo_source import EVIDENCE_TITLES
            record["title"] = EVIDENCE_TITLES.get(entry_id, record["title"])
            if record["type"] == "dataset":
                record["permissions"] = []
        return record

    def nodes(self):
        threads = list(self.threads.items())
        threads.sort(key=lambda t: t[0])
        threads.sort(key=lambda t: self.records[t[1]].timestamp, reverse=True)
        threads.sort(key=lambda t: self.records[t[1]].metadata.get("priority") or 0, reverse=True)
        navigation = sorted((e.entry_id, e.entry_id) for e in self.records.values()
                            if not e.stale and e.entry_type in {"open_question", "concept"})
        return threads, navigation

    def node(self, stable, version, *, detail=False):
        e = self.records[version]
        record = self.item(version, detail=detail)
        state = e.metadata.get("thread_state", {})
        title = record["title"]
        if e.entry_type in {"concept", "open_question"} and not record.get("incomplete"):
            title = record["text"].splitlines()[0] if record["text"] else title
            if len(title) > 160:
                title = title[:159] + "…"
        return {**record, "title": title, "id": stable, "current_record_id": version, "updated_at": record.get("updated_at", e.timestamp),
                "objective_ids": state.get("objective_ids", e.metadata.get("objective_ids", [])),
                "synthesis": record.get("text", "") if e.entry_type == "thread" else "",
                "open_question": state.get("open_question", "") if not record.get("incomplete") else "",
                "remaining_gap": state.get("remaining_gap", "") if not record.get("incomplete") else ""}

    def objectives(self):
        thread_ids = set(self.threads.values())
        latest = next((e for i, e in reversed(self.records.items()) if i in thread_ids), None)
        progress = {}
        if latest:
            for item in latest.metadata.get("objective_progress", []):
                if any(i not in self.all for i in item.get("evidence_entry_ids", [])):
                    continue
                summary = item.get("summary", "")
                gaps = item.get("unresolved_gaps", [])
                if len(summary) > 800 or len(gaps) > 4:
                    progress[item["objective_id"]] = dict(incomplete=True, source_entry_id=latest.entry_id)
                else:
                    progress[item["objective_id"]] = dict(status=item.get("status"), summary=summary,
                        unresolved_gaps=gaps, source_entry_id=latest.entry_id)
        return [dict(id=o["id"], title=o["outcome"], priority=o.get("priority"), **progress.get(o["id"], {}))
                for o in self.model.objectives]

    def unprocessed(self):
        processed = {row[0] for row in self.ctx.store._index.connection.execute("SELECT entry_id FROM processed")}
        times = [e.timestamp for i, e in self.records.items() if i not in processed
                 and not str(e.metadata.get("publication_operation", "")).startswith("mycelium-model:")
                 and e.entry_type in ELIGIBLE_ENTRY_TYPES and not e.stale and e.share_scope != "private"]
        return dict(count=len(times), oldest=min(times, default=None))


def _science_chat_matches(snapshot, query):
    """Rank only the words authorized for this viewer, including restored decision wording."""
    terms = set(re.findall(r"\w+", query.casefold()))
    matches = []
    for entry in snapshot.records.values():
        if entry.stale:
            continue
        title = entry.metadata.get("title", "")
        words = set(re.findall(r"\w+", f"{title} {wording(entry)}".casefold()))
        score = len(terms.intersection(words))
        if score:
            matches.append((score, entry.timestamp, entry.entry_id))
    return [key for _, _, key in sorted(matches, reverse=True)]


def _coverage(omitted=False, next_cursor=None):
    return dict(omitted=omitted, next_cursor=next_cursor)


def _size(result):
    return len(json.dumps(result, ensure_ascii=True).encode())


def _bound(result):
    """Remove complete units, preserving a detail pointer if even the focus cannot fit."""
    for key in ("records", "topics"):
        for item in reversed(result.get(key, [])):
            if item.get("incomplete"):
                result["coverage"]["omitted"] = True
            if _size(result) > MAX_BYTES:
                pointer = {k: item[k] for k in ("id", "current_record_id", "type", "workspace_id") if k in item}
                pointer.update(title="Full record", text="", detail_id=item.get("current_record_id", item["id"]),
                               permissions=[], incomplete=True)
                item.clear()
                item.update(pointer)
                result["coverage"]["omitted"] = True
    for key in ("work", "relations", "objectives", "records", "topics"):
        while result.get(key) and _size(result) > MAX_BYTES:
            result[key].pop()
            result["coverage"]["omitted"] = True
    for key in ("topic", "record"):
        if key in result and _size(result) > MAX_BYTES:
            result[key] = dict(id=result[key]["id"], incomplete=True, text="", permissions=[])
            result["coverage"]["omitted"] = True
    if _size(result) > MAX_BYTES:
        raise ValueError("View cannot fit its response budget")
    return result


class BrowserReader:
    """Read one member's authorized workspace. The host authenticates and checks membership per request."""

    def __init__(self, ctx, viewer):
        if not isinstance(viewer, str) or not viewer.strip() or viewer == "system":
            raise KeyError("not_found")
        self.ctx, self.viewer = ctx, viewer

    def _page(self, cursor, scope, count, size):
        tag = digest([self.viewer, self.ctx.workspace_id, scope])
        offset = 0
        if cursor is not None:
            try:
                index, check = cursor.split(".")
                offset = int(index)
                if offset < 0 or len(index) > 12 or check != digest([tag, offset]):
                    raise ValueError
            except (ValueError, AttributeError):
                raise ValueError("Invalid cursor") from None
        end = offset + size
        next_cursor = f"{end}.{digest([tag,end])}" if end < count else None
        return slice(offset, end), _coverage(next_cursor is not None, next_cursor)

    def _with_plan(self, result):
        from opal.knowledge.planning_view import projection
        if plan := projection(self.ctx, self.viewer):
            result["planning"] = plan
        return result

    def overview(self, cursor=None):
        with self.ctx.store.locked():
            s = _Snapshot(self.ctx, self.viewer)
            threads, nav = s.nodes()
            section, coverage = self._page(cursor, "overview", max(len(threads), len(nav)), 12)
            topics = [s.node(i, v) for i, v in threads[section] + nav[section]]
            reps = []
            if s.science and cursor is None:
                from opal.optimization.science_workspace import map_records
                reps.extend(map_records(s))
            for tid, _ in threads[section]:
                material = [i for i, kind in s.members[tid] if kind == "material"]
                reps.extend(material[:2])
                if len(material) > 2:
                    coverage["omitted"] = True
            work = sorted(s.work.values(), key=lambda w: w["updated_at"], reverse=True)
            objectives = s.objectives()
            if len(work) > 20:
                coverage["omitted"] = True
            return _bound(self._with_plan(dict(assembled_at=datetime.now(timezone.utc).isoformat(),
                               scientific_updated_at=max((e.metadata.get("browser_updated_at") or e.timestamp for e in s.records.values()), default=None),
                               topics=topics, objectives=objectives, unprocessed=s.unprocessed(),
                               records=[s.item(i) for i in dict.fromkeys(reps)], work=work[:20], coverage=coverage)))

    def chat_context(self, query):
        """Find current evidence for a member's question and return links into the shared record view."""
        from opal.knowledge.network_context import ContextBudget, discover
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError("A chat question requires 1 to 500 characters.")
        budget = ContextBudget(candidates=16, entries=8)
        with self.ctx.store.locked():
            snapshot = _Snapshot(self.ctx, self.viewer)
            if snapshot.science:
                candidates = _science_chat_matches(snapshot, query)
                partial = False
            else:
                packet = discover(self.ctx.store, self.viewer, query, budget=budget)
                candidates = [row["entry_id"] for row in packet["entries"] if row["entry_id"] in snapshot.records]
                partial = packet["status"] == "partial"
            items = []
            for entry_id in candidates[:budget.entries]:
                record = snapshot.item(entry_id)
                qualified = bool(record.get("qualifications") or record.get("basis_changed") or record.get("incomplete"))
                items.append(dict(id=entry_id, title=record["title"], type=record["type"],
                                  text="" if qualified else record["text"],
                                  open_for_context=qualified, pending_review=record["pending_review"],
                                  source_user=snapshot.records[entry_id].source_user, record_token=record.get("record_token")))
            return self._with_plan(dict(items=items, method="workspace_evidence",
                                        coverage=_coverage(len(candidates) > budget.entries or partial)))

    def feed(self, view="following", cursor=None):
        """Read addressed updates or visible decisions whose owner cited this viewer's evidence."""
        from opal.optimization.browser_feed import feed_page

        with self.ctx.store.locked():
            return feed_page(_Snapshot(self.ctx, self.viewer), view, cursor, self._page)

    def search(self, q, cursor=None):
        if not isinstance(q, str) or len(q) > 500:
            raise ValueError("Invalid query")
        query = q.strip().casefold()
        with self.ctx.store.locked():
            s = _Snapshot(self.ctx, self.viewer)
            threads, nav = s.nodes()
            stable = {v: i for i, v in threads + nav}
            hits = []
            for i, e in reversed(s.records.items()):
                if e.stale or (e.entry_type == "thread" and i not in stable):
                    continue
                fields = [wording(e), e.metadata.get("thread_state", {}).get("title", "")]
                if query and any(query in str(field).casefold() for field in fields):
                    hits.append(i)
            section, coverage = self._page(cursor, ("search", query), len(hits), PAGE)
            records, topics = [], []
            for i in hits[section]:
                if i in stable:
                    topics.append(s.node(stable[i], i))
                else:
                    records.append(s.item(i))
            return _bound(dict(topics=topics, records=records, coverage=coverage))

    def record(self, entry_id, cursor=None):
        """Return an authorized record, relationship, or version-bound part of a large record."""
        with self.ctx.store.locked():
            s = _Snapshot(self.ctx, self.viewer)
            if entry_id.startswith("part~"):
                if cursor is not None:
                    raise ValueError("Ambiguous record continuation")
                parts = entry_id.split("~", 3)
                if len(parts) != 4:
                    raise KeyError("not_found")
                _, version, index, entry_id = parts
                cursor = version + "." + index
            edge = s.relationships.get(entry_id)
            if edge:
                record = project_record(s, s.all[entry_id])
                record.update(source_id=edge["source_id"], target_id=edge["target_id"],
                              predicate=edge["predicate"], rationale=edge["rationale"], permissions=[],
                              needs_reassessment=edge["needs_reassessment"], target_token=edge["target_token"])
            elif entry_id in s.records:
                record = project_record(s, s.records[entry_id])
            else:
                raise KeyError("not_found")
            if entry_id in s.records and s.records[entry_id].metadata.get('imported_execution_sha256'):
                from opal.distributed.trial_edition import review_previews
                previews = review_previews(self.ctx, self.viewer, s.records[entry_id])
                if previews:
                    record['trial_editions'] = previews
                    record['permissions'].append('trial.review')
            bounded = bounded_claim(record, detail=True)
            if cursor is not None or bounded.get("incomplete"):
                return record_part(self.viewer, record, cursor)
            work = [w for w in s.work.values() if entry_id == w["question_id"]
                    or entry_id in w.get("basis_record_ids", ()) or entry_id == w["result_record_id"]]
            return _bound(dict(record=bounded, work=work[:20], coverage=_coverage(len(work) > 20)))

    def task(self, entry_id):
        with self.ctx.store.locked():
            s = _Snapshot(self.ctx, self.viewer)
            if entry_id not in s.work or s.work[entry_id]["kind"] != "investigation":
                raise KeyError("not_found")
            return s.work[entry_id]

    def topic(self, entry_id, cursor=None):
        with self.ctx.store.locked():
            s = _Snapshot(self.ctx, self.viewer)
            stable = entry_id
            if entry_id in s.records:
                e = s.records[entry_id]
                if e.entry_type == "thread":
                    stable = e.metadata.get("thread_state", {}).get("thread_id")
                elif e.entry_type not in {"concept", "open_question"} or e.stale:
                    raise KeyError("not_found")
            elif stable not in s.threads:
                raise KeyError("not_found")
            current = s.threads.get(stable, stable)
            if current not in s.records:
                raise KeyError("not_found")
            focus = topic_view(s.model, current)
            near = {t["thread_id"] for t in focus.threads}
            threads = [tid for tid, _ in s.nodes()[0] if tid in near]
            selected_edges = [edge for edge in focus.edges if edge in s.edges]
            members = [(tid, i, k) for tid in threads for i, k in s.members[tid]]
            ordered = [i for _, i, k in members if k == "material"]
            for edge in selected_edges:
                ordered.extend((edge["source_id"], edge["target_id"], *edge["derived_from"]))
            ordered.extend(i for _, i, k in members if k != "material")
            ids = list(dict.fromkeys(i for i in ordered if i in s.records and i != current))
            earlier = [i for i,e in s.records.items() if e.entry_type == "thread"
                       and e.metadata.get("thread_state", {}).get("thread_id") in threads]
            work, unlinked = _linked_work(s, stable, threads, set(ids + earlier) | {current}, selected_edges)
            pages = max((len(ids) + 49) // 50, (len(work) + 19) // 20)
            page, coverage = self._page(cursor, ("topic", entry_id), pages, 1)
            record_ids = ids[page.start * 50:page.stop * 50]
            visible = set(record_ids) | {current}
            relations = [dict(thread_id=tid, record_id=i, membership=k) for tid, i, k in members if i in visible]
            relations.extend(dict(id=e["entry_id"], source_id=e["source_id"], target_id=e["target_id"],
                                  relation=e["predicate"], rationale=e["rationale"], target_token=e["target_token"],
                                  needs_reassessment=bool(e["needs_reassessment"]))
                             for e in selected_edges if {e["source_id"], e["target_id"]} <= visible)
            versions = [e for e in reversed(s.records.values()) if e.entry_type == "thread" and
                        e.metadata.get("thread_state", {}).get("thread_id") in threads and e.entry_id != current]
            changes = versions[:3]
            if entry_id in s.records and stable != entry_id and entry_id != current and s.records[entry_id] not in changes:
                changes.append(s.records[entry_id])
            changes = [dict(record_id=e.entry_id, updated_at=e.timestamp, change_type=e.metadata.get("change_type"))
                       for e in changes]
            coverage["omitted"] |= len(versions) > len(changes)
            return _bound(dict(topic=s.node(stable, current, detail=True), requested_id=entry_id,
                               records=[s.item(i) for i in record_ids], relations=relations, changes=changes,
                               work=work[page.start * 20:page.stop * 20], unlinked_in_flight=unlinked,
                               coverage=coverage))


def _linked_work(s, focus, threads, ids, edges):
    objectives = set()
    for tid in threads:
        e = s.records[s.threads[tid]]
        objectives.update(e.metadata.get("thread_state", {}).get("objective_ids", []))
    linked_tasks = {(s.records[i].metadata.get("delivery") or {}).get("source_task_id") for i in ids}
    items = []
    unlinked = 0
    for i, item in s.work.items():
        metadata = s.all[i].metadata if i in s.all else {}
        question = item["question_id"]
        if (question in {focus, *threads, *ids} or i in linked_tasks or item["result_record_id"] in ids
                or metadata.get("thread_id") in threads or metadata.get("objective_id") in objectives):
            items.append(item)
        elif item["state"] in {"pending", "executing"} and not any(
                (question, metadata.get("thread_id"), metadata.get("objective_id"))):
            unlinked += 1
    for e in edges:
        if e["predicate"] in {"addresses", "requires"}:
            for i in (e["source_id"], e["target_id"]):
                entry = s.records.get(i)
                if entry and entry.entry_type in {"recommendation", "experiment_proposal"}:
                    items.append(dict(id=i, kind=entry.entry_type, state="proposed", question_id=focus,
                                      updated_at=entry.timestamp, result_record_id=None))
    return sorted(items, key=lambda w: w["updated_at"], reverse=True), unlinked
