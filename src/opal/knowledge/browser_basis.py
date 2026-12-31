"""Persist the disclosure boundary of one explicit browser investigation.

A run writes an owner-only manifest before exposing any bytes to the model.
The first private read is sticky. Partial capture stops publication. Only the
scoped investigator can promote a finished notebook and finding together.
Use BrowserBasis for read receipts and publish for the final store append.
"""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from uuid import NAMESPACE_URL, UUID, uuid5


class BrowserOutputBlocked(RuntimeError):
    """A safe reason code for a blocked browser task."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode()


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        try:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            temporary = file.name
        except BaseException:
            os.unlink(file.name)
            raise
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def vault(ctx):
    path = Path(ctx.root) / 'browser-investigations'
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink():
        raise BrowserOutputBlocked('output_restricted')
    return path


def current_config(ctx, viewer):
    try:
        config = ctx.store.current_browser_config()
        if viewer in config.users:
            return config
    except Exception:
        pass
    raise BrowserOutputBlocked('permission_changed')


def dataset_scope(ctx, viewer, dataset_id, config=None):
    config = config if config is not None else current_config(ctx, viewer)
    grant = config.datasets.get(dataset_id)
    if not isinstance(grant, dict):
        return None
    scope = grant.get('share_scope', 'workspace')
    if scope == 'workspace' or (scope == 'private' and grant.get('source_user') == viewer):
        return scope
    return None


def receipt_bytes(directory, state):
    """Read the captured delivery sequence, rejecting missing, renamed or changed bytes."""
    exposures = state['exposures']
    if not isinstance(exposures, list) or not 1 <= len(exposures) <= BrowserBasis.limit:
        raise ValueError('invalid exposure sequence')
    for index, receipt in enumerate(exposures):
        filename = 'exposure-%03d.bin' % index
        path = directory / filename
        if receipt['file'] != filename or path.resolve() != path.absolute():
            raise ValueError('invalid receipt path')
        size = receipt['bytes']
        if type(size) is not int or not 0 <= size <= 1024 * 1024 or path.stat().st_size != size:
            raise ValueError('invalid receipt size')
        data = path.read_bytes()
        if len(data) != size or sha256(data) != receipt['sha256']:
            raise ValueError('invalid receipt digest')
        yield receipt, data


class BrowserBasis:
    limit = 256

    def __init__(self, ctx, viewer, task_id, output_scope):
        config = current_config(ctx, viewer)
        if output_scope not in ('private', 'workspace'):
            raise BrowserOutputBlocked('permission_changed')
        self.ctx = ctx
        self.viewer = viewer
        self.task_id = task_id
        root = vault(ctx)
        # Pre-upgrade attempts used random UUID4 directories with no task claim.
        for path in root.iterdir():
            if not path.is_dir():
                continue
            try:
                if UUID(path.name).version != 4:
                    continue
                previous = json.loads((path / 'basis.json').read_bytes())
                if previous['task_id'] == task_id:
                    raise BrowserOutputBlocked('prior_attempt_restricted')
            except (OSError, ValueError, KeyError):
                raise BrowserOutputBlocked('unknown_prior_capture') from None
        identity = str(uuid5(NAMESPACE_URL, 'browser-basis:' + canonical([viewer, task_id]).decode()))
        self.directory = root / identity
        try:
            self.directory.mkdir(mode=0o700)
        except FileExistsError:
            raise BrowserOutputBlocked('prior_attempt_restricted') from None
        self.state = dict(task_id=task_id, requester=viewer, scope=output_scope,
                          status='capturing', sources=[], exposures=[])
        from opal.distributed.release_basis import new_capture
        capture = new_capture(config)
        if capture is not None:
            self.state['release_capture'] = capture
        self.save()

    def observe_request(self, request):
        self.before_delivery('provider_request', {}, canonical(request).decode())

    def save(self):
        atomic_write(self.directory / 'basis.json', canonical(self.state))

    def block(self, reason='output_restricted'):
        self.state.update(status='blocked', reason=reason, scope='private')
        self.save()
        raise BrowserOutputBlocked(reason)

    def capture(self, kind, identity, version, scope, channel, **details):
        if self.state['status'] != 'capturing' or scope not in ('private', 'workspace'):
            self.block()
        reference = dict(kind=kind, id=identity, version=version, scope=scope, channel=channel, **details)
        release = self.state.get('release_capture')
        if release is not None:
            from opal.distributed.release_basis import record_exposure
            record_exposure(release, kind, identity, version, scope)
            self.save()
        if reference in self.state['sources']:
            return
        if len(self.state['sources']) >= self.limit:
            self.block('capture_overflow')
        if scope == 'private':
            self.state['scope'] = 'private'
        self.state['sources'].append(reference)
        self.save()

    def before_delivery(self, channel, request, response):
        """Persist the exact outgoing bytes and their digest before the model can consume them."""
        self.check_current_access()
        encoded = response.encode()
        if len(self.state['exposures']) >= self.limit or len(encoded) > 1024 * 1024:
            self.block('capture_overflow')
        filename = 'exposure-%03d.bin' % len(self.state['exposures'])
        atomic_write(self.directory / filename, encoded)
        receipt = dict(channel=channel, request=request, sha256=sha256(encoded),
                       bytes=len(encoded), file=filename, scope=self.state['scope'])
        self.state['exposures'].append(receipt)
        self.save()

    def check_current_access(self):
        if self.state['status'] != 'capturing':
            self.block()
        try:
            config = current_config(self.ctx, self.viewer)
        except BrowserOutputBlocked:
            self.block('permission_changed')
        for source in self.state['sources']:
            if source['kind'] == 'record':
                store = self.ctx.store
                with store.locked():
                    entry = store.get_visible_entry(source['id'], self.viewer)
                    visible, private = store._index.lineage_access(source['id'], self.viewer)
                    allowed, _ = store._index.context_lineage(source['id'], self.viewer, 'network', None)
                    if (not visible or not allowed or entry is None or entry.stale
                            or sha256(canonical(entry.to_dict())) != source['version']):
                        self.block('source_changed')
                    from opal.knowledge.scientific_premises import premise_state
                    changed = bool(premise_state(store).qualification(source['id'], self.viewer))
                    if changed != source.get('premise_changed', False):
                        self.block('source_changed')
                    if private:
                        self.state['scope'] = 'private'
            if source['kind'] == 'file':
                scope = dataset_scope(self.ctx, self.viewer, source['id'], config)
                if scope is None or config.datasets[source['id']].get('file') != source['path']:
                    self.block('permission_changed')
                if scope == 'private':
                    self.state['scope'] = 'private'
        self.save()

    def read(self, identity, channel):
        store = self.ctx.store
        with store.locked():
            entry = store.get_visible_entry(identity, self.viewer)
            allowed, _ = store._index.context_lineage(identity, self.viewer, 'network', None)
            if entry is None or entry.stale or not allowed:
                self.block('permission_changed')
            _, private = store._index.lineage_access(identity, self.viewer)
            from opal.knowledge.scientific_premises import premise_state
            changed = bool(premise_state(store).qualification(identity, self.viewer))
            self.capture('record', identity, sha256(canonical(entry.to_dict())),
                         'private' if private else entry.share_scope, channel, premise_changed=changed)
            if changed and self.state.get('release_capture') is not None:
                # A new local warning is additional scientific context beyond the approved input bytes.
                self.state['release_capture']['unknown'] = True
            from opal.knowledge.knowledge_store import current_plan, revised_text
            wording = revised_text(entry.entry_type, entry.metadata) or entry.content
            item = dict(id=identity, type=entry.entry_type, text=wording[:8000],
                        plan=current_plan(entry.entry_type, entry.metadata), author=entry.source_user,
                        pending_review=bool(entry.metadata.get('pending_review')))
            if changed:
                item['basis_changed'] = True
                item['guidance'] = 'Reconsider this conclusion against the current source before relying on it.'
            if entry.entry_type == 'decision':
                item['text'] = entry.metadata.get('effective_text', wording)
                for key in ('condition', 'audience', 'rationale', 'limitations', 'decision_state'):
                    item[key] = entry.metadata.get(key)
                if entry.source_user == 'remote_import':
                    from opal.distributed.current_guidance import current_guidance
                    match = next((row for row in current_guidance(store, self.viewer) if row['id'] == identity), None)
                    if match:
                        item.update(match, guidance=True)
                    else:
                        item['guidance'] = False
            return item

    def read_file(self, grant):
        config = current_config(self.ctx, self.viewer)
        dataset = config.datasets.get(grant['id'], {})
        if (dataset_scope(self.ctx, self.viewer, grant['id'], config) != grant.get('scope')
                or dataset.get('file') != grant['relative_path']):
            self.block('permission_changed')
        relative = Path(grant['relative_path'])
        if relative.is_absolute() or not relative.parts or '..' in relative.parts:
            self.block('input_missing')
        # Descend via directory descriptors. Concurrent replacement cannot redirect a read.
        try:
            with ExitStack() as files:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                directory = os.open(self.ctx.data_dir, flags)
                files.callback(os.close, directory)
                for part in relative.parts[:-1]:
                    directory = os.open(part, flags, dir_fd=directory)
                    files.callback(os.close, directory)
                descriptor = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                stream = files.enter_context(os.fdopen(descriptor, 'rb'))
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    self.block('input_missing')
                data = stream.read(32 * 1024 * 1024 + 1)
                if len(data) > 32 * 1024 * 1024:
                    self.block('input_limit')
        except OSError:
            self.block('input_missing')
        digest = sha256(data)
        if digest != grant['sha256']:
            self.block('input_changed')
        self.capture('file', grant['id'], digest, grant.get('scope'), 'tool', path=grant['relative_path'])
        return data

    def verify_capture(self):
        try:
            state = json.loads((self.directory / 'basis.json').read_bytes())
            if state != self.state or not state.get('exposures'):
                self.block('capture_missing')
            for _ in receipt_bytes(self.directory, state):
                pass
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            self.block('capture_missing')

    def publish(self, report, notebook):
        store = self.ctx.store
        with store.locked():
            self.verify_capture()
            self.check_current_access()
            sources = self.state['sources']
            opened = {item['id'] for item in sources if item['kind'] == 'record'}
            if set(report['cites']) - opened:
                self.block('invalid_citation')
            if not any(item['channel'] == 'calculated' for item in sources):
                self.block('calculation_missing')
            from opal.optimization.browser_calculation_report import check_report
            try:
                report_binding = check_report(report, notebook, sources)
            except ValueError:
                self.block('calculation_unverified')
            data = canonical(notebook)
            atomic_write(self.directory / 'notebook.ipynb', data)
            operation = 'browser-result:' + self.task_id
            record_id = store.publication_entry_id(operation, 'finding', source_user=self.viewer)
            self.state.update(status='prepared', finding=record_id, notebook_hash=sha256(data))
            self.save()
            # The registry exists first. Its capability is inert until the finding exists.
            manifest = dict(directory=self.directory.name, finding=record_id, digest=sha256(data))
            link = vault(self.ctx) / (record_id + '.json')
            if store.staged_browser_finding(self.task_id, self.viewer) is not None:
                self.block('output_already_published')
            atomic_write(link, canonical(manifest))
            input_ids = sorted({item['id'] for item in sources if item['kind'] == 'file'})
            calculations = [item['calculation'] for item in sources if item.get('calculation')]
            browser_files = [dict(id=item['id'], path=item['path'], sha256=item['version'], computed=any(
                row['input_id'] == item['id'] for row in calculations))
                for item in sources if item['kind'] == 'file' and item['channel'] == 'tool']
            metadata = dict(browser_report=report_binding, browser_files=browser_files, browser_calculations=calculations,
                            browser_exposure_ids=sorted(opened), browser_input_ids=input_ids, producer='investigator',
                            system_generated=True, requested_by=self.viewer, requester=self.viewer,
                            pending_review=True, task_id=self.task_id, source_task_id=self.task_id, browser_result=True,
                            artifacts=[dict(id='notebook', label='Executed tool notebook',
                                            media_type='application/x-ipynb+json')])
            try:
                task = store.get_entry(self.task_id)
            except KeyError:
                task = None
            metadata['browser_standalone'] = task is None or 'investigation_status' not in task.metadata
            # Freeze the ledger before appending anything to the knowledge log.
            # Queued results become discoverable at the task's atomic completion update.
            if 'release_capture' in self.state:
                self.state['release_capture']['complete'] = True
            self.state.update(status='published')
            self.save()
            metadata['browser_basis_sha256'] = sha256(canonical(self.state))
            [result] = store.publish(operation, [dict(output_id='finding', entry_type='finding',
                         content=report['content'], derived_from=report['cites'], metadata=metadata)],
                         source_user=self.viewer, share_scope=self.state['scope'])
            return result
