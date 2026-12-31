"""Prepare private state and an allowlisted static root for local demo servers."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


MAP_ASSETS = ("index.html", "app.mjs", "client.mjs", "demo.mjs", "styles.css", "science.mjs", "study-map.mjs", "study-terrain.mjs", "impact-view.mjs", "impact-forms.mjs")


@contextmanager
def serving_state(root: Path):
    """Hold a nonblocking lock until the process releases the demo state."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    descriptor = os.open(root / "serve.lock", flags, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("This demo state already has a running server.") from error
        yield
    finally:
        os.close(descriptor)

@contextmanager
def staged_map_assets(source: Path):
    """Serve only the browser runtime files, outside the project and state directories."""
    with TemporaryDirectory(prefix="mycelium-map-") as assets:
        dist = Path(assets)
        for name in MAP_ASSETS:
            shutil.copyfile(source / name, dist / name)
        yield dist


def private_directory(path: Path) -> Path:
    """Open or create a directory whose contents are accessible only to its owner."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Expected an independent owner-only directory at {path}")
    mode = path.stat()
    if mode.st_uid != os.getuid() or mode.st_mode & 0o077:
        raise ValueError(f"Expected an owner-only directory at {path}")
    return path.resolve()
