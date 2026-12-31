"""Install each repository-local Python MCP bundle into its own virtual environment.

The installer scans direct children of ``bundles/`` for ``bundle.yaml``,
validates the small version-1 manifest contract, and performs an editable pip
install for each supported bundle. It never executes provider-supplied shell
commands and never reads secret files.

Run with the OPAL environment's Python: ``venv/bin/python bundles/install.py``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


BUNDLES_ROOT = Path(__file__).resolve().parent


def discover_python_packages(
    root: Path = BUNDLES_ROOT,
    bundle_ids: set[str] | None = None,
) -> list[Path]:
    """Return validated package roots for direct Python MCP bundle children."""
    package_roots: list[Path] = []
    for manifest_path in sorted(root.glob("*/bundle.yaml")):
        manifest = yaml.safe_load(manifest_path.read_text()) or {}
        bundle_root = manifest_path.parent.resolve()
        _validate_manifest(manifest, bundle_root, manifest_path)
        if bundle_ids is not None and bundle_root.name not in bundle_ids:
            continue
        runtime = manifest["runtime"]
        if runtime["kind"] != "python-mcp-stdio":
            raise ValueError(
                f"{manifest_path}: unsupported runtime.kind {runtime['kind']!r}"
            )
        package_roots.append(
            _contained_package_root(bundle_root, runtime.get("package"), manifest_path)
        )
    if bundle_ids is not None:
        found_ids = {path.name for path in package_roots}
        missing_ids = bundle_ids - found_ids
        if missing_ids:
            raise ValueError(f"Unknown bundle id(s): {sorted(missing_ids)}")
    return package_roots


def _validate_manifest(manifest: dict, bundle_root: Path, manifest_path: Path) -> None:
    if manifest.get("schema_version") != 1:
        raise ValueError(f"{manifest_path}: schema_version must be 1")
    if manifest.get("id") != bundle_root.name:
        raise ValueError(
            f"{manifest_path}: id must match directory name {bundle_root.name!r}"
        )
    runtime = manifest.get("runtime")
    if not isinstance(runtime, dict) or not runtime.get("kind"):
        raise ValueError(f"{manifest_path}: runtime.kind is required")


def _contained_package_root(
    bundle_root: Path,
    raw_package: object,
    manifest_path: Path,
) -> Path:
    if not isinstance(raw_package, str) or not raw_package.strip():
        raise ValueError(f"{manifest_path}: runtime.package is required")
    package_root = (bundle_root / raw_package).resolve()
    try:
        package_root.relative_to(bundle_root)
    except ValueError:
        raise ValueError(f"{manifest_path}: runtime.package escapes the bundle")
    if not (package_root / "pyproject.toml").is_file():
        raise FileNotFoundError(
            f"{manifest_path}: no pyproject.toml under {package_root}"
        )
    return package_root


def bundle_python(package_root: Path) -> Path:
    """Return the isolated Python path created inside one bundle directory."""
    return package_root / ".venv" / "bin" / "python"


def install_packages(package_roots: list[Path], *, with_test: bool = False) -> None:
    """Create isolated bundle environments and install each package editably."""
    for package_root in package_roots:
        print(f"Installing OPAL bundle: {package_root.name} ({package_root})")
        install_target = str(package_root)
        if with_test:
            install_target = f"{install_target}[test]"
        subprocess.run(
            [sys.executable, "-m", "venv", str(package_root / ".venv")],
            check=True,
        )
        subprocess.run(
            [
                str(bundle_python(package_root)),
                "-m",
                "pip",
                "install",
                "--editable",
                install_target,
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        action="append",
        dest="bundle_ids",
        help="Install only this bundle ID; repeat to select more than one.",
    )
    parser.add_argument(
        "--with-test",
        action="store_true",
        help="Install each selected bundle's test extra.",
    )
    arguments = parser.parse_args()
    selected_ids = set(arguments.bundle_ids) if arguments.bundle_ids else None
    packages = discover_python_packages(bundle_ids=selected_ids)
    if not packages:
        raise SystemExit(f"No bundle manifests found under {BUNDLES_ROOT}")
    install_packages(packages, with_test=arguments.with_test)


if __name__ == "__main__":
    main()
