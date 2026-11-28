"""Build a single-file distributable ZIP package of J.A.R.V.I.S strictly under 25 MB."""

from __future__ import annotations

from pathlib import Path
import sys
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = PROJECT_ROOT / "dist"
PACKAGE_NAME = "J.A.R.V.I.S-v3.0.zip"
MAX_LIMIT_BYTES = 25 * 1000 * 1000  # 25 MB strict decimal & binary safety cap

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".pytest_cache",
    "__pycache__",
    "captures",
    "data",
    "dist",
    "build",
}
EXCLUDED_FILES = {".env"}


def build_package(output_path: Path | None = None) -> tuple[Path, int]:
    """Create a clean compressed single-file ZIP archive excluding secrets and caches."""
    out = output_path or (DIST_DIR / PACKAGE_NAME)
    out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(PROJECT_ROOT)
            if rel.name in EXCLUDED_FILES:
                continue
            if any(part in EXCLUDED_DIRS for part in rel.parts):
                continue
            if rel.suffix == ".pyc":
                continue
            zf.write(path, arcname=str(Path("J.A.R.V.I.S") / rel))

    size_bytes = out.stat().st_size
    if size_bytes > MAX_LIMIT_BYTES:
        raise RuntimeError(
            f"Archive {out} is {size_bytes / 1_000_000:.2f} MB, exceeding 25 MB limit!"
        )
    return out, size_bytes


if __name__ == "__main__":
    pkg_path, nbytes = build_package()
    print(f"Built single-file package: {pkg_path}")
    print(f"Size: {nbytes:,} bytes ({nbytes / (1024 * 1024):.2f} MiB | {nbytes / 1_000_000:.2f} MB) — under 25 MB limit.")
    sys.exit(0)
