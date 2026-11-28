"""Build <25 MB single-file ZIP and self-contained website bundles for J.A.R.V.I.S."""

from __future__ import annotations

import base64
from pathlib import Path
import shutil
import sys
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = PROJECT_ROOT / "dist"
DOCS_INDEX = PROJECT_ROOT / "docs" / "index.html"
PACKAGE_NAME = "J.A.R.V.I.S-v3.0.zip"
WEBSITE_DIR_NAME = "JARVIS-Website"
SINGLE_HTML_NAME = "J.A.R.V.I.S-Website.html"
MAX_LIMIT_BYTES = 25 * 1000 * 1000  # 25 MB strict cap

GITHUB_ZIP_HREF = "https://github.com/kshitijmaurya209-cloud/J.A.R.V.I.S/archive/refs/heads/main.zip"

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


def build_website_bundles(zip_path: Path, dist_dir: Path = DIST_DIR) -> tuple[Path, Path]:
    """Generate both a multi-file static website folder and a single-HTML self-contained site (<25 MB)."""
    template_html = DOCS_INDEX.read_text(encoding="utf-8")

    # 1. Static Website Folder (index.html + local J.A.R.V.I.S-v3.0.zip)
    site_dir = dist_dir / WEBSITE_DIR_NAME
    if site_dir.exists():
        shutil.rmtree(site_dir)
    site_dir.mkdir(parents=True, exist_ok=True)

    zip_copy = site_dir / PACKAGE_NAME
    shutil.copy2(zip_path, zip_copy)

    mb_str = f"{zip_copy.stat().st_size / 1_000_000:.2f}"
    folder_html = template_html.replace(
        f'href="{GITHUB_ZIP_HREF}"',
        f'href="./{PACKAGE_NAME}" download="{PACKAGE_NAME}"',
    ).replace("~6 MB", f"{mb_str} MB")
    (site_dir / "index.html").write_text(folder_html, encoding="utf-8")

    # 2. Single-File Self-Contained HTML Website (embeds ZIP via Blob download, < 25 MB total)
    zip_bytes = zip_path.read_bytes()
    b64_payload = base64.b64encode(zip_bytes).decode("ascii")

    download_script = (
        "<script>\n"
        f'const JARVIS_ZIP_B64 = "{b64_payload}";\n'
        "function downloadSingleFileJarvis(ev) {\n"
        "  if (ev) ev.preventDefault();\n"
        "  const bin = atob(JARVIS_ZIP_B64);\n"
        "  const bytes = new Uint8Array(bin.length);\n"
        "  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);\n"
        '  const blob = new Blob([bytes], { type: "application/zip" });\n'
        "  const url = URL.createObjectURL(blob);\n"
        "  const a = document.createElement('a');\n"
        "  a.href = url;\n"
        f'  a.download = "{PACKAGE_NAME}";\n'
        "  document.body.appendChild(a);\n"
        "  a.click();\n"
        "  a.remove();\n"
        "  setTimeout(() => URL.revokeObjectURL(url), 5000);\n"
        "  return false;\n"
        "}\n"
        "</script>\n</body>"
    )

    single_html = template_html.replace(
        f'href="{GITHUB_ZIP_HREF}"',
        'href="#" onclick="return downloadSingleFileJarvis(event);"',
    ).replace(
        "~6 MB",
        f"{mb_str} MB",
    ).replace("</body>", download_script)

    single_html_path = dist_dir / SINGLE_HTML_NAME
    single_html_path.write_text(single_html, encoding="utf-8")

    single_size = single_html_path.stat().st_size
    if single_size > MAX_LIMIT_BYTES:
        raise RuntimeError(
            f"Single-file website {single_html_path} is {single_size / 1_000_000:.2f} MB, exceeding 25 MB limit!"
        )
    return site_dir, single_html_path


if __name__ == "__main__":
    pkg_path, nbytes = build_package()
    site_dir, single_html = build_website_bundles(pkg_path)
    s_bytes = single_html.stat().st_size
    print(f"Built ZIP: {pkg_path} ({nbytes:,} bytes | {nbytes / 1_000_000:.2f} MB)")
    print(f"Built Website Folder: {site_dir}")
    print(
        f"Built Single-File Website: {single_html} "
        f"({s_bytes:,} bytes | {s_bytes / (1024 * 1024):.2f} MiB | {s_bytes / 1_000_000:.2f} MB)"
    )
    sys.exit(0)
