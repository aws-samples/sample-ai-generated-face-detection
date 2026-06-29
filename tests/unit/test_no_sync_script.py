"""Repo-hygiene assertions for the server-side-web-auth feature.

These tests are the safety net for the documented "no manual sync
step" promise (Req 9.1-9.6). They fail when:

- ``scripts/sync_web_password.sh`` reappears at the repo root.
- The string ``sync_web_password`` shows up in ``docs/``, ``README.md``,
  ``scripts/``, or ``infrastructure/`` (i.e. anywhere a future
  operator might find it and run it).
- ``infrastructure/edge/basic_auth.py`` or ``web/login.js`` regrows the
  ``"REDACTED"`` placeholder.

Spec docs under ``.kiro/specs/`` legitimately reference both names as
historical context, so they are excluded from the hygiene check.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sync_script_is_deleted() -> None:
    """Req 9.1: ``scripts/sync_web_password.sh`` does not exist."""
    target = REPO_ROOT / "scripts" / "sync_web_password.sh"
    assert not target.exists(), f"{target} re-appeared; this script must stay deleted"


def _walk_text_files(root: Path):
    """Yield every text-ish file under ``root`` (best-effort).

    Skips ``cdk.out`` build-artifact directories — those contain
    snapshots of bundled Lambda code from prior ``cdk synth`` runs and
    are not part of the source the operator can see.
    """
    text_extensions = {
        ".md", ".txt", ".sh", ".py", ".yaml", ".yml", ".json",
        ".toml", ".ini", ".js", ".html", ".css",
    }
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in text_extensions:
            continue
        if "cdk.out" in path.parts:
            continue
        try:
            yield path, path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue


def test_no_sync_web_password_reference_in_user_facing_files() -> None:
    """Req 9.2: docs, README, scripts, infrastructure contain no reference.

    ``docs/STATUS.md`` is allowed to mention ``sync_web_password.sh`` as
    historical context in the rollout changelog — the file documents
    the system's deployment history, including this script's removal.
    """
    roots = (
        REPO_ROOT / "docs",
        REPO_ROOT / "scripts",
        REPO_ROOT / "infrastructure",
    )
    allowed = {
        REPO_ROOT / "docs" / "STATUS.md",
        # The pitch deck legitimately references the removed script as
        # historical context in the slide-12 speaker notes.
        REPO_ROOT / "scripts" / "build_pitch_deck.py",
    }
    offenders: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path, text in _walk_text_files(root):
            if path in allowed:
                continue
            if "sync_web_password" in text:
                offenders.append(str(path.relative_to(REPO_ROOT)))

    readme = REPO_ROOT / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        if "sync_web_password" in text:
            offenders.append("README.md")

    assert not offenders, (
        "sync_web_password reference still present in:\n  "
        + "\n  ".join(offenders)
    )


def test_no_redacted_placeholder_in_basic_auth() -> None:
    """Req 9.4: edge function source has no "REDACTED" placeholder."""
    text = (REPO_ROOT / "infrastructure" / "edge" / "basic_auth.py").read_text(
        encoding="utf-8"
    )
    assert "REDACTED" not in text


def test_no_redacted_placeholder_in_login_js() -> None:
    """Req 9.4: login page has no "REDACTED" placeholder."""
    text = (REPO_ROOT / "web" / "login.js").read_text(encoding="utf-8")
    assert "REDACTED" not in text
