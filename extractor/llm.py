"""Claude transport — `claude --print` subprocess wrapper.

Stays on the user's Max plan. No ANTHROPIC_API_KEY, no pay-as-you-go
billing. Verified recipe from EXPLORATION.md section 5.

Two entry points:
  - call_text(prompt, schema=None)  -- prose or structured text-only calls
  - call_vision(prompt, image_paths, schema=None)  -- one or more PNGs

Both return:
  - str if schema is None
  - dict (parsed structured_output) if schema is provided

Raises LLMError on non-zero exit, JSON parse failure, or missing
structured_output when a schema was requested.

Transient CLI failures (exit 1 with empty stderr, timeouts, malformed
envelopes) are retried with exponential backoff up to DEFAULT_RETRIES
attempts. Per-row vision calls in MolAgent hit these occasionally on
parallel workloads.

**Result cache**: Every call_text/call_vision result is persisted to
disk, keyed by SHA-256(prompt + schema + sorted image paths). A cache
hit skips the CLI subprocess entirely. Change the prompt or schema →
automatic cache miss → fresh call. Disable with CLAUDE_CACHE_DIR="".
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _resolve_claude_bin() -> str:
    """Absolute path to the `claude` CLI, resolved once at import.

    PATH-independent on purpose: this module runs under nohup / launchd /
    cron / zsh-subshells that do NOT source the login profile, where a
    bare "claude" dies with FileNotFoundError. Order: CLAUDE_BIN env →
    PATH lookup → known install locations.
    """
    env = os.environ.get("CLAUDE_BIN")
    if env and Path(env).is_file() and os.access(env, os.X_OK):
        return env
    found = shutil.which("claude")
    if found:
        return found
    for c in (
        Path.home() / ".local" / "bin" / "claude",
        Path("/usr/local/bin/claude"),
        Path("/opt/homebrew/bin/claude"),
    ):
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return "claude"  # last resort — will FileNotFoundError loudly


CLAUDE_BIN = _resolve_claude_bin()

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-4-7")
DEFAULT_TIMEOUT = 600  # 10 min — vision calls can run long at high DPI
DEFAULT_RETRIES = 3
RETRY_BACKOFF_S = (2, 5, 10)  # one per retry

# Bound the number of concurrent `claude --print` subprocesses. The CLI
# handles ~4 concurrent comfortably; beyond that, calls queue internally
# past the per-call timeout. Peak load in pipeline.py is up to 6
# (MolAgent's 4 row workers + BioAgent + SynAgent), so we gate here
# instead of throttling each agent independently. Override with
# CLAUDE_CLI_MAX_CONCURRENCY=N if the user's plan allows more.
_MAX_CONCURRENCY = int(os.environ.get("CLAUDE_CLI_MAX_CONCURRENCY", "2"))
_cli_semaphore = threading.BoundedSemaphore(_MAX_CONCURRENCY)

# ---------------------------------------------------------------------------
# Result cache — persists raw LLM results to disk so prompt/schema changes
# trigger fresh calls while unchanged calls are instant replays.
# ---------------------------------------------------------------------------

_DEFAULT_CACHE_DIR = (
    Path(d) if (d := os.environ.get("CLAUDE_CACHE_DIR", "")) else
    Path(__file__).resolve().parent / "llm_cache"
)
_CACHE_LOCK = threading.Lock()


def _cache_key(
    prompt: str,
    schema: dict | None,
    image_paths: list[Path] | None,
    model: str | None = None,
) -> str:
    """SHA-256 of (prompt, schema_json, sorted_image_names, model).

    Image paths are reduced to filenames (not full paths) so the cache
    survives work_dir relocation as long as the rendered PNGs have the
    same names (which they do — loader.py names them deterministically
    from stem + page + dpi).

    Model is included so switching a call site between Opus and Sonnet
    doesn't replay the other model's cached answer.
    """
    h = hashlib.sha256()
    h.update(prompt.encode())
    h.update(json.dumps(schema, sort_keys=True).encode() if schema else b"null")
    if image_paths:
        for p in sorted(str(p.name) for p in image_paths):
            h.update(p.encode())
    h.update((model or MODEL).encode())
    return h.hexdigest()


def _cache_get(key: str, cache_dir: Path) -> dict | str | None:
    """Return cached result or None on miss."""
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        logger.debug("cache HIT: %s", key[:12])
        return data.get("result")
    except Exception:
        return None


def _cache_put(key: str, result: dict | str, cache_dir: Path) -> None:
    """Persist result to cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    with _CACHE_LOCK:
        path.write_text(json.dumps({"result": result}, ensure_ascii=False))
    logger.debug("cache PUT: %s", key[:12])


class LLMError(RuntimeError):
    pass


class LLMTimeoutError(LLMError):
    """CLI exceeded its per-call timeout. Not retried — a 10-min timeout
    is almost never transient, and retrying burns 2× more wall time for
    a call that's already shown it doesn't fit the budget."""
    pass


class LLMRateLimitError(LLMError):
    """`claude` exited 1 with empty stderr — the Max-plan usage-limit
    signature. NOT retried: backoff-retrying a usage limit just burns
    ~17s/call across hundreds of pages while the limit is in force. Fail
    fast so the caller (run_batch casualty-abort + watchdog probe-gate)
    can wait for the actual reset and resume."""
    pass


@dataclass
class LLMResult:
    text: str
    structured: dict | None
    duration_ms: int
    cost_usd: float  # informational on Max plan
    cache_read_tokens: int


def _run_cli_once(
    prompt: str,
    *,
    schema: dict | None,
    add_dirs: list[Path],
    cwd: Path | None,
    timeout: int,
    model: str | None = None,
) -> LLMResult:
    cmd = [CLAUDE_BIN, "--print", "--model", model or MODEL]
    for d in add_dirs:
        cmd.extend(["--add-dir", str(d)])
    cmd.extend(["--output-format", "json"])
    if schema is not None:
        cmd.extend(["--json-schema", json.dumps(schema)])
    cmd.append(prompt)

    logger.debug("claude CLI call: add_dirs=%s cwd=%s schema=%s", add_dirs, cwd, bool(schema))
    # Gate on the module-level semaphore so we never exceed
    # _MAX_CONCURRENCY in-flight subprocess calls. Threads past the
    # cap wait here (cheap) instead of inside the CLI's internal queue
    # (where they trip the 600s timeout).
    t_wait = time.monotonic()
    with _cli_semaphore:
        waited = time.monotonic() - t_wait
        if waited > 1.0:
            logger.debug("CLI semaphore wait: %.1fs", waited)
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                cwd=str(cwd) if cwd else None,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise LLMTimeoutError(f"CLI timeout after {timeout}s") from e

    if r.returncode != 0:
        err = r.stderr.strip()[:500]
        if r.returncode == 1 and not err:
            # exit 1 + empty stderr = Max-plan usage limit. Fast-fail,
            # do NOT retry (see LLMRateLimitError).
            raise LLMRateLimitError("CLI exit 1: rate-limited (empty stderr)")
        raise LLMError(f"CLI exit {r.returncode}: {err or '(empty stderr)'}")

    try:
        envelope = json.loads(r.stdout)
    except json.JSONDecodeError as e:
        raise LLMError(f"CLI stdout not JSON: {r.stdout[:500]!r}") from e

    if envelope.get("is_error"):
        raise LLMError(f"CLI reported error: {envelope.get('result', '')[:500]}")

    text = envelope.get("result", "") or ""
    structured = envelope.get("structured_output")
    if schema is not None and structured is None:
        raise LLMError(
            "schema was provided but envelope.structured_output is missing. "
            f"result={text[:500]!r}"
        )

    usage = envelope.get("usage") or {}
    return LLMResult(
        text=text,
        structured=structured,
        duration_ms=int(envelope.get("duration_ms", 0)),
        cost_usd=float(envelope.get("total_cost_usd", 0.0)),
        cache_read_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
    )


def _run_cli(
    prompt: str,
    *,
    schema: dict | None,
    add_dirs: list[Path],
    cwd: Path | None,
    timeout: int,
    retries: int = DEFAULT_RETRIES,
    model: str | None = None,
) -> LLMResult:
    """Run the CLI with exponential backoff on transient failures."""
    last_err: LLMError | None = None
    for attempt in range(retries):
        try:
            return _run_cli_once(
                prompt, schema=schema, add_dirs=add_dirs, cwd=cwd, timeout=timeout,
                model=model,
            )
        except LLMTimeoutError as e:
            logger.warning("CLI timeout after %ds — not retrying", timeout)
            raise
        except LLMRateLimitError:
            logger.warning("CLI rate-limited (exit 1, empty stderr) — fast-fail, not retrying")
            raise
        except LLMError as e:
            last_err = e
            if attempt < retries - 1:
                backoff = RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)]
                logger.warning(
                    "CLI attempt %d/%d failed (%s); retry in %ds",
                    attempt + 1, retries, e, backoff,
                )
                time.sleep(backoff)
    assert last_err is not None
    raise last_err


def call_text(
    prompt: str,
    schema: dict | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    cache: bool = True,
    model: str | None = None,
) -> str | dict:
    """Text-only call. Returns str if no schema, dict if schema provided.

    `model` overrides the module-level MODEL for this one call. Useful
    when a cheaper/faster model (Sonnet/Haiku) is enough for the task.
    """
    cache_dir = _DEFAULT_CACHE_DIR
    if cache and str(cache_dir):
        key = _cache_key(prompt, schema, None, model)
        hit = _cache_get(key, cache_dir)
        if hit is not None:
            return hit

    res = _run_cli(
        prompt, schema=schema, add_dirs=[], cwd=None, timeout=timeout, model=model,
    )
    result = res.structured if schema is not None else res.text

    if cache and str(cache_dir):
        _cache_put(key, result, cache_dir)
    return result


def call_vision(
    prompt: str,
    image_paths: list[Path] | Path,
    schema: dict | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    cache: bool = True,
    model: str | None = None,
) -> str | dict:
    """Vision call. All images must exist. Uses --add-dir for each parent.

    For multi-image calls, the prompt should reference `@filename.png`
    by relative name; we cd into the first image's parent and add-dir
    the rest.

    `model` overrides the module-level MODEL for this one call. Useful
    for high-volume row-SMILES calls where Sonnet is fast enough.
    """
    if isinstance(image_paths, Path):
        image_paths = [image_paths]
    if not image_paths:
        raise ValueError("call_vision requires at least one image")

    for p in image_paths:
        if not p.exists():
            raise FileNotFoundError(p)

    cache_dir = _DEFAULT_CACHE_DIR
    if cache and str(cache_dir):
        key = _cache_key(prompt, schema, image_paths, model)
        hit = _cache_get(key, cache_dir)
        if hit is not None:
            logger.info(
                "vision call [CACHED]: imgs=%d",
                len(image_paths),
            )
            return hit

    # All images in one dir → simple case
    parents = {p.parent.resolve() for p in image_paths}
    cwd = image_paths[0].parent.resolve()

    # Reference images by relative filename in the prompt
    rel_refs = " ".join(f"@{p.name}" for p in image_paths)
    full_prompt = f"{prompt}\n\nImages: {rel_refs}"

    res = _run_cli(
        full_prompt,
        schema=schema,
        add_dirs=list(parents),
        cwd=cwd,
        timeout=timeout,
        model=model,
    )
    logger.info(
        "vision call: %.1fs cache_read=%d imgs=%d",
        res.duration_ms / 1000, res.cache_read_tokens, len(image_paths),
    )
    result = res.structured if schema is not None else res.text

    if cache and str(cache_dir):
        _cache_put(key, result, cache_dir)
    return result
