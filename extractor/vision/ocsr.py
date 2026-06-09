"""OCSR client — molecule-image → SMILES via MolDetv2 + MolScribe.

MolScribe pins `torch<2.0` and `timm==0.4.12`, which conflict with the
rest of the project's ML stack (boltz needs torch>=2.2, etc.). We
isolate it in a dedicated venv at `$OCSR_VENV` (default
`/Users/Yvonne/.molscribe-env`) and talk to a long-lived worker via a
newline-delimited JSON pipe. Model weights are paid for once per
pipeline run.

Two entry points:
  - detect_molecules(image_path) → list[(x0,y0,x1,y1), conf]
  - recognize_smiles(crop_path)  → (smiles, confidence)

Safe to call from multiple threads; all IPC is serialized through a
module-level lock.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_VENV = Path(
    os.environ.get("OCSR_VENV", "/Users/Yvonne/.molscribe-env")
)
_WORKER_SCRIPT = Path(__file__).with_name("_ocsr_worker.py")

_proc: subprocess.Popen | None = None
_lock = threading.Lock()


def _ensure_worker() -> subprocess.Popen:
    """Spawn (or respawn) the worker subprocess."""
    global _proc
    if _proc is not None and _proc.poll() is None:
        return _proc

    python = _DEFAULT_VENV / "bin" / "python"
    if not python.exists():
        raise RuntimeError(
            f"OCSR venv python not found at {python}. "
            "Create it with: python3 -m venv /Users/Yvonne/.molscribe-env && "
            "/Users/Yvonne/.molscribe-env/bin/pip install "
            "'torch>=1.11,<2.0' 'timm==0.4.12' molscribe ultralytics huggingface_hub"
        )
    if not _WORKER_SCRIPT.exists():
        raise RuntimeError(f"OCSR worker script missing: {_WORKER_SCRIPT}")

    logger.info("spawning OCSR worker: %s %s", python, _WORKER_SCRIPT)
    _proc = subprocess.Popen(
        [str(python), str(_WORKER_SCRIPT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    return _proc


def _call(cmd: dict) -> dict:
    """Send one command, read one response. Serialized by _lock."""
    with _lock:
        proc = _ensure_worker()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(cmd) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            # Worker died — drain stderr for debugging and respawn next time.
            err = proc.stderr.read() if proc.stderr else ""
            global _proc
            _proc = None
            raise RuntimeError(f"OCSR worker crashed; stderr: {err[:500]}")
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"OCSR worker bad JSON: {line!r}") from e
        if "error" in resp:
            raise RuntimeError(f"OCSR worker error: {resp['error']}")
        return resp


def detect_molecules(
    image_path: Path | str,
    *,
    imgsz: int = 960,
    conf: float = 0.3,
) -> list[dict]:
    """Return list of {"xyxy": [x0,y0,x1,y1], "conf": float} boxes."""
    resp = _call({
        "op": "detect",
        "image": str(image_path),
        "imgsz": imgsz,
        "conf": conf,
    })
    return resp.get("boxes", [])


def recognize_smiles(crop_path: Path | str) -> tuple[str, float]:
    """Return (smiles, confidence) for a cropped molecule image."""
    resp = _call({"op": "recognize", "image": str(crop_path)})
    return resp.get("smiles", ""), float(resp.get("confidence", 0.0) or 0.0)


def recognize_smiles_batch(crop_paths: list[Path] | list[str]) -> list[tuple[str, float]]:
    """Batched recognition — one worker call for many crops."""
    if not crop_paths:
        return []
    resp = _call({
        "op": "recognize_batch",
        "images": [str(p) for p in crop_paths],
    })
    smis = resp.get("smiles", []) or []
    confs = resp.get("confidence", []) or []
    return [(s, float(c or 0.0)) for s, c in zip(smis, confs)]


def detect_and_recognize(
    image_path: Path | str,
    *,
    imgsz: int = 960,
    conf: float = 0.3,
    min_box_area: int = 400,
) -> list[dict]:
    """Detect molecules in `image_path`, crop each box, recognize SMILES.

    Returns a list of {"xyxy": bbox, "conf": detection_conf, "smiles":
    str, "smiles_confidence": float}. Crops are written to a temp dir
    next to the source image so the worker can open them.
    """
    from PIL import Image
    boxes = detect_molecules(image_path, imgsz=imgsz, conf=conf)
    if not boxes:
        return []

    src = Path(image_path)
    img = Image.open(src)
    out: list[dict] = []
    crop_paths: list[Path] = []
    keep: list[dict] = []
    tmp_dir = src.parent / f"_ocsr_crops_{src.stem}"
    tmp_dir.mkdir(exist_ok=True)
    for i, b in enumerate(boxes):
        x0, y0, x1, y1 = b["xyxy"]
        if (x1 - x0) * (y1 - y0) < min_box_area:
            continue
        crop = img.crop((x0, y0, x1, y1))
        p = tmp_dir / f"box_{i:03d}.png"
        crop.save(p)
        crop_paths.append(p)
        keep.append(b)

    recog = recognize_smiles_batch(crop_paths)
    for b, (smi, c) in zip(keep, recog):
        out.append({
            "xyxy": b["xyxy"],
            "conf": b["conf"],
            "smiles": smi,
            "smiles_confidence": c,
        })
    return out


def shutdown() -> None:
    """Terminate the worker. Safe to call at pipeline end."""
    global _proc
    with _lock:
        if _proc is not None and _proc.poll() is None:
            try:
                _proc.stdin.close()  # type: ignore[union-attr]
                _proc.wait(timeout=5)
            except Exception:
                _proc.kill()
        _proc = None
