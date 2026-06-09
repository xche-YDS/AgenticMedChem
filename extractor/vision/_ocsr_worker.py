"""OCSR worker — runs inside the dedicated MolScribe/MolDetv2 venv.

Reads one JSON command per line from stdin, writes one JSON line per
response to stdout. Keeps MolDetv2 and MolScribe loaded across calls
so startup cost is paid once per pipeline run, not per molecule.

Commands:
  {"op":"ping"}                                  → {"ok": true}
  {"op":"detect","image":"/abs/path.png"}        → {"boxes":[{"xyxy":[x,y,x,y],"conf":0.9}]}
  {"op":"recognize","image":"/abs/path.png"}     → {"smiles":"CCO","confidence":0.95}
  {"op":"recognize_batch","images":[...]}        → {"smiles":[...],"confidence":[...]}

Errors returned as {"error": "..."}.
"""
from __future__ import annotations

import contextlib
import json
import sys
import traceback
from pathlib import Path

_DETECTOR = None
_RECOGNIZER = None


def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        # Ultralytics + MolScribe both print startup chatter to stdout.
        # stdout is our JSON channel — redirect any library noise to
        # stderr so the parent only ever reads JSON lines.
        with contextlib.redirect_stdout(sys.stderr):
            from ultralytics import YOLO
            from huggingface_hub import hf_hub_download
            ckpt = hf_hub_download(
                repo_id="UniParser/MolDetv2",
                filename="moldet_v2_yolo11n_960_doc.pt",
            )
            _DETECTOR = YOLO(ckpt)
    return _DETECTOR


def _get_recognizer():
    global _RECOGNIZER
    if _RECOGNIZER is None:
        with contextlib.redirect_stdout(sys.stderr):
            from molscribe import MolScribe
            from huggingface_hub import hf_hub_download
            ckpt = hf_hub_download(
                repo_id="yujieq/MolScribe",
                filename="swin_base_char_aux_1m.pth",
            )
            _RECOGNIZER = MolScribe(ckpt, device=None)
    return _RECOGNIZER


def _detect(image_path: str, imgsz: int = 960, conf: float = 0.3) -> dict:
    det = _get_detector()
    with contextlib.redirect_stdout(sys.stderr):
        results = det.predict(image_path, imgsz=imgsz, conf=conf, verbose=False)
    boxes = []
    for r in results:
        for b in r.boxes:
            xyxy = [float(x) for x in b.xyxy[0].tolist()]
            boxes.append({"xyxy": xyxy, "conf": float(b.conf[0])})
    return {"boxes": boxes}


def _recognize(image_path: str) -> dict:
    rec = _get_recognizer()
    with contextlib.redirect_stdout(sys.stderr):
        out = rec.predict_image_file(image_path, return_confidence=True)
    return {
        "smiles": out.get("smiles", ""),
        "confidence": float(out.get("confidence", 0.0) or 0.0),
    }


def _recognize_batch(image_paths: list[str]) -> dict:
    rec = _get_recognizer()
    with contextlib.redirect_stdout(sys.stderr):
        outs = rec.predict_image_files(image_paths, return_confidence=True)
    return {
        "smiles": [o.get("smiles", "") for o in outs],
        "confidence": [float(o.get("confidence", 0.0) or 0.0) for o in outs],
    }


def _handle(cmd: dict) -> dict:
    op = cmd.get("op")
    if op == "ping":
        return {"ok": True}
    if op == "detect":
        return _detect(cmd["image"], cmd.get("imgsz", 960), cmd.get("conf", 0.3))
    if op == "recognize":
        return _recognize(cmd["image"])
    if op == "recognize_batch":
        return _recognize_batch(cmd["images"])
    return {"error": f"unknown op: {op}"}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
            resp = _handle(cmd)
        except Exception as e:
            resp = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
