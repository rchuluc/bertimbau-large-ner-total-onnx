"""Passo 1 — baixar repo do HF e verificar tokenizer fast.

- usa `hf download` (CLI) se disponível, senão fallback `huggingface_hub`
- olha se existe `tokenizer.json` (fast). Se não, materializa via `save_pretrained`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from _common import FIXED_DIR, MODEL_ID, RAW_DIR, RESULTS_DIR


def hf_download() -> None:
    cmd = [
        "hf",
        "download",
        MODEL_ID,
        "--local-dir",
        str(RAW_DIR),
    ]
    print(f"[01] $ {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        return
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"[01] hf cli falhou ({exc}); fallback huggingface_hub")

    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=MODEL_ID, local_dir=str(RAW_DIR))


def has_fast_tokenizer(d: Path) -> bool:
    return (d / "tokenizer.json").exists()


def materialize_fast(src: Path, dst: Path) -> None:
    """Regenera tokenizer.json via AutoTokenizer.save_pretrained."""
    from transformers import AutoTokenizer

    print(f"[01] regenerando fast tokenizer em {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(src) if src.exists() else MODEL_ID)
    tok.save_pretrained(str(dst))


def main() -> int:
    if not RAW_DIR.exists() or not any(RAW_DIR.iterdir()):
        hf_download()

    files = sorted(p.name for p in RAW_DIR.iterdir() if p.is_file())
    print(f"[01] arquivos baixados ({len(files)}):")
    for f in files:
        print(f"      {f}")

    fast_ok = has_fast_tokenizer(RAW_DIR)
    print(f"[01] tokenizer.json presente? {fast_ok}")

    if not fast_ok:
        materialize_fast(RAW_DIR, FIXED_DIR)
        fast_ok = has_fast_tokenizer(FIXED_DIR)
        print(f"[01] após save_pretrained: tokenizer.json presente? {fast_ok}")

    report = {
        "model_id": MODEL_ID,
        "raw_dir": str(RAW_DIR),
        "files": files,
        "fast_tokenizer_native": (RAW_DIR / "tokenizer.json").exists(),
        "fast_tokenizer_after_fix": (FIXED_DIR / "tokenizer.json").exists(),
        "fixed_dir": str(FIXED_DIR) if FIXED_DIR.exists() else None,
    }
    out = RESULTS_DIR / "01_download_and_inspect.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[01] relatório: {out}")
    return 0 if (report["fast_tokenizer_native"] or report["fast_tokenizer_after_fix"]) else 2


if __name__ == "__main__":
    sys.exit(main())
