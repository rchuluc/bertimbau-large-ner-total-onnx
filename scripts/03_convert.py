"""Passo 3 — converter HF → ONNX (fp32 + q8) no layout do Transformers.js v3.

Substitui o `scripts/convert.py` legado do Transformers.js (removido na v3).
Usa optimum.exporters.onnx para fp32 e onnxruntime.quantization para int8.

Layout final em ./models/<MODEL_ID>/:
    config.json
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
    onnx/model.onnx              (fp32)
    onnx/model_quantized.onnx    (int8 dynamic)
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

from _common import FIXED_DIR, MODEL_ID, MODELS_DIR, RAW_DIR, RESULTS_DIR

OUT_DIR = MODELS_DIR / MODEL_ID
ONNX_DIR = OUT_DIR / "onnx"


def export_fp32(src: Path, onnx_dir: Path) -> Path:
    from optimum.exporters.onnx import main_export

    onnx_dir.mkdir(parents=True, exist_ok=True)
    print(f"[03] exportando fp32 de {src} → {onnx_dir}")
    main_export(
        model_name_or_path=str(src),
        output=str(onnx_dir),
        task="token-classification",
        opset=14,
        framework="pt",
        do_validation=True,
        no_post_process=True,
    )
    onnx_file = onnx_dir / "model.onnx"
    if not onnx_file.exists():
        # optimum may emit "encoder_model.onnx" or similar; normalize
        candidates = sorted(onnx_dir.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"nenhum .onnx em {onnx_dir}")
        candidates[0].rename(onnx_file)
    return onnx_file


def quantize_q8(fp32: Path, q8: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    print(f"[03] quantizando dynamic int8: {fp32.name} → {q8.name}")
    quantize_dynamic(
        model_input=str(fp32),
        model_output=str(q8),
        weight_type=QuantType.QUInt8,
    )
    return q8


def copy_tokenizer_and_config(out_dir: Path) -> None:
    """Garante tokenizer.json + config.json na raiz do out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # tokenizer.json vem do FIXED_DIR (regenerado no passo 1) se faltar no RAW
    tok_src = FIXED_DIR if (FIXED_DIR / "tokenizer.json").exists() else RAW_DIR
    config_src = RAW_DIR if (RAW_DIR / "config.json").exists() else FIXED_DIR

    for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]:
        s = tok_src / fname
        if s.exists():
            shutil.copy2(s, out_dir / fname)
            print(f"[03] copiado {fname}")
    s = config_src / "config.json"
    if s.exists():
        shutil.copy2(s, out_dir / "config.json")
        print("[03] copiado config.json")


def main() -> int:
    if not RAW_DIR.exists():
        print(f"[03] RAW_DIR ausente: {RAW_DIR}. Rode 01 primeiro.")
        return 2

    t0 = time.perf_counter()
    fp32 = export_fp32(RAW_DIR, ONNX_DIR)
    t_fp32 = time.perf_counter() - t0

    q8 = ONNX_DIR / "model_quantized.onnx"
    t1 = time.perf_counter()
    quantize_q8(fp32, q8)
    t_q8 = time.perf_counter() - t1

    copy_tokenizer_and_config(OUT_DIR)

    report = {
        "model_id": MODEL_ID,
        "out_dir": str(OUT_DIR),
        "fp32_path": str(fp32),
        "fp32_bytes": fp32.stat().st_size,
        "q8_path": str(q8),
        "q8_bytes": q8.stat().st_size,
        "export_seconds": t_fp32,
        "quantize_seconds": t_q8,
    }
    Path(RESULTS_DIR / "03_convert.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
