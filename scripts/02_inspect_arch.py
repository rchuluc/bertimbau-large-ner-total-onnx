"""Passo 2 — inspecionar arquitetura: CRF? id2label?"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from _common import MODEL_ID, RAW_DIR, RESULTS_DIR


def main() -> int:
    from transformers import AutoConfig, AutoModelForTokenClassification

    src = str(RAW_DIR if RAW_DIR.exists() else MODEL_ID)
    config = AutoConfig.from_pretrained(src)
    architectures = list(getattr(config, "architectures", []) or [])
    id2label = dict(getattr(config, "id2label", {}) or {})

    model = AutoModelForTokenClassification.from_pretrained(src)
    cls_name = type(model).__name__

    has_crf_attr = hasattr(model, "crf")
    crf_in_arch = any("crf" in a.lower() for a in architectures)

    report = {
        "model_id": MODEL_ID,
        "architectures": architectures,
        "model_class": cls_name,
        "has_crf_attr": has_crf_attr,
        "crf_in_arch_name": crf_in_arch,
        "id2label": id2label,
        "num_labels": len(id2label),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    out = Path(RESULTS_DIR) / "02_inspect_arch.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[02] relatório: {out}")

    if has_crf_attr or crf_in_arch:
        print("[02] AVISO: CRF detectado — exportar só encoder e fazer argmax no JS")
        return 1  # warning, não bloqueia
    return 0


if __name__ == "__main__":
    sys.exit(main())
