"""Passo 4 — gerar gabarito de referência (Python, fp32, sem ONNX)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from _common import FIXTURES, MODEL_ID, RAW_DIR, RESULTS_DIR


def main() -> int:
    from transformers import pipeline

    src = str(RAW_DIR if RAW_DIR.exists() else MODEL_ID)
    print(f"[04] carregando pipeline NER ({src})")
    pipe = pipeline(
        "ner",
        model=src,
        aggregation_strategy="simple",
    )

    frases = json.loads(Path(FIXTURES).read_text())
    print(f"[04] inferência sobre {len(frases)} frases-controle")

    gabarito = []
    t0 = time.perf_counter()
    for f in frases:
        ents = pipe(f)
        gabarito.append(
            {
                "text": f,
                "entities": [
                    {
                        "word": e["word"],
                        "entity_group": e["entity_group"],
                        "score": float(e["score"]),
                        "start": int(e["start"]),
                        "end": int(e["end"]),
                    }
                    for e in ents
                ],
            }
        )
    dt = time.perf_counter() - t0
    avg_ms = (dt / len(frases)) * 1000

    out = Path(RESULTS_DIR) / "04_reference_python.json"
    payload = {
        "model_id": MODEL_ID,
        "n_frases": len(frases),
        "total_seconds": dt,
        "avg_ms_per_frase": avg_ms,
        "items": gabarito,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[04] gabarito: {out}  ({avg_ms:.0f} ms/frase)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
