# Spike — Resultado

**Modelo:** `marquesafonso/bertimbau-large-ner-total` (334M, 10 classes HAREM)
**Host:** macOS, CPU/MPS (Python referência em MPS, JS em onnxruntime-node CPU)

## Achados

| Passo | Resultado |
|---|---|
| 01 — tokenizer fast | `tokenizer.json` ausente no repo → regenerado via `AutoTokenizer.save_pretrained` |
| 02 — arquitetura | `BertForTokenClassification`. Checkpoint tem pesos CRF, mas arch declarada descarta (alinhado com uso do model card) |
| 03 — export ONNX | optimum.exporters.onnx → `model.onnx` (414 MB) + `quantize_dynamic` QUInt8 → `model_quantized.onnx` (104 MB) |
| 04 — gabarito Python | 10 frases, 28 entidades, 281 ms/frase (MPS) |
| 05 — paridade JS fp32 | **28/28 (100%)** — 8 ms/frase |
| 05 — paridade JS q8 | **28/28 (100%)** — 4 ms/frase |

## Decisão (tabela A.3)

> Paridade q8 ≥ 92% E fp32 ≥ 95% → usa q8.

Ambos em 100%. **Vencedor: q8** (104 MB, 4 ms/frase). Diferença de tamanho ~4× contra fp32 sem perda mensurável no fixture.

## Riscos confirmados / mitigações

- Tokenizer fast ausente: previsto (A.2 passo 1), regenerado sem fricção.
- CRF weights no checkpoint: presentes, mas `BertForTokenClassification` os descarta — decode argmax-only no JS confere com Python (também argmax na pipeline `ner`).
- Sem `aggregation_strategy` no Transformers.js v3 (`TokenClassificationPipeline` só suporta `ignore_labels`). Agregação BIO + WordPiece (`##`) implementada manualmente em `05_parity_js.mjs::aggregateBIO`. Spans `start`/`end` não vêm do pipeline JS (TODO no upstream) — comparação ficou em `word + entity_group`.

## Artefato publicado

Modelo convertido em [`rchuluc/bertimbau-large-ner-total-onnx`](https://huggingface.co/rchuluc/bertimbau-large-ner-total-onnx) (HF Hub, MIT).
