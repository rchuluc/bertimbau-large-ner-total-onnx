# bertimbau-large-ner-total-onnx

Reproducible ONNX conversion of [`marquesafonso/bertimbau-large-ner-total`](https://huggingface.co/marquesafonso/bertimbau-large-ner-total) for use with [Transformers.js](https://github.com/huggingface/transformers.js) (v3+) and ONNX Runtime.

- **Published model:** [`rchuluc/bertimbau-large-ner-total-onnx`](https://huggingface.co/rchuluc/bertimbau-large-ner-total-onnx) on the Hugging Face Hub
- **License:** MIT (inherited from upstream)
- **Encoder weights:** unchanged from the original

## What this repo is

This is the **conversion + validation pipeline**, not the model itself. It produces:

- `onnx/model.onnx` (fp32, 414 MB)
- `onnx/model_quantized.onnx` (dynamic int8 QUInt8, 104 MB)
- A regenerated fast `tokenizer.json` (missing from upstream)

…and runs a parity check against the PyTorch reference. The artifacts are published to the [HF Hub repo](https://huggingface.co/rchuluc/bertimbau-large-ner-total-onnx).

## Verified parity

10 PT-BR control sentences (cultural domain), reference = PyTorch fp32 `ner` pipeline:

| dtype | parity | latency (onnxruntime-node, CPU) | size |
|---|---|---|---|
| fp32 | 28/28 (100%) | 8 ms/sentence | 414 MB |
| q8   | 28/28 (100%) | 4 ms/sentence | 104 MB |

Full report: [`results/SUMMARY.md`](results/SUMMARY.md).

## Using the converted model

### Transformers.js (JavaScript/TypeScript)

⚠️ Transformers.js v3's `TokenClassificationPipeline` **does not implement `aggregation_strategy`**. Output is per-subtoken — BIO + WordPiece (`##`) aggregation must be done by the caller. Reference implementation in [`scripts/05_parity_js.mjs`](scripts/05_parity_js.mjs).

```js
import { pipeline } from '@huggingface/transformers';

const ner = await pipeline(
  'token-classification',
  'rchuluc/bertimbau-large-ner-total-onnx',
  { dtype: 'q8' }, // or 'fp32'
);

const tokens = await ner('Lélia Gonzalez influenced Rio de Janeiro.', {
  ignore_labels: ['O'],
});

// Then aggregate B-/I- tags and WordPiece (##) subtokens — see scripts/05_parity_js.mjs
```

### Python (Optimum / ONNX Runtime)

```python
from optimum.onnxruntime import ORTModelForTokenClassification
from transformers import AutoTokenizer, pipeline

model = ORTModelForTokenClassification.from_pretrained(
    "rchuluc/bertimbau-large-ner-total-onnx",
    file_name="onnx/model_quantized.onnx",  # or "onnx/model.onnx"
)
tok = AutoTokenizer.from_pretrained("rchuluc/bertimbau-large-ner-total-onnx")

pipe = pipeline("ner", model=model, tokenizer=tok, aggregation_strategy="simple")
print(pipe("Lélia Gonzalez influenced Rio de Janeiro."))
```

## Reproducing the conversion

### Prerequisites

- Python 3.10–3.12, [`uv`](https://docs.astral.sh/uv/)
- Node 22+, `pnpm`
- [`hf` CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) authenticated (`hf auth login`)

### Steps

```bash
uv sync
pnpm install --ignore-workspace

# 1) download + regenerate fast tokenizer (missing from upstream)
uv run scripts/01_download_and_inspect.py

# 2) inspect architecture — CRF? id2label?
uv run scripts/02_inspect_arch.py

# 3) export fp32 ONNX + dynamic int8 quantization
uv run scripts/03_convert.py

# 4) generate PyTorch reference outputs
uv run scripts/04_reference_python.py

# 5) parity check against the reference
node scripts/05_parity_js.mjs fp32
node scripts/05_parity_js.mjs q8
```

Override the target model via env: `MODEL_ID=other/model uv run scripts/01_...`.

## Technical notes

- **CRF discarded.** The upstream checkpoint contains `crf.transitions/start/end` weights, but the declared architecture is `BertForTokenClassification`. Both the `transformers` `ner` pipeline and the ONNX use direct argmax decoding over the encoder logits — same behavior.
- **Regenerated `tokenizer.json`.** The upstream repo only ships `vocab.txt` + `tokenizer_config.json`. For Transformers.js to load the fast tokenizer, [`scripts/01_download_and_inspect.py`](scripts/01_download_and_inspect.py) materializes `tokenizer.json` via `AutoTokenizer.save_pretrained` before conversion.
- **Quantization.** [`onnxruntime.quantization.quantize_dynamic`](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) with `weight_type=QUInt8`. No static calibration (not required to maintain the observed parity).
- **Opset.** ONNX opset 14.
- **`scripts/convert.py` is gone.** The legacy `transformers.js/scripts/convert.py` referenced in older tutorials was removed in v3. This repo uses [`optimum.exporters.onnx`](https://huggingface.co/docs/optimum/exporters/onnx/overview) directly.

## Classes (HAREM, 10 categories)

`PESSOA`, `ORGANIZACAO`, `LOCAL`, `TEMPO`, `VALOR`, `ABSTRACCAO`, `ACONTECIMENTO`, `COISA`, `OBRA`, `OUTRO`

## Attribution

- **Original model:** [marquesafonso/bertimbau-large-ner-total](https://huggingface.co/marquesafonso/bertimbau-large-ner-total) — trained on HAREM (10 classes) on top of BERTimbau-large.
- **Base model:** [neuralmind-ai/portuguese-bert](https://github.com/neuralmind-ai/portuguese-bert) (BERTimbau).
- **Reference NER evaluation:** [`ner_evaluation`](https://github.com/neuralmind-ai/portuguese-bert/tree/master/ner_evaluation) folder of the BERTimbau repo.

Not affiliated with the original authors. Please cite the original work in any publication.

## Citation

```bibtex
@misc{marquesafonso2023bertimbau-ner-total,
  author = {Marques Afonso},
  title  = {bertimbau-large-ner-total},
  year   = {2023},
  url    = {https://huggingface.co/marquesafonso/bertimbau-large-ner-total}
}

@inproceedings{souza2020bertimbau,
  author    = {F\'abio Souza and Rodrigo Nogueira and Roberto Lotufo},
  title     = {{BERT}imbau: Pretrained {BERT} Models for {B}razilian {P}ortuguese},
  booktitle = {9th Brazilian Conference on Intelligent Systems (BRACIS)},
  year      = {2020}
}
```
