// Passo 5 — paridade Transformers.js vs gabarito Python.
//
// Uso: node scripts/05_parity_js.mjs [fp32|q8]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { env, pipeline } from '@huggingface/transformers';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SPIKE_DIR = path.resolve(__dirname, '..');

const DTYPE = (process.argv[2] || 'fp32').toLowerCase();
if (!['fp32', 'q8'].includes(DTYPE)) {
  console.error(`uso: node 05_parity_js.mjs [fp32|q8]`);
  process.exit(64);
}

const MODEL_ID = process.env.MODEL_ID || 'marquesafonso/bertimbau-large-ner-total';
const GABARITO = path.join(SPIKE_DIR, 'results', '04_reference_python.json');
const OUT = path.join(SPIKE_DIR, 'results', `05_parity_${DTYPE}.json`);

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = path.join(SPIKE_DIR, 'models');

if (!fs.existsSync(GABARITO)) {
  console.error(`gabarito não encontrado: ${GABARITO}. Rode 04 primeiro.`);
  process.exit(2);
}

const gabarito = JSON.parse(fs.readFileSync(GABARITO, 'utf8'));

console.log(`[05] carregando ${MODEL_ID} (dtype=${DTYPE})`);
const ner = await pipeline('token-classification', MODEL_ID, { dtype: DTYPE });

const norm = (s) => s.replace(/\s+/g, '').toLowerCase();

// Manual aggregation: transformers.js v3 não suporta aggregation_strategy.
// Junta WordPiece (##sub) e B-X / I-X consecutivos em uma entidade única.
function aggregateBIO(tokens) {
  const out = [];
  let cur = null;

  const flush = () => {
    if (!cur) return;
    cur.score = cur.scores.reduce((a, b) => a + b, 0) / cur.scores.length;
    delete cur.scores;
    out.push(cur);
    cur = null;
  };

  for (const t of tokens || []) {
    const rawEntity = String(t.entity ?? t.entity_group ?? '');
    if (!rawEntity || rawEntity === 'O') {
      flush();
      continue;
    }
    const bio = rawEntity[0]; // 'B' | 'I'
    const type = rawEntity.replace(/^[BI]-/, '');
    const piece = String(t.word ?? '');
    const isContinuation = piece.startsWith('##');
    const clean = isContinuation ? piece.slice(2) : piece;

    if (bio === 'B' || !cur || cur.entity_group !== type) {
      flush();
      cur = { word: clean, entity_group: type, scores: [Number(t.score ?? 0)] };
    } else {
      // I-<same> ou continuation: anexa
      cur.word += isContinuation ? clean : ' ' + clean;
      cur.scores.push(Number(t.score ?? 0));
    }
  }
  flush();
  return out;
}

const ents = (arr) =>
  (arr || [])
    .filter((e) => e && (e.word ?? e.text))
    .map((e) => ({
      word: String(e.word ?? e.text ?? '').trim(),
      entity_group: String(e.entity_group ?? e.entity ?? '').replace(/^[BI]-/, ''),
      score: Number(e.score ?? 0),
    }));

const report = {
  model_id: MODEL_ID,
  dtype: DTYPE,
  n_frases: gabarito.items.length,
  per_item: [],
  total_expected: 0,
  total_matched: 0,
  misses: [],
  total_seconds: 0,
};

const t0 = performance.now();
for (const item of gabarito.items) {
  const expected = ents(item.entities);
  const rawTokens = await ner(item.text, { ignore_labels: ['O'] });
  const got = ents(aggregateBIO(rawTokens));

  let matched = 0;
  for (const e of expected) {
    const hit = got.find(
      (o) => norm(o.word) === norm(e.word) && o.entity_group === e.entity_group,
    );
    if (hit) matched++;
    else report.misses.push({ text: item.text.slice(0, 60), expected: e, got });
  }

  report.per_item.push({
    text: item.text,
    expected_count: expected.length,
    got_count: got.length,
    matched,
    got,
  });
  report.total_expected += expected.length;
  report.total_matched += matched;
}
report.total_seconds = (performance.now() - t0) / 1000;
report.avg_ms_per_frase = (report.total_seconds * 1000) / report.n_frases;
report.parity_pct = report.total_expected
  ? (100 * report.total_matched) / report.total_expected
  : 0;

fs.writeFileSync(OUT, JSON.stringify(report, null, 2));
console.log(
  `[05] paridade ${DTYPE}: ${report.total_matched}/${report.total_expected} ` +
    `(${report.parity_pct.toFixed(1)}%) — ${report.avg_ms_per_frase.toFixed(0)} ms/frase`,
);
console.log(`[05] relatório: ${OUT}`);

const gate = report.parity_pct >= 90 && report.avg_ms_per_frase < 200;
process.exit(gate ? 0 : 1);
