# KG test fixtures

Small original inputs with hand-computed expectations. All text is synthetic and written for KGLab.
Nothing here comes from an external dataset or from the output of a model or a KGLab component.
`tests/test_fixture_oracle.py` checks these files using only standard Python and pytest.

## Conventions

- `start` and `end` are half-open Python string offsets into the original document `text`. They are
  not byte or UTF-16 offsets. A test-only `text` field repeats the slice for readability.
- A document row has `id, text, source, language`.
- `key` names the reference entity. It is a label, so never pass it to a pipeline as input or metadata.
  `external_id` is input and appears only where a source supplies one.
- A fact is a directed `[subject key, predicate, object key]` triple. Facts are unique.
- `expected` values were counted by hand. Do not regenerate them from the code under test.

## Packaged tiny dataset

These two files live in `kglab/data/fixtures/`.

- `tiny.json` holds `documents` (A, B) and `more_documents` (C, D).
- `tiny_labels.json` covers A and B only. Its `mentions` rows have exactly `doc_id, start, end, type, key`.

| Input | Documents | Chunks | Mentions | Entities | Facts | Fact evidence |
|---|---|---|---|---|---|---|
| A, B | 2 | 2 | 4 | 3 | 2 | 2 |
| A, B, D | 3 | 3 | 6 | 3 | 2 | 3 |

A and B give seven nodes: two documents, two chunks and three entities. C contains a negated claim and
adds no positive fact. C has no labels, so its mention and entity counts are left unspecified.

## `cases.json`

Each case has `documents, mentions, facts, evidence, expected`. `evidence_spans` counts distinct source
spans. `same_entity_pairs` counts unordered pairs of mentions that share a key.

| Case | Documents | Mentions | Entities | Facts | Evidence spans | Same-entity pairs | Point |
|---|---|---|---|---|---|---|---|
| `namesakes` | 2 | 4 | 4 | 2 | 2 | 0 | Two people share one spelling. Their external IDs differ. |
| `aliases` | 1 | 4 | 3 | 2 | 2 | 1 | "Zoë Müller" and "Zoë" are one person. Exact name matching gives 4 entities. |
| `two_predicates` | 1 | 4 | 2 | 2 | 2 | 2 | `founded` and `works_at` link the same pair. |
| `overlapping_chunks` | 1 | 6 | 5 | 3 | 3 | 1 | The middle sentence is in both chunks. |
| `false_claim` | 1 | 4 | 3 | 1 | 1 | 1 | `false_claims` cites a real passage that negates the claim. |

In `overlapping_chunks`, each of the two chunks shows four mentions. That makes eight sightings of six
occurrences. The three facts have four sightings because Bob's sentence is seen twice. Evidence records
that include a chunk ID can therefore number four, over three distinct source spans.

In `false_claim`, predicting the true fact and the false claim gives TP=1, FP=1, FN=0 and F1=2/3.

## `invalid.json`

Every case expects rejection.

| Case | Problem |
|---|---|
| `changed_revision` | `incoming` reuses the ID of `existing` with different text. The earlier state must survive. |
| `missing_endpoint` | A fact refers to a key with no mention, listed in `missing_keys`. |
| `unsupported_language` | A French document is given to an English-only recipe. |
| `unknown_schema` | `payload` has the target Snapshot fields but an unknown `schema_version`. |

## `chunking.json`

`expected_spans` lists one span per sentence. The single space between sentences belongs to no span. An
internal boundary is the start of every span after the first.

- `long_paragraph` has 12 sentences, 147 whitespace-separated words and 11 internal boundaries. It is
  longer than `max_words` (120), while each sentence is shorter.
- `split_inside_entity` has two sentences. Splitting after the abbreviation in "St. Mary Institute" is
  wrong. `wrong_spans` shows that error, which preserves three of the four entities.

## `scores.json`

Each prediction is scored against the two facts in `tiny_labels.json`, as a set of directed triples.

| Prediction | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| `perfect` | 2 | 0 | 0 | 1 | 1 | 1 |
| `spurious_employment` | 2 | 1 | 0 | 2/3 | 1 | 0.8 |
| `reversed_direction` | 1 | 1 | 1 | 0.5 | 0.5 | 0.5 |
| `structural_only` | 0 | 0 | 2 | undefined (`null`) | 0 | 0 |

F1 is `2TP / (2TP + FP + FN)`. `structural_edges` are not domain facts and earn no credit. The predictions
are hand-written inputs, never reference labels.

## Other files

- `kggen_synthetic.json` has KGGen-style `entities`, `edges` and `relations`, with native names and
  free-text predicates. It has three entities, two predicates and two relations. It is marked synthetic
  and is not KGGen output or a benchmark result. It deliberately has no run ID, corpus digest, spans or
  predicate mapping, so an importer must not treat it as verified or scoreable.
- `wikipedia_urls.json` has two spellings of the same page URL. They differ in percent encoding and in
  using a space or an underscore. Both decode to `title`.
