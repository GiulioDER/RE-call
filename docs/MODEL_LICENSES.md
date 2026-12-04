# Model licences

RE-call is licensed under the **GNU Affero General Public License v3.0**, with a commercial license available. It ships **no model weights**. Every model below is downloaded from
HuggingFace by the user at runtime, so RE-call redistributes nothing and this document is
guidance for adopters rather than a licence obligation of the package.

⚠️ Not legal advice. The MIT/Apache reading is uncontroversial; anything involving a
non-commercial model and a commercial product is a question for a lawyer.

📌 Every licence in this document was read off its model card on 2026-08-06, not inferred. The
same applies to any model added later — see the last section.

## Default stack — all permissive, safe to ship

| role | model | licence | notes |
|---|---|---|---|
| dense embedder | `BAAI/bge-small-en-v1.5` | MIT | default via `FastEmbedEmbedder` |
| learned sparse | `prithivida/Splade_PP_en_v1` | Apache-2.0 | `recall.sparse.DEFAULT_MODEL` |
| reranker (pinned default) | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Apache-2.0 | `recall.rerank.DEFAULT_RERANKER_MODEL` |
| reranker (stronger) | `BAAI/bge-reranker-v2-m3` | Apache-2.0 | +0.010 to +0.017 nDCG@5 over MiniLM, ~25x compute |
| reranker (code, opt-in) | `hq-bench/coreb-code-reranker` | Apache-2.0 | Qwen yes/no causal-LM reranker, pinned at `24d2ad50...` |

**Nothing in this table restricts commercial use.** Every **shipped** RE-call result on MTRAG comes
from this stack, and it is the only stack a reader should judge the product by.

⚠️ Updated 2026-08-08: that used to read "every measured result", and a measured result from a
non-commercial checkpoint is now in progress (see *Research artifacts*). The distinction between
**shipped** and **measured** is the whole point and has to stay explicit: a benchmark arm run under
an NC checkpoint is permitted, and it is not a number anyone can build a product on.

## Local embedders with published prompts (`st-prompted:`)

Opt-in through `RECALL_EMBEDDER=st-prompted:<hf-id>`; each loads at the revision pinned in
`recall/embedding_prompts.py`. Licences read from each model card's `license` field at that
revision through the Hugging Face API on 2026-10-27.

| model | licence | notes |
|---|---|---|
| `BAAI/bge-small-en-v1.5` | MIT | also the default dense embedder |
| `BAAI/bge-large-en-v1.5` | MIT | |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | Apache-2.0 | |
| `Qwen/Qwen3-Embedding-0.6B` | Apache-2.0 | |
| `voyageai/voyage-4-nano` | Apache-2.0 | runs the repository's modelling code; requires `RECALL_ACCEPT_REMOTE_MODEL_CODE=1` |

`tests/test_prompted_sentence_transformer.py::test_every_prompted_model_has_a_licence_row` fails
when a model is added to `PUBLISHED_PROMPTS` in `recall/embedding_prompts.py` without a row in this
table.

## Opt-in only — NON-COMMERCIAL, and a notice does not fix that

| model | licence | why it is registered |
|---|---|---|
| `naver/splade-v3` | **cc-by-nc-sa-4.0** | the checkpoint MTRAGEval rank 3 used. ⚠️ also a GATED repo: needs an approved HuggingFace account |
| `naver/splade-cocondenser-ensembledistil` | **cc-by-nc-sa-4.0** | ungated substitute for the above; MRR@10 38.3 vs the default's 37.22 |
| `Salesforce/SFR-Embedding-Code-2B_R` | **research/Gemma terms** | local code embedder alias `sfr-code`; pinned at `c73d863...`; requires `RECALL_ACCEPT_RESEARCH_MODEL_LICENSE=1` and `RECALL_ACCEPT_REMOTE_MODEL_CODE=1` |

🔑 **`CC-BY-NC-SA-4.0` bundles three separate things, and only one is an attribution problem:**

- **BY** — attribution. This is the part a credit line satisfies.
- **NC** — NonCommercial. A **use restriction**. No notice, credit or acknowledgement anywhere in
  your repository grants commercial rights. You either do not use it commercially, or you obtain
  different terms from the rights holder.
- **SA** — ShareAlike. Derivatives inherit the licence.

⚠️ **The restriction follows the OUTPUTS, not only the weights.** Encoding a corpus with an NC
model and serving commercial search from the resulting index is commercial use of that model,
even though no weights ship in the product. Whether the stored vectors are themselves "adapted
material" under SA is legally unsettled, which is an additional reason not to build a product on
one.

## Tokenizers downloaded at run time

Two Voyage AI tokenizers are fetched from Hugging Face the first time a Voyage request has to be
sized. No model weights come with them: they hold only the tokenizer files, and they are used for
nothing but counting tokens so that a request stays within the model's input limit. The embeddings
themselves are computed by Voyage AI's hosted API (see `THIRD_PARTY_NOTICES.md`).

| tokenizer | licence | loaded by |
|---|---|---|
| `MongoDB/voyage-context-4` | Apache-2.0 | `recall.embedding_providers.voyage._voyage_token_counter` (re-exported as `recall.embeddings._voyage_token_counter`), for `VoyageContextualizedEmbedder` |
| `MongoDB/voyage-multimodal-3.5` | **none declared** on its page | `recall.multimodal.lazy_voyage_text_counter`, which calls the same loader, for the multimodal embedder in `recall.multimodal` and the repository-only `recall_aml.multimodal` (not shipped) |

The loader asks for `voyageai/<model>` through `tokenizers.Tokenizer.from_pretrained`, and Hugging
Face redirects that name to the `MongoDB/<model>` repository above (both checked 2026-10-20).

⚠️ **Neither is pinned to a revision.** The loader passes no `revision`, so each first load takes
whatever `main` holds at that moment, and a later change to either repository changes the count
without any change here. Seen on 2026-10-20 at `main`: `voyage-context-4` at
`8ca946072a18e398cd61f2ad0243b56d0350b1db`, `voyage-multimodal-3.5` at
`e33df0507cb152ea6fc576e5d96d9c51443e4191`. If either cannot be loaded the counter falls back to a
UTF-8 byte bound with a warning, so an unavailable tokenizer degrades the split rather than the
request.

## How the code enforces this

`recall/sparse.py`:

- `KNOWN_MODELS` maps every supported checkpoint to a `ModelLicense`: `creator`, `license_id`,
  `license_url`, `source_url`, `changes`. An **unrecorded** model is refused by `from_pretrained`,
  so a new checkpoint cannot be used until someone looks its licence up and writes it down.
- Anything not `apache-2.0` requires `accept_noncommercial_license=True`, passed explicitly in
  code. The check runs **before** the download, so an accidental non-commercial dependency costs
  an error rather than 500MB and a licence problem discovered later.
- `DEFAULT_MODEL` is the Apache-2.0 one, and a test asserts that, so a future edit cannot quietly
  make a non-commercial model the default that everyone installs without choosing it.
- `attribution_notice(model)` renders the BY part: creator, source, licence link, and what was
  changed (nothing: these are loaded unchanged and used for inference only). `run_arm` writes it
  into each arm's `.metrics.json` as `sparse_attribution`.

  🔑 This satisfies **BY and nothing else**. Per the split above, no credit line grants commercial
  rights, and emitting a tidy notice must not be mistaken for having addressed **NC**. The reason
  the notice exists is that a result outlives the source file that produced it; the reason it is
  not sufficient is the whole point of this document.
- A test asserts every `KNOWN_MODELS` entry appears in this file, because a model added and
  forgotten here is an undischarged attribution obligation that nothing else would catch: the code
  keeps working perfectly.

The code-embedding and code-reranking aliases are enforced in their owning loaders rather than in
`recall.sparse.KNOWN_MODELS`:

- `recall.embeddings` pins `Salesforce/SFR-Embedding-Code-2B_R` to a Hub revision and refuses the
  `sfr-code` alias unless both the research/Gemma-terms opt-in and the remote-code execution opt-in
  are present.
- `recall.rerank` pins `hq-bench/coreb-code-reranker` to a Hub revision. The MCP service only runs it
  through the bounded `code` retrieval profile, requires the remote-code execution opt-in, and
  refuses the unbudgeted legacy reranker switch.

## Research artifacts

The 2026-08-06 benchmark archive
(`/var/lib/recall-benchmarks/2026-08-06-mtrag-splade-learned-sparse/` on the private benchmark host) contains
`vectors_v3.tar.gz`: a corpus encoded with `naver/splade-cocondenser-ensembledistil`.

⛔ **Research only.** Do not build a served index from it. Every number in *that archive* comes
from the Apache-2.0 default.

### 2026-08-08: a cocondenser arm IS being measured

The line above used to say those vectors "never contributed to any published figure". That is
being deliberately changed, so it is recorded here rather than left to go quietly stale.

`naver/splade-cocondenser-ensembledistil` vectors are being loaded into the `recall_splade`
database (profile `naver__splade-cocondenser-ensembledistil`, alongside the Apache-2.0
`prithivida__Splade_PP_en_v1` profile, which is untouched) to run the "is our checkpoint the weak
link?" control on MTRAG. **Benchmark reproduction and research are permitted by CC BY-NC-SA 4.0**;
this is not a licence violation, and the NC term is not waived by it either.

The three things that keep it inside the licence:

1. **It is not served and not shipped.** Nothing commercial reads that profile. The default stays
   the Apache-2.0 checkpoint, enforced by `from_pretrained` and by a test.
2. **Its number is labelled at the point of use.** `run_arm` writes `sparse_model` and
   `sparse_attribution` into the arm's `.metrics.json`, so the credit and the NC status travel with
   the figure instead of living only in this file.
3. **It is reported as a control, never as RE-call's result.** Per the OUTPUTS warning above, a
   figure from this arm describes an upper bound on what a stronger checkpoint would buy. It is not
   a number a reader may treat as available to them commercially, and any writeup has to say so.

## Adding a model

1. Look up the licence on the model card. Do not guess it, and do not infer it from a sibling
   model in the same organisation — `naver/splade-v3` and `Splade_PP_en_v1` are both SPLADE and
   have different licences.
2. Add it to the enforcement point for its backend. Sparse models go in `KNOWN_MODELS` as a
   `ModelLicense` with **all five** fields: `creator`, `license_id`, `license_url`, `source_url`,
   `changes`. Not a bare licence string — the value is a dataclass, and a string there raises
   `AttributeError` on first use instead of producing the guard's intended error. Embedder and
   reranker aliases need an equivalent pinned identity and opt-in guard in their owning module.
3. Add it to a table in this file. A test fails if a registered model is undocumented here, so
   this step is enforced rather than remembered. If it is not `apache-2.0` (or another permissive
   licence), say so and expect callers to pass the opt-in flag.
4. Note whether the repo is **gated**. `naver/splade-v3` returns 401 without an approved account,
   which is a separate obstacle from its licence and is not detectable from the licence field.
