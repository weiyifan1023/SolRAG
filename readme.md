# SolRAG

SolRAG learns a soft hierarchy over a passage graph using differentiable
structural entropy. This repository contains the main Top-3 QA experiment
for PopQA, HotpotQA, 2WikiMultiHopQA and MuSiQue.

## Setup

Use Python 3.11. A CUDA-capable GPU is recommended. CPU execution is
supported but corpus encoding and named entity extraction can take time.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_trf
python scripts/check_data.py
```

The default encoder is `sentence-transformers/all-mpnet-base-v2` (768 dimensions).
The first run downloads the encoder unless you pass a local SentenceTransformers
directory via `--embedding_model`. The spaCy pipeline is `en_core_web_trf`
(3.8.0). Use `--spacy_model` for a local pipeline. spaCy can run on CPU even
when the encoder and SENet use a GPU.

## Run

From the repository root, check the pipeline on the entire 2Wiki corpus
with one training epoch and two questions. This is a smoke test, not the
reported experiment. No API key is needed.

```bash
python run.py --dataset_name 2wikimultihop --stage retrieve --epochs 1 --limit 2
```

The following commands run the **main** settings. Each invocation trains
a new index. Embeddings and the corpus entity vocabulary are cached.

```bash
# Index only, or index and evaluate retrieval. Neither requires an API key
# with the bundled self-queries.
python run.py --dataset_name hotpotqa --stage index
python run.py --dataset_name musique --stage retrieve

# All four datasets, sequentially.
bash scripts/run_all.sh --stage retrieve
```

The default stage, `full`, also sends the retrieved passages and questions to
the reader, then predicted and reference answers to the judge. Both use
`gpt-4o-mini` by default. These calls can incur charges. Set `OPENAI_API_KEY`
in your environment, and optionally `OPENAI_BASE_URL` for a compatible endpoint.
Do not commit credentials.

```bash
python run.py --dataset_name hotpotqa
bash scripts/run_all.sh --stage full
```

Use `python run.py --help` for all options. The default device is selected
automatically. Use `--device cuda:0` or `--device cpu` to override it.
Reduce `--batch_size` for corpus and entity embeddings if memory is limited.
Use `--max_workers` to control API concurrency and `--llm_model` to set the
reader and judge. The bundled self-queries remain fixed when the reader changes.

## Main settings

Widths are ordered from the chunks upward. Height counts the edges from
the root to a chunk; the root is implicit. Presets are in [src/config.py](src/config.py).

| Dataset argument | Questions | Chunks | Widths | Height | Recall unit |
| --- | ---: | ---: | --- | ---: | --- |
| `popqa` | 1,000 | 1,186 | [40] | 2 | supporting document |
| `hotpotqa` | 1,000 | 1,311 | [40] | 2 | supporting document |
| `2wikimultihop` | 1,000 | 658 | [40] | 2 | gold chunk |
| `musique` | 1,000 | 1,354 | [40, 8] | 3 | gold chunk |

- Build a symmetric cosine 10-neighbor graph from normalized MPNet vectors.
  During training, add a learned 8-neighbor graph with weight 0.01.
- Train Euclidean SENet for 2,000 epochs with AdamW (learning rate 0.005,
  weight decay 0.0001), dropout 0.5 and orthogonality weight 0.05.
  Linearly anneal the Gumbel-Softmax temperature from 1.0 toward 0.05.
- Extract assignments at temperature 0.2. Training uses seed 42. PopQA and
  MuSiQue reset the extraction seed to 2026; the other two continue the
  training random stream. Hardware, library versions, sampling and API
  responses can affect results.
- Form prototypes from membership-weighted MPNet vectors. Score **all**
  active communities immediately above the leaves. Retain memberships
  strictly above 0.1 and take the maximum nonnegative probability-weighted
  community similarity per chunk. The 10-neighbor parameter is not a
  limit on the number of communities scored.
- The fine score combines min-max normalized MPNet and query-augmented GCN
  similarities (0.8 and 0.2) plus an entity-match bonus. Rank by 0.4 times
  the coarse score plus 0.6 times the fine score. Send the top three chunks
  to the reader.

## Data and evaluation

`dataset/<dataset_name>/` holds the processed benchmark subsets, not the
entire upstream datasets. Each subset includes:

- `chunks.json`: passages in corpus order. The numeric wrapper applied in
  [src/utils.py](src/utils.py) preserves the original encoder inputs.
- `questions.json`: question IDs, texts, reference answers and annotations.
- `self_queries.json`: cached question expansions aligned by ID and text.
  If absent, retrieval generates expansions via the API and writes them
  to the run directory. The bundled data are never overwritten.
- `gold_groups.json`: for each question, a list of evidence units, each
  containing equivalent zero-based chunk indices. Used only for evaluation.

Recall@3 is the fraction of gold units covered by the first three chunks,
averaged across questions. A unit counts once if any of its chunks is
retrieved. Any-Gold Hit@3 is the fraction with at least one covered unit.
First-Gold MRR@3 averages the reciprocal rank of the first hit, or zero on
a miss. QA metrics include normalized gold-in-prediction containment
(S-Acc), judge accuracy (L-Acc), token F1 and exact match. Scores are
stored as fractions. Offline scoring is available via
`python scripts/score.py path/to/run/predictions.json`; it reuses any
saved judge labels and never calls an API.

## Files and outputs

```text
dataset/           Four processed benchmark subsets
scripts/           Data validation, batch runs and offline scoring
src/
  config.py        Main experiment presets
  embedding_store.py, ner.py    MPNet and entity preprocessing
  senet.py         Graph layers, pooling and training objective
  SolRAG.py        Index construction, query insertion and retrieval
  qa.py, prompts.json           Self-queries, reader and judge
  evaluate.py      Retrieval and QA metrics
  utils.py         Data loading, seeding and JSON I/O
requirements.txt
run.py
```

Each run creates `results/<dataset_name>/<timestamp>_SolRAG/` with
`run_config.json`, `log.txt` and `index.pt` (weights, assignments and
prototypes). Retrieval also writes `retrieval_predictions.json`,
`predictions.json` and `evaluation_results.json`. Full runs save
`answers.json` before judging. Use `--output_dir`, `--cache_dir` or
`--data_dir` to change the default locations. Clear the relevant
`.cache/<dataset_name>/` if you replace local weights in place.

The data originate from PopQA, HotpotQA, 2WikiMultiHopQA and MuSiQue.
Their respective terms and attribution requirements apply to the
processed subsets. Check them before redistributing data or model assets.
