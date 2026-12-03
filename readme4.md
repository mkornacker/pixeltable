<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pixeltable/pixeltable/main/docs/_hero/logo-dark.svg">
  <img alt="Pixeltable" src="https://raw.githubusercontent.com/pixeltable/pixeltable/main/docs/_hero/logo-light.svg" width="40%">
</picture>

# Pixeltable: a database system for Gen AI applications

```bash
pip install -U 'pixeltable[serve]'
```

[**Quickstart**](https://docs.pixeltable.com/overview/quick-start) |
[**Documentation**](https://docs.pixeltable.com/) |
[**CLI**](https://docs.pixeltable.com/platform/cli) |
[**Cloud**](https://docs.pixeltable.com/cloud) |
[**Discord**](https://discord.gg/QPyqFYx2UN) |
[**For agents**](https://www.pixeltable.com/get-started.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-0530AD.svg)](https://opensource.org/licenses/Apache-2.0)
[![tests status](https://github.com/pixeltable/pixeltable/actions/workflows/pytest.yml/badge.svg)](https://github.com/pixeltable/pixeltable/actions/workflows/pytest.yml?query=branch%3Amain)
[![pip-install-tests status](https://github.com/pixeltable/pixeltable/actions/workflows/pip-install-tests.yml/badge.svg)](https://github.com/pixeltable/pixeltable/actions/workflows/pip-install-tests.yml?query=branch%3Amain)
[![stress-tests status](https://github.com/pixeltable/pixeltable/actions/workflows/stress-tests.yml/badge.svg)](https://github.com/pixeltable/pixeltable/actions/workflows/stress-tests.yml?query=branch%3Amain)
[![PyPI Package](https://img.shields.io/pypi/v/pixeltable?color=4D148C)](https://pypi.org/project/pixeltable/)
[![Python](https://img.shields.io/pypi/pyversions/pixeltable)](https://pypi.org/project/pixeltable/)

## What is Pixeltable

Pixeltable is a database system, similar to Postgres: it has tables, queries and transactions, and many users can read
and write at once. Unlike Postgres, it has column types for video, audio, images and documents, and it stores and
fetches the files for you, on local disk or in your own S3 bucket.

The new part is computed columns. In Postgres, you write every value of a row. In Pixeltable, a column can be a
function call: a Whisper transcription, a CLIP embedding, an LLM prompt or your own Python code. Pixeltable computes it
when the row arrives. Add a computed column to a table that already has data, and Pixeltable fills it for every
existing row. Your AI pipeline becomes part of your schema, with no worker queues and no backfill scripts.

Tables are Python classes, much like SQLAlchemy models, and built-in functions cover OpenAI, Anthropic, Gemini,
Hugging Face and many other providers.

Pixeltable is open source, built by the co-creators of Apache Parquet and Apache Impala. It runs locally on its own
PostgreSQL instance, and [Pixeltable Cloud](https://docs.pixeltable.com/cloud) runs the same code as a hosted service.

## An example: indexing a video database

Pixeltable lets you create serving backends for online applications that deal with media data and/or have
complex orchestration logic. It also works from Python alone, for example to run models over a dataset in bulk and
export the results for training.

To make this more concrete, let's create a serving system for an application that allows users to upload videos and
search them via text or image similarity.

### Step 1: Transcribe videos

A model call is a column definition. In the class, an annotation declares an input column, and an assignment declares
a computed column that uses other columns by name. On insert, Pixeltable extracts the audio from `video`, runs Whisper
on it and stores both results in the row.

```python
import pixeltable as pxt
from pixeltable.functions import whisper
from pixeltable.functions.uuid import uuid7
from pixeltable.functions.video import extract_audio

TableModel = pxt.model_base()

class Videos(TableModel, name='videos'):
    id = pxt.Column(value=uuid7(), primary_key=True)
    video: pxt.Video
    audio = extract_audio(video, format='mp3')
    transcript = whisper.transcribe(audio, model='base.en')
```

### Step 2: Index sentences

A materialized view that never needs a refresh. `string_splitter()` gives it one row per sentence. Every insert,
update or delete of a video updates that video's sentences and their embeddings, so there's no separate vector database
to keep in sync.

```python
from pixeltable.functions.huggingface import clip
from pixeltable.functions.string import string_splitter

clip_embed = clip.using(model_id='openai/clip-vit-base-patch32')

class Sentences(
    TableModel,
    name='sentences',
    base=Videos,
    iterator=string_splitter(Videos.transcript.text, separators='sentence'),
):
    # string_splitter() adds a column named text
    __indexes__ = [pxt.EmbeddingIndex(text, embedding=clip_embed)]
```

### Step 3: Serve uploads and search

`FastAPIRouter` is a FastAPI `APIRouter` that creates routes from your tables, with no handler code. `POST /videos`
stores the upload and runs the transcription, sentence splitting and embedding before it responds; with
`background=True`, it returns a job URL right away instead.

```python
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

@pxt.query
def search_sentences(query: str):
    sim = Sentences.text.similarity(string=query)
    return Sentences.order_by(sim, asc=False).limit(5).select(Sentences.id, Sentences.text)

api = FastAPIRouter()
api.add_insert_route(Videos, path='/videos', uploadfile_inputs=[Videos.video], outputs=[Videos.id])
api.add_query_route(path='/search/sentences', query=search_sentences)

app = FastAPI()
app.include_router(api)
```

### Step 4: Index frames

Adding a view to a table with data fills it: Pixeltable extracts and indexes the frames of every existing video.
`frame_iterator()` gives the view one row per second of video. CLIP embeds text and images in one vector space, so a
text query also finds frames.

```python
from pixeltable.functions.video import frame_iterator

class Frames(TableModel, name='frames', base=Videos, iterator=frame_iterator(Videos.video, fps=1)):
    # frame_iterator() adds a column named frame
    __indexes__ = [pxt.EmbeddingIndex(frame, embedding=clip_embed)]
```

### Step 5: Search both indexes

When the built-in routes aren't enough, you write a plain FastAPI handler, and it queries the tables directly.

```python
import itertools

@app.get('/search')
def search(query: str) -> list[dict]:
    s_sim = Sentences.text.similarity(string=query)
    f_sim = Frames.frame.similarity(string=query)
    sentences = Sentences.order_by(s_sim, asc=False).limit(5).select(Sentences.id, Sentences.text).collect()
    frames = Frames.order_by(f_sim, asc=False).limit(5).select(Frames.id, time=Frames.frame_attrs.time).collect()
    # CLIP scores sentence matches far higher than frame matches: alternate the lists instead of sorting by score
    pairs = itertools.zip_longest(sentences, frames)
    return [row for pair in pairs for row in pair if row is not None]
```

The [Quickstart](https://docs.pixeltable.com/overview/quick-start) runs a complete app on your machine in a few minutes.

## How it runs

- `pip install` gives you the Python library and the `pxt` command. The first `pxt` command starts a background
  process with its own PostgreSQL. Uploaded and computed media go to local disk or to your own S3, GCS or Azure bucket.
- That PostgreSQL stores Pixeltable's tables, separate from your application's database. `pxt.io.import_sql()` copies
  rows from another database into a table, and `pxt.io.export_sql()` writes a table or query back out.
- Media columns also accept URLs, including `s3://`. Pixeltable keeps the reference and downloads the file into a local
  cache when it needs it.
- `pxt schema update app.py my_app` creates the tables in `app.py`, and `pxt service update app.py my_app` starts the
  service. You can run the same app on your own servers, inside your own FastAPI app, or on Pixeltable Cloud. The
  [self-hosting guide](https://docs.pixeltable.com/howto/deployment/overview) covers containers, backups and
  monitoring. Pixeltable doesn't authenticate requests; put auth in your FastAPI app.
- API calls run concurrently, within the provider's rate limits, and Pixeltable retries rate-limit errors. Local models
  such as Whisper and CLIP run on a GPU if one is available.
- Adding a model column to a table with data calls the model once for every existing row.
  `pxt schema diff app.py my_app` lists the changes before `pxt schema update` applies them.
- If a model call fails, the insert fails and stores nothing. From Python, `insert(..., on_error='ignore')` stores the
  row with the error instead, and `pxt recompute --errors-only` reruns just the failed cells.
- After you change a column's definition, `pxt recompute` reruns it and the columns that depend on it, and leaves the
  rest alone.
- Not every app needs a service. From Python, you can insert rows in bulk, load CSV and Parquet files with `pxt.io`,
  and pass a table or query to PyTorch with `to_pytorch_dataset()` or write it out with `export_parquet()`.

## Why use Pixeltable

A smaller stack to own. File uploads, downloads and caching, index maintenance and transformation scripts are glue
code, and Pixeltable handles all of it. A coding agent can generate glue code quickly, but someone still has to
maintain it.

Guardrails for coding agents. Pixeltable checks types for stored data and for every step that computes a column, and
it enforces operational rules: for example, an embedding index never mixes embeddings from two models.

Fast local iteration. You develop against a local database on your laptop, then deploy the same code to your own
servers or to Pixeltable Cloud, which scales the services for you.

## When not to use Pixeltable

You need a drop-in replacement for Postgres. If Postgres fits your data and your application doesn't compute much
of it with models, stay with Postgres or a hosted Postgres service.

You need an analytical database. Pixeltable runs models over large datasets, but TPC-DS-style queries that scan and
aggregate billions of rows belong in a data warehouse.

## Contributing

Bug reports and PRs are welcome: [CONTRIBUTING.md](https://github.com/pixeltable/pixeltable/blob/main/CONTRIBUTING.md). Questions go to [Discord](https://discord.gg/QPyqFYx2UN) or [GitHub Discussions](https://github.com/pixeltable/pixeltable/discussions). Pixeltable is Apache 2.0.
