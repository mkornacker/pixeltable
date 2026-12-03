<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pixeltable/pixeltable/main/docs/_hero/logo-dark.svg">
  <img alt="Pixeltable" src="https://raw.githubusercontent.com/pixeltable/pixeltable/main/docs/_hero/logo-light.svg" width="40%">
</picture>

# Pixeltable: a database system for Gen AI applications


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

**Multi-user database management system**
* with tables, transactions, atomicity, queries (think  Postgres)

**Multi-modal column types**
* Pixeltable also supports video, audio, images, documents, and arrays, in addition to the standard types you find in
other  database systems
* Pixeltable understands external media data (eg, videos in S3) and transparently handles all file and object store operations

**Complex orchestration logic via computed columns and views**
* examples are model inference, video/audio/image transformations
* views let you create complex structure transformations, such as document chunking, video segmentation, frame extraction, ...

**Integrations for all popular inference providers and media functionality of the Python ecosystem**
* comes pre-packages with integrations for Anthropic, OpenAI, Together.ai, FAL, ... (and 37 others)
* complete media data functionality: PIL, ffmpeg/pyav, pyscenedetect, ... (and x others)

**Native Python SDK**
* compact and intuitive
* class-based table declarations, similar to SQLAlchemy and Pydantic, that also captures orchestration logic
* query construction similar to SQLAlchemy

Pixeltable is open source, built by the co-creators of Apache Parquet and Apache Impala. It runs locally on its own
PostgreSQL instance, and [Pixeltable Cloud](https://docs.pixeltable.com/cloud) runs the same code as a hosted service.

## An example: indexing a video database

Pixeltable lets you create serving backends for online applications that deal with media data and/or have
complex orchestration logic.

To make this more concrete, let's create a serving system for an application that allows users to upload videos and
search them via text or image similarity.

### Step 1: Transcribe videos

A model call is a column definition. On insert, Pixeltable extracts the audio, runs Whisper and stores both results in
the row, in the same transaction.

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

A materialized view that never needs a refresh. Inserting a video adds its sentences, already embedded and indexed, and
deleting it removes them. There's no separate vector database to keep in sync.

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
    __indexes__ = [pxt.EmbeddingIndex(text, embedding=clip_embed)]
```

### Step 3: Serve uploads and search

`FastAPIRouter` is a FastAPI `APIRouter` that creates routes from your tables, with no handler code. `POST /videos`
stores the upload and runs the transcription, sentence splitting and embedding before it responds.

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

Adding a view to a table with data fills it: Pixeltable extracts and indexes the frames of every existing video. CLIP
embeds text and images in one vector space, so a text query also finds frames.

```python
from pixeltable.functions.video import frame_iterator

class Frames(TableModel, name='frames', base=Videos, iterator=frame_iterator(Videos.video, fps=1)):
    __indexes__ = [pxt.EmbeddingIndex(frame, embedding=clip_embed)]
```

### Step 5: Search both indexes

When the built-in routes aren't enough, you write a plain FastAPI handler, and it queries the tables directly.

```python
@app.get('/search')
def search(query: str) -> list[dict]:
    s_sim = Sentences.text.similarity(string=query)
    f_sim = Frames.frame.similarity(string=query)
    sentences = Sentences.order_by(s_sim, asc=False).limit(5).select(Sentences.id, Sentences.text).collect()
    frames = Frames.order_by(f_sim, asc=False).limit(5).select(Frames.id, time=Frames.frame_attrs.time).collect()
    return interleave(sentences, frames)
```

## When not to use Pixeltable

**You need a drop-in replacement for Postgres.** If Postgres fits your data and your application doesn't compute
  much of it with models, stay with Postgres or a hosted Postgres service.

**You need an analytical database.** Pixeltable runs models over large datasets, but TPC-DS-style queries that scan
  and aggregate billions of rows belong in a data warehouse.


## Why should I use Pixeltable

**A minimal stack to own**
* no more glue code: media file uploads/downloads/caching, index maintenance, data transformations scripts, ..., are 
handled transparently by the Pixeltable runtime system
* glue code is easy to generate but hard to maintain

**Guardrails for agents**
* Pixeltable guarantees type safety not just for stored data but for every data transformation step in your complex orchestration pipeline
* beyond type safety, Pixeltable also guarantees operational integrity; for example, an embedding index is guaranteed
never to mix embeddings from multiple models

**Open source and free to use locally**
* `pip install pixeltable[serve]` gets you started

**Scalable cloud service**
* seamlessly switch between fast local development and an auto-scaling cloud service for team development and production
deployment of web services

## Contributing

Bug reports and PRs are welcome: [CONTRIBUTING.md](https://github.com/pixeltable/pixeltable/blob/main/CONTRIBUTING.md). Questions go to [Discord](https://discord.gg/QPyqFYx2UN) or [GitHub Discussions](https://github.com/pixeltable/pixeltable/discussions). Pixeltable is Apache 2.0.
