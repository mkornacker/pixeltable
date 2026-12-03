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

Pixeltable is a database system, similar to Postgres, for applications that store media and run AI models on it.

| | Postgres | Pixeltable |
|---|---|---|
| Tables, queries, transactions, concurrent users | yes | yes |
| Media | file paths; you manage the files | video, audio, image and document columns; Pixeltable stores and fetches the files |
| Generated columns | SQL expressions | computed columns, which can call inference providers such as OpenAI and Anthropic, local models such as Whisper and CLIP, or any Python function |
| Materialized views | recomputed by `REFRESH MATERIALIZED VIEW` | updated on every insert, update and delete |
| Vector search | pgvector; you compute the embeddings | embedding indexes; Pixeltable computes the embeddings and keeps them current |

**Computed columns** Pixeltable fills in a row's computed columns when the row arrives. When you add a computed column
to a table that already has data, Pixeltable fills it for every existing row. Model calls are part of the schema,
rather than code in worker queues and backfill scripts.

**Class-based schema definition** Tables are Python classes, much like SQLAlchemy models.

**Inference providers** Built-in functions call more than 25 inference providers and model runtimes, including OpenAI,
Anthropic, Gemini, Amazon Bedrock, Mistral, Groq, Together, Replicate, fal, Hugging Face and Ollama

**Python packages** Other built-in functions wrap widely used libraries: Pillow for images, PyAV and FFmpeg for video
and audio, PySceneDetect for scene detection, spaCy for sentence splitting and tiktoken for token counting.

**Open source** Pixeltable is licensed under Apache 2.0 and built by the co-creators of Apache Parquet and Apache
Impala.

**Local and hosted** Pixeltable runs locally on its own PostgreSQL instance, and
[Pixeltable Cloud](https://docs.pixeltable.com/cloud) runs the same code as a hosted service.

## An example: indexing a video database

This example builds the backend of an app where users upload videos and search their own videos by text.

### Step 1: Transcribe videos

**Model calls as computed columns** When a video arrives, Pixeltable extracts its audio, runs Whisper on the audio
and stores both results in the row.

```python
import pixeltable as pxt
from pixeltable.functions import whisper
from pixeltable.functions.uuid import uuid7
from pixeltable.functions.video import extract_audio

TableModel = pxt.model_base()

class Videos(TableModel, name='videos'):
    id = pxt.Column(value=uuid7(), primary_key=True)
    # input columns
    user_id: pxt.String
    video: pxt.Video
    # computed columns
    audio = extract_audio(video, format='mp3')
    transcript = whisper.transcribe(audio, model='base.en')
```

### Step 2: Index sentences and frames

**Automatically updated views** `Sentences` has one row per sentence of each transcript, and `Frames` has one row per
second of video. When a video is inserted, updated or deleted, Pixeltable updates its sentences, frames and
embeddings, so there's no separate vector database to keep in sync. When you add a view to a table that already has
videos, Pixeltable fills it for every existing video.

```python
from pixeltable.functions.huggingface import clip
from pixeltable.functions.string import string_splitter
from pixeltable.functions.video import frame_iterator

# CLIP embeds text and images in one vector space, so a text query finds frames too
clip_embed = clip.using(model_id='openai/clip-vit-base-patch32')

class Sentences(
    TableModel,
    name='sentences',
    base=Videos,
    iterator=string_splitter(Videos.transcript.text, separators='sentence'),
):
    # string_splitter() adds a column named text
    __indexes__ = [pxt.EmbeddingIndex(text, embedding=clip_embed)]

class Frames(TableModel, name='frames', base=Videos, iterator=frame_iterator(Videos.video, fps=1)):
    # frame_iterator() adds a column named frame
    __indexes__ = [pxt.EmbeddingIndex(frame, embedding=clip_embed)]
```

### Step 3: Serve uploads and search

**Generated routes** `FastAPIRouter` is a FastAPI `APIRouter` that creates routes from your tables and queries. Your
own FastAPI handlers can also query the tables directly.

```python
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

@pxt.query
def search_sentences(user_id: str, query: str):
    sim = Sentences.text.similarity(string=query)
    mine = Sentences.where(Sentences.user_id == user_id)  # a view has the columns of its base table
    return mine.order_by(sim, asc=False).limit(5).select(Sentences.id, Sentences.text)

api = FastAPIRouter()
# POST /videos stores the upload and returns a job URL; Pixeltable computes the rest in the background
api.add_insert_route(Videos, path='/videos', uploadfile_inputs=[Videos.video], outputs=[Videos.id], background=True)
api.add_query_route(path='/search/sentences', query=search_sentences)

app = FastAPI()
app.include_router(api)
```

## Another example: scoring images in bulk

**Scripts and notebooks** Pixeltable tables also work without a service. Here, a script scores photos with your own
PyTorch model in batches of 32 and turns the best photos into a PyTorch training set.

```python
# photos.py
import PIL.Image
import pixeltable as pxt
import torch
from pixeltable.func import Batch
from torchvision.transforms.functional import to_tensor

TableModel = pxt.model_base()
model = torch.load('/models/quality.pt', weights_only=False).eval()  # your own PyTorch model

@pxt.udf(batch_size=32)
def rate_quality(images: Batch[PIL.Image.Image]) -> Batch[float]:
    batch = torch.stack([to_tensor(img) for img in images])
    return model(batch).squeeze(1).tolist()

class Photos(TableModel, name='photos'):
    image: pxt.Image
    quality = rate_quality(image.convert('RGB').resize((224, 224)))
```

```bash
pxt schema update photos.py photos  # creates the table
```

```python
from photos import Photos, TableModel

TableModel.bind_all('photos')
# photos.csv lists image URLs, such as s3:// URLs; Pixeltable fetches and scores each image
Photos.insert('photos.csv', source_format='csv')
good = Photos.where(Photos.quality > 0.8)
dataset = good.select(image=Photos.image.resize((224, 224))).to_pytorch_dataset()
```

After you retrain the model, `Photos.recompute_columns('quality')` scores every photo again.

**Getting started** The [Quickstart](https://docs.pixeltable.com/overview/quick-start) runs a complete app on your
machine in a few minutes.

## FAQ

<details>
<summary>Do I have to replace my Postgres database?</summary>

No. Pixeltable runs next to your existing database, and the two aren't connected: you move data between them as
between any two databases. `pxt.io` imports SQL query results, CSV, Parquet and other formats, and `export_sql()`,
`export_parquet()` and `to_pytorch_dataset()` copy a table or query out.

</details>

<details>
<summary>Where is my data stored?</summary>

Locally, the first `pxt` command starts a background process with Pixeltable's own PostgreSQL. Media files go to local
disk or to your own S3, GCS or Azure bucket. Media columns also accept URLs, such as `s3://` URLs: Pixeltable keeps the
reference and downloads the file into a local cache when it needs it.
[How it works](https://docs.pixeltable.com/overview/how-it-works#the-catalog)

</details>

<details>
<summary>How do I run it in production?</summary>

`pxt schema update app.py my_app` creates the tables in `app.py`, and `pxt service update app.py my_app` starts the
services. You can run the same app on your own servers, inside your own FastAPI app, or on Pixeltable Cloud, which
scales the services for you. [Self-hosting](https://docs.pixeltable.com/howto/deployment/overview)

</details>

<details>
<summary>What happens when a model call fails?</summary>

By default, the whole insert fails and stores nothing. With `insert(..., on_error='ignore')`, Pixeltable stores the
rows and records the error in the failed cell, and `pxt recompute --errors-only` reruns just those cells. API calls
stay within the provider's rate limits, and Pixeltable retries rate-limit errors.
[When computed columns run](https://docs.pixeltable.com/overview/how-it-works#when-computed-columns-run)

</details>

<details>
<summary>What does adding a model column cost?</summary>

Adding a model column to a table with data calls the model once for every existing row. `pxt schema diff` lists the
changes before `pxt schema update` applies them. After you change a column's definition, `pxt recompute` reruns it and
the columns that depend on it.

</details>

<details>
<summary>Can I get back earlier results?</summary>

Every insert, update, recompute and schema change makes a new version of the table. You can query an earlier version,
revert the last change, or keep a version as a snapshot.
[Version control](https://docs.pixeltable.com/platform/version-control)

</details>

## When not to use Pixeltable

**As a drop-in replacement for Postgres** If Postgres fits your data and your application doesn't compute much of it
with models, stay with Postgres or a hosted Postgres service.

**As an analytical database** Pixeltable runs models over large datasets, but TPC-DS-style queries that scan and
aggregate billions of rows belong in a data warehouse.

## Contributing

Bug reports and PRs are welcome: [CONTRIBUTING.md](https://github.com/pixeltable/pixeltable/blob/main/CONTRIBUTING.md). Questions go to [Discord](https://discord.gg/QPyqFYx2UN) or [GitHub Discussions](https://github.com/pixeltable/pixeltable/discussions). Pixeltable is Apache 2.0.
