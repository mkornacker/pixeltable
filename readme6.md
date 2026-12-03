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

Computed columns set Pixeltable apart. Like a generated column in Postgres, a computed column is defined by an
expression over other columns, but the expression can call Whisper, a CLIP model, an LLM or your own Python code.
Pixeltable computes the value when a row arrives, and when you add a computed column to a table that already has data,
it fills the column for every existing row. Your AI pipeline becomes part of your schema, with no worker queues and no
backfill scripts.

Tables are Python classes, much like SQLAlchemy models, and built-in functions cover OpenAI, Anthropic, Gemini,
Hugging Face and many other providers. Pixeltable is meant to be your application's only database, for users and
accounts as much as for videos and embeddings.

Pixeltable is open source, built by the co-creators of Apache Parquet and Apache Impala. It runs locally on its own
PostgreSQL instance, and [Pixeltable Cloud](https://docs.pixeltable.com/cloud) runs the same code as a hosted service.

## An example: indexing a video database

Let's build the backend of an app where users upload videos and search their own videos by text.

### Step 1: Transcribe videos

A model call is a column definition. An annotation declares an input column, such as `user_id` or `video`, and an
assignment declares a computed column. When a video arrives, Pixeltable extracts its audio, runs Whisper on the audio
and stores both results in the row.

```python
import pixeltable as pxt
from pixeltable.functions import whisper
from pixeltable.functions.uuid import uuid7
from pixeltable.functions.video import extract_audio

TableModel = pxt.model_base()

class Videos(TableModel, name='videos'):
    id = pxt.Column(value=uuid7(), primary_key=True)
    user_id: pxt.String
    video: pxt.Video
    audio = extract_audio(video, format='mp3')
    transcript = whisper.transcribe(audio, model='base.en')
```

### Step 2: Index sentences and frames

`Sentences` has one row per sentence of each transcript, and `Frames` has one row per second of video. They work like
materialized views that never need a refresh: when a video is inserted, updated or deleted, Pixeltable updates its
sentences, frames and embeddings, so there's no separate vector database to keep in sync. Add a view after videos have
arrived, and Pixeltable fills it for every existing video. CLIP embeds text and images in one vector space, so a text
query finds frames as well as sentences.

```python
from pixeltable.functions.huggingface import clip
from pixeltable.functions.string import string_splitter
from pixeltable.functions.video import frame_iterator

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

`FastAPIRouter` is a FastAPI `APIRouter` that creates routes from your tables, without handler code. `POST /videos`
stores the upload and answers right away with a job URL, while Pixeltable computes the rest in the background.
`POST /search/sentences` takes a `user_id` and a `query`. A view has the columns of its base table, so `Sentences` can
filter on `user_id`. A search route for frames works the same way, and your own FastAPI handlers can query the tables
directly.

```python
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

@pxt.query
def search_sentences(user_id: str, query: str):
    sim = Sentences.text.similarity(string=query)
    mine = Sentences.where(Sentences.user_id == user_id)
    return mine.order_by(sim, asc=False).limit(5).select(Sentences.id, Sentences.text)

api = FastAPIRouter()
api.add_insert_route(Videos, path='/videos', uploadfile_inputs=[Videos.video], outputs=[Videos.id], background=True)
api.add_query_route(path='/search/sentences', query=search_sentences)

app = FastAPI()
app.include_router(api)
```

## Another example: scoring images in bulk

Pixeltable tables also work without a service, from a script or a notebook. Here, your own PyTorch model scores a
collection of photos in batches of 32, and the best photos become a training set. `photos.py` declares the table, and
`pxt schema update photos.py photos` creates it.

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

A script then loads a CSV file of image URLs, such as `s3://` URLs, and Pixeltable fetches and scores each image.
After you retrain the model, `Photos.recompute_columns('quality')` scores every photo again.

```python
from photos import Photos, TableModel

TableModel.bind_all('photos')
Photos.insert('photos.csv', source_format='csv')
good = Photos.where(Photos.quality > 0.8)
dataset = good.select(image=Photos.image.resize((224, 224))).to_pytorch_dataset()
```

The [Quickstart](https://docs.pixeltable.com/overview/quick-start) runs a complete app on your machine in a few minutes.

## Working with Pixeltable

- `pip install` gives you the Python library and the `pxt` command. The first `pxt` command starts a background
  process with its own PostgreSQL. Media go to local disk or to your own S3, GCS or Azure bucket, and media columns
  also accept URLs, such as `s3://` URLs: Pixeltable downloads the file into a local cache when it needs it.
- Keep all of your application's data in Pixeltable, users and accounts included. `pxt.io.import_sql()` copies the
  rows of a SQL query from another database into a table, and `pxt.io.export_sql()` and `export_parquet()` copy a
  table or query out.
- `pxt schema update app.py my_app` creates the tables in `app.py`, and `pxt service update app.py my_app` starts the
  service. You can run the same app on your own servers, inside your own FastAPI app, or on Pixeltable Cloud. The
  [self-hosting guide](https://docs.pixeltable.com/howto/deployment/overview) covers containers, backups and
  monitoring. Pixeltable doesn't authenticate requests; put auth in your FastAPI app.
- API calls run concurrently, within the provider's rate limits, and Pixeltable retries rate-limit errors. Local models
  such as Whisper and CLIP run on a GPU if one is available.
- Adding a model column to a table with data calls the model once for every existing row.
  `pxt schema diff app.py my_app` lists the changes before `pxt schema update` applies them.
- If a model call fails, the insert fails and stores nothing. With `insert(..., on_error='ignore')`, Pixeltable stores
  the row with the error instead, and `pxt recompute --errors-only` reruns just the failed cells. After you change a
  column's definition, `pxt recompute` reruns it and the columns that depend on it.

## When not to use Pixeltable

You need a drop-in replacement for Postgres. If Postgres fits your data and your application doesn't compute much
of it with models, stay with Postgres or a hosted Postgres service.

You need an analytical database. Pixeltable runs models over large datasets, but TPC-DS-style queries that scan and
aggregate billions of rows belong in a data warehouse.

## Contributing

Bug reports and PRs are welcome: [CONTRIBUTING.md](https://github.com/pixeltable/pixeltable/blob/main/CONTRIBUTING.md). Questions go to [Discord](https://discord.gg/QPyqFYx2UN) or [GitHub Discussions](https://github.com/pixeltable/pixeltable/discussions). Pixeltable is Apache 2.0.
