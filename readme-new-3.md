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

- **Multi-user, transactional database management system**
  - Just like Postgres, Pixeltable gives you tables, transactions, atomicity, and queries.


- **Media and document column types**
  - Pixeltable also supports video, audio, images, documents, and arrays, in addition to the standard types you find
    in other database systems, and it understands external media data (eg, videos in S3) and transparently handles
    all file and object store operations.


- **Complex orchestration logic via computed columns and views**
  - Your workload probably requires things like model inference, video/audio/image transformations, or document
    chunking. Pixeltable lets you capture this as part of your data schema.


- **Fully extensible with custom logic**
  - You can add any kind of data/media transformation, external API service, and even chunking algorithm, through
  user-defined functions, user-defined aggregates, and user-defined iterators.
  

- **Open source and free to use locally**
  - Pixeltable is open source, built by the co-creators of Apache Parquet and Apache Impala. It runs locally on its
    own PostgreSQL instance, and [Pixeltable Cloud](https://docs.pixeltable.com/cloud) runs the same code as a
    hosted service.


## What's included

- **Integrations for all popular inference providers**
  - Pixeltable comes pre-packaged with integrations for Anthropic, OpenAI, Together.ai, FAL, and 30 inference
    providers


- **Comprehensive functionality for images, videos, audio, and documents**
  - Pixeltable includes integrations of the most popular Python packages for media-related functionality (PIL,
    ffmpeg/pyav, pyscenedetect).
  - Comes with built-in document chunking, video and audio segmentation, video frame extraction.


- **Native Python SDK**
  - Similar to SQLAlchemy and Pydantic, Pixeltable's class-based table declarations are compact and intuitive.
    Queries are constructed programmatically, similar to SQLAlchemy.


- **Native Typescript SDK**
  - Pixeltable's Typescript SDK offers the full functionality of the Python SDK, also with class-based schemas.

## Why use Pixeltable to build Gen AI application services

- **A minimal stack to own**
  - Just like Postgres hides the complexity of transactional index updates and a write-ahead log from its users,
Pixeltable ties together all the data infrastructure needed to run application backends (and that you don't want to 
deal with anyway): transactional
storage, structured and unstructured data, auto-scaling services, an observability and monitoring layer.

  - The alternative is to have your coding agent generate a large amount of glue code to connect a number of disparate
infrastructure pieces. Generating that code is easy, but making sure it actually works and maintaining it is not.


- **Pixeltable gives you minimal request latency through optimal parallelism.**
    - The Pixeltable runtime understands your request's computational graph and all its dependencies, and is able to
orchestrate all steps in an optimal manner, with maximal overlap and pipelining.


- **Pixeltable prevents the most common operational failures.**
    - Much like Rust's memory semantics prevent memory leaks and attack vulnerabilities, Pixeltable's type safety 
prevents the most common types of operational failures. 
    - For example, Pixeltable embedding indexes are guaranteed never to mix vectors from different embedding spaces
by accident. 
    - Another example are "chunk" views such as those created for document chunking or video segmentation, which are
  always in sync with the base table.

## Gen AI application example: indexing a video database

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
    # an auto-generated id as primary key
    id = pxt.Column(value=uuid7(), primary_key=True)
    # input column
    video: pxt.Video
    # output columns
    audio = extract_audio(video, format='mp3')
    transcript = whisper.transcribe(audio, model='base.en')
```

### Step 2: Index sentences

A materialized view that never needs a refresh. Inserting a video adds its sentences, already embedded and indexed, and
deleting it removes them. There's no separate vector database to keep in sync.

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

### Step 3: Serve uploads and search, by text and image

`FastAPIRouter` is a FastAPI `APIRouter` that creates routes from your tables, with no handler code. `POST /videos`
stores the upload and runs the transcription, sentence splitting and embedding before it responds.

```python
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

@pxt.query
def search_text(query: str):
    s_sim = Sentences.text.similarity(string=query)
    sentences = Sentences.order_by(s_sim, asc=False).limit(5).select(Sentences.id, sim=s_sim).collect()
    f_sim = Frames.frame.similarity(string=query)
    frames = Frames.order_by(f_sim, asc=False).limit(5).select(Frames.id, sim=f_sim).collect()
    return sorted(sentences + frames, key=lambda row: row['sim'])

api = FastAPIRouter()
# POST /videos stores the upload and returns a job URL; Pixeltable computes the rest in the background
api.add_insert_route(Videos, path='/videos', uploadfile_inputs=[Videos.video], outputs=[Videos.id], background=True)
api.add_query_route(path='/search', query=search_text)

app = FastAPI()
app.include_router(api)
```

## Why use Pixeltable for ML

- **Automatic observability**
  - Computed columns in Pixeltable record the recipe for how a piece of derived data (eg, the score of a model's output
or a particular image transformation) is created, and also where it lives.

  - The alternative, a bunch of scripts and pile of data files with suggestive names like 'experiment_17.json', quickly gets
out of hand.


- **Easy data sharing within a team**
  - A Pixeltable table comprises all structured/tabular data, all unstructured/media data, and, crucially, all of the
metadata needed to make sense of a data set. It can be shared with anyone on your team by turning it into a hosted
table in Pixeltable Cloud (available from the free tier).

  - The alternative, a gzipped archive of a CSV plus a bunch of media/text files plus a script to reassemble everything
into a working system, is messy and error-prone.


- **Automatic data and schema versioning**
  - Pixeltable automatically keeps track of all data changes - adding more derived data and also adding more data samples -
and lets you inspect the version history and also revert your most recent changes.

## ML example: scoring images in bulk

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


## When not to use Pixeltable

- **You need a drop-in replacement for Postgres.**
  - If Postgres fits your data and your application doesn't compute much of it with models, stay with Postgres or a hosted
Postgres service.


- **You need an analytical database.**
  - Pixeltable runs models over large datasets, but TPC-DS-style queries that scan and aggregate billions of rows belong
in a data warehouse.


- **You need to control the exact path of every byte through your system**  
  - Pixeltable gives you complete control over your application/domain logic, but comes with its own set of components for
storing and indexing table data and creating serving endpoints.


- **You need custom UDFs with exactly-once semantics**
  - An example would be a UDF that makes a deposit to a user's bank account. This is best handled by a workflow system
  such as Temporal.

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
<summary>How do I use my own Anthropic/OpenAI/... account to make inference calls?</summary>

(missing text)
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


## Contributing

Bug reports and PRs are welcome: [CONTRIBUTING.md](https://github.com/pixeltable/pixeltable/blob/main/CONTRIBUTING.md). Questions go to [Discord](https://discord.gg/QPyqFYx2UN) or [GitHub Discussions](https://github.com/pixeltable/pixeltable/discussions). Pixeltable is Apache 2.0.
