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

Multi-user database management system
* with tables, transactions, atomicity, queries (think  Postgres)

Multi-modal column types
* Pixeltable also supports video, audio, images, documents, and arrays, in addition to the standard types you find in
other  database systems
* Pixeltable understands external media data (eg, videos in S3) and transparently handles all file and object store operations

Complex orchestration logic via computed columns and views
* examples are model inference, video/audio/image transformations
* views let you create complex structure transformations, such as document chunking, video segmentation, frame extraction, ...

Integrations for all popular inference providers and media functionality of the Python ecosystem
* comes pre-packages with integrations for Anthropic, OpenAI, Together.ai, FAL, ... (and 37 others)
* complete media data functionality: PIL, ffmpeg/pyav, pyscenedetect, ... (and x others)

Native Python SDK
* compact and intuitive
* class-based table declarations, similar to SQLAlchemy and Pydantic, that also captures orchestration logic
* query construction similar to SQLAlchemy

## What can you do with Pixeltable

Pixeltable lets you create serving backends for online applications that deal with media data and/or have
complex orchestration logic.

To make this more concrete, let's create a serving system for an application that allows users to upload videos and
search them via text or image similarity.

1. Videos table
2. Sentence view with index
3. Service with insert and query route
4. Frame view with index
5. new route: custom handler that searches both indices and returns combined top-n result

## When not to use Pixeltable

You're looking for a drop-in replacement for Postgres
* If the Postgres data model captures your application data and data generation is not a big part of your application,
you might want to stick with Postgres or any of the related cloud services

You need an OLAP/analytic dbms
* Pixeltable's focus is on fine-grained (eg, single row) concurrency, not batch ingestions or large-scale TPC-DS style
analtyic queries

## Why should I use Pixeltable

A minimal stack to own
* no more glue code: media file uploads/downloads/caching, index maintenance, data transformations scripts, ..., are 
handled transparently by the Pixeltable runtime system
* glue code is easy to generate but hard to maintain

Local development for fast iteration

Guardrails for agents
* Pixeltable guarantees type safety not just for stored data but for every data transformation step in your complex orchestration pipeline
* beyond type safety, Pixeltable also guarantees operational integrity; for example, an embedding index is guaranteed
never to mix embeddings from multiple models

Open source and free to use locally
* `pip install pixeltable[serve]` gets you started

Scalable cloud service
* seamlessly switch between fast local development and an auto-scaling cloud service for team development and production
deployment of web services

## Contributing

Bug reports and PRs are welcome: [CONTRIBUTING.md](https://github.com/pixeltable/pixeltable/blob/main/CONTRIBUTING.md). Questions go to [Discord](https://discord.gg/QPyqFYx2UN) or [GitHub Discussions](https://github.com/pixeltable/pixeltable/discussions). Pixeltable is Apache 2.0.
