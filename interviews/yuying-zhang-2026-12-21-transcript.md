# User interview: Yuying Zhang - Transcript

Dec 21, 2026, about 10:00 MST. Participants: Alison Hill, Yuying Zhang.

Edited for reading from the machine-generated Google Meet transcript in the "Transcript" tab of
https://docs.google.com/document/d/1yPxP6cNAmRR2m3WHzwwbYQLkv1jIIyPvKNET3GgMcqU/edit. Filler words, false starts,
repetitions and acknowledgments such as "okay" and "mhm" are removed, and sentences split by an interruption are joined.
Square brackets mark editorial notes, and "[?]" marks a guess at a garbled word. Details about the application Yuying is
building are omitted, and "[the application]" stands in for its name.

README reviewed: `README.md` on GitHub, main of pixeltable/pixeltable. Alison's PR #2142 (8e7271fd) reached main at
17:15 UTC, at about the time Yuying opened the README, so Yuying read either that version or 907885f4
(`readme-new-8.md`).

## Background (00:00)

[The transcription starts mid-sentence.]

**Alison:** ...your LinkedIn profile, and I wanted to start by asking a few questions about your background, because it
looks really interesting. You're working at Google right now, is that right?

**Yuying:** Sure.

**Alison:** What are you working on?

**Yuying:** I'm mainly working on the F1 query platform within AI Foundations. I lead the architecture and development
of the query optimization infrastructure that supports over 1.5 million complex analytical queries daily. That's my
primary focus right now.

**Alison:** How long have you been working on the F1 query engine?

**Yuying:** More than two or three years, I think.

**Alison:** Wow, that's impressive. Marcel Kornacker, the CTO and founder of Pixeltable, was a tech lead for part of the
F1 query engine when it was first being developed.

**Yuying:** Whoa. Amazing.

## Applications and languages (00:01)

**Alison:** I was really excited to see your profile. I'm wondering what kind of AI-powered apps you're building now,
maybe as a side project from your day job at Google, and what kind of data you're working with. I know you filled out
the survey and ticked off a few things. Are they all the same app, or what kind of apps are you working on?

**Yuying:** The apps I've been building at Google are primarily database infrastructure and query optimization. Beyond
that, I've been exploring how to apply my database engineering experience to AI-powered applications, particularly
multimodal data processing.

[Yuying describes two applications in development, one for video search and one for manufacturing quality inspection.
The details are omitted.]

**Alison:** Very nice. What languages are you really comfortable in?

**Yuying:** I'm comfortable with Python, but C++ is definitely my strongest programming language. I've been working with
it professionally for over ten years, across [?] Google and Oracle.

**Alison:** Are you a Python user?

**Yuying:** Sure, especially for prototyping and performance analysis.

**Alison:** What are you building [the application] in?

**Yuying:** Python would be my primary application language, and SQL is another core strength of mine. For a project
like Pixeltable, I would be particularly comfortable working at the intersection of Python applications and
performance-critical database infrastructure.

**Alison:** I wanted to let you know too: we're currently beta testing a TypeScript SDK, in addition to our Python SDK.
Some people would like to avoid Python because of its performance for larger data processing, and we know TypeScript is
really popular among app developers. So it splits down the middle: people who want to develop TypeScript apps and people
who want to use Python, and we have both options now. We're looking for TypeScript developers to try it out, but it
sounds like you're comfortable in Python, which is great. And I guess now, with agents, you can probably use whatever
language you'd like.

[Alison asks about the application's architecture, users and models. Yuying's answers are omitted.]

## README.md (00:08)

**Alison:** Maybe we could walk through the Pixeltable README and the website. I could share my screen, and we'd love to
hear you talk out loud as you're reading it, especially through the lens of your current work on [the application]: the
README and maybe the first page of the docs. There are no right or wrong answers. It's more about what you're looking
for, what you see, what you're reading and what questions you have. That's really what I'm looking for in this call:
feedback on those elements from people who are working with similar frameworks and building projects that would use this
kind of functionality, whether or not they use Pixeltable. Does that sound okay?

**Yuying:** Sure, no problem.

[Alison's screen share doesn't reach Yuying. Alison posts the link to the GitHub repository in the chat, and Yuying
opens it and shares her own screen.]

**Yuying:** Pixeltable. So this is the GitHub for Pixeltable.

**Alison:** I'm going to stay quiet. Maybe you can scroll down from here in the README and read it out loud. I'm mainly
looking for you to talk out loud, keeping in mind what you're building, and think about the things you're seeing that
are good, bad, confusing. Any of that is really helpful for us right now.

**Yuying:** Got it. Let me start from the README. "Database ... orchestration." So the main focus is... And also
TypeScript. Interesting.

**Alison:** This example you're on, I'm just going to say it out loud for the transcript, is indexing a video catalog, I
believe. Is this what you're doing in [the application]?

**Yuying:** This is "Transcribe videos." I really love this approach. I think this video indexing example could be the
first step. The one thing that stands out to me is that you're treating model inference as part of the data schema
rather than a separate processing pipeline. I really like this abstraction. For [the application], this eliminates the
need to manually [?] ... ffmpeg processing. I have some questions about these.

**Alison:** I just want to make sure the screen has caught up with where you are: the place where it says `class
Videos(TableModel, name='videos')`. Is that where you have a question?

**Yuying:** Yes. This Videos table is very close to what I'm designing for [the application]. The audio and transcript
columns explicitly define a computation dependency graph, without requiring you to manage a separate workflow. When we
insert a video, does the row become visible immediately, or does the transaction wait until both audio extraction and
transcription finish?

**Alison:** When you're inserting a video, it waits until the UDF is able to execute before it's queryable. But once it
is, it's totally atomic: you can trust that once you've inserted and it's done, the row is complete. Say you had
preprocessing ahead of time. You take a video, you insert it, and a series of computed columns on a view of that video
table chunks it into audio segments of 20 or 30 seconds, for you to transcribe. The iterator runs and creates a view,
which is a table built on top of the parent table, with one row per audio segment. Then the computed columns start
executing, following a DAG that Pixeltable maintains for you, based on your table schema. So it extracts the audio from
those segments, you submit the audio to Whisper, and you see the transcripts right alongside each segment's row. It's
queryable once it's done executing. If you did a giant insert of 50 very large video files, you'd be limited by what's
executing locally, or, if you're using Pixeltable Cloud as a hosted backend, we can control how many workers you're
using, for example.

**Yuying:** Makes sense. So the table schema essentially defines the processing pipeline here. For [the application],
having the transcript alongside each segment is particularly useful, because we need timestamp-level retrieval rather
than returning an entire video. One thing I would suggest is illustrating the relationship: one parent video, multiple
segment rows, and computed transcripts and embeddings attached to each segment. That makes it much clearer to me.

**Alison:** Is this what you're building by hand right now for [the application]?

**Yuying:** Kind of, yes. We're building it by hand right now, in that kind of format.

**Alison:** Why wouldn't you use something like Pixeltable for this? What would give you pause, or stop you from using
it?

**Yuying:** That's essentially the infrastructure we're designing. But seeing how Pixeltable manages the computed
columns, iterators and dependency [?] tracking, I can see how it would significantly reduce the amount of infrastructure
we would need to implement ourselves. So it's not going to be an immediate blocker to adopting Pixeltable for the
prototype. What I would consider before committing to it for production would be scalability, execution control, query
[?] optimization and model lifecycle, things like that. I would prefer to prototype with Pixeltable and let actual
performance benchmarks determine whether I need additional customization.

**Alison:** You mentioned benchmarks. What are your performance requirements for this?

[Yuying lists the application's performance targets. The details are omitted.]

**Alison:** That's helpful. I don't know how far along you are in prototyping, but are you having to deal with API
failures or errors, at the row level, and how are you dealing with them right now?

**Yuying:** Failure handling is something we're designing for from the beginning. An important design decision is retry
granularity. For example, if a six-minute video contains 120 audio segments and segment 97 fails, we don't want to
recompute the previous 96 successful segments. Another reason Pixeltable interests me is that I would rather rely on
built-in dependency tracking and failure recovery than maintain custom retry orchestration. I'm curious how much of that
Pixeltable handles automatically at the moment.

**Alison:** Can you say specifically which parts of error handling in Pixeltable you want to know about?

**Yuying:** I was asking how Pixeltable handles errors inside computed columns and user-defined functions.

**Alison:** In Pixeltable, if you don't set anything for a computed column, the default for the `on_error` argument is
abort. So it defaults to ACID transactions completely: all or nothing. If you have an error, the whole column errors
out. But when you set up your schema, you can set `on_error` to ignore. Then it logs the errors and treats them like
data, so they're queryable: you can filter on them with where clauses, as in SQL. You mentioned retry granularity: you
can get pretty good granularity for retries with Pixeltable. You could retry based on certain types of errors you're
seeing, or a certain error message. And you can query on complex filters. For example, we have a design partner who
creates real estate trailers from real estate listing photos. Maybe your trailers are all erroring out when the photos
are too dark. I'm making up a silly example, but you could filter where this field is a nighttime field and where the
API gave this error, and recompute. So you can do targeted recompute. And all the errors are logged for you, as if they
were data.

**Yuying:** I got it. I think that would be a compelling feature. Treating errors as queryable data instead of just
operational logs is particularly interesting.

**Alison:** I think you're a great use case for this. People who are vibe coding apps, or who aren't developing real
apps in production like you are, may not have this top of mind. Based on the README you've read so far, it doesn't seem
like you got that exact message. Can you say more about what was top of mind for you when you think about error
handling, and how Pixeltable, or any tool, could help you with it? What would you hope for, or what would you build
yourself?

**Yuying:** For these errors, the top thing that comes to mind is that there's a messaging opportunity here. When I
initially read the README, my impression was that Pixeltable simplifies multimodal data processing and model
orchestration. What I didn't immediately understand was that it also solves a meaningful part of production failure
management. From my experience building database infrastructure, error handling is something I think about early. I'm
looking for transactional guarantees and recovery without unnecessary recomputation. What you've described allows me to
treat these failures as queryable data and selectively recompute them. I think that's a fundamentally different value
proposition from simply making model APIs easier to call. What I would recommend is adding a short section to this
README: configure a computed column with `on_error` ignore, and query failed computations using the error metadata. I
think even developers who aren't thinking about production reliability yet would benefit from seeing how little
additional code they need to make their applications recoverable.

**Alison:** That's a really good point. In your workflow, if you're developing [the application] for users and you're
experiencing errors, what is your ideal workflow for catching the errors you can, and not surfacing them to users in a
live app? What kind of guardrails are you hoping to build in?

[Yuying describes the application's planned error handling. The details are omitted.]

**Yuying:** What I particularly love about Pixeltable is that queryable errors and targeted recomputation could simplify
this workflow considerably. We wouldn't have to build an entirely separate system to reconcile processing failures with
database state.

**Alison:** So right now you're doing exactly that: reconciling these failures on the database side.

**Yuying:** Exactly, that's what we're building right now.

**Alison:** So it sounds like the operational side of what Pixeltable could offer would be a really valuable part of the
value prop. Am I hearing that right?

**Yuying:** In fact, the operational side might be Pixeltable's most compelling value proposition for me. Integrating
Hugging Face models, generating embeddings and building vector search interfaces are relatively straightforward, I
think. But we should emphasize...

**Alison:** So those parts are boilerplate for you: vector databases, calling the APIs. I'm sorry for interrupting.
Maybe you could continue and see if the rest makes sense to you, since you're still looking at the video example.

**Yuying:** About the video indexing example: what I really like is that you're defining two materialized views,
Sentences and Frames, on top of Videos. And here, about the search APIs...

**Alison:** So you're looking at the ML section now, and "When not to use Pixeltable."

**Yuying:** The points about analytical databases and exactly-once semantics make sense to me. I wouldn't expect
Pixeltable to replace a distributed data warehouse, or a workflow engine responsible for financial transactions. The
statement about controlling the exact data path gives me a little pause [?], though. Coming from a query optimization
background, I would like to understand which execution parameters developers can configure and which are abstracted
away.

And the FAQ now. Oh, here, now I got it. It answers several of my earlier questions, including error recovery, retries
and production deployment. I think it would be better to move some of these answers higher. The operational guarantees
are important enough to be part of the main value proposition, rather than something developers discover at the bottom
of the README.

**Alison:** You've mentioned retries a few times. Is that an important feature for you?

**Yuying:** Sure. Retries would be important, particularly because AI inference is both expensive and prone to transient
failures. But what matters to me isn't just having automatic retries; it's having intelligent, granular and observable
recovery. If we've successfully processed 119 [?] out of 120 audio segments, we only want to retry the failed segment.
We don't want to repeat the successful inference operations.

**Alison:** I'm just taking some notes. So that was something we buried the lede on in the README, at least as you were
scrolling down. Well, I don't want to put words in your mouth.

## Describing Pixeltable (00:39)

**Alison:** Maybe you could tell me what you thought Pixeltable was when we first joined this call, and walk me through
how you might describe Pixeltable now to a peer at Google.

**Yuying:** When we first joined the call, I thought of Pixeltable primarily as a multimodal database with integrated AI
model execution and vector search: essentially a convenient way to combine PostgreSQL, a vector database and machine
learning libraries. But after working through the README and discussing the execution semantics, my understanding has
changed quite a bit. If I were describing Pixeltable to a colleague at Google now, I would call it a declarative data
processing and orchestration system for multimodal workflows, built around database abstractions. What differentiates it
for me is the ability to treat computational failures as queryable data and selectively recompute affected results. My
initial perspective has now become that it also helps engineers make those applications reliable and maintainable in
production.

## Wrap-up (00:41)

[Alison arranges the payment for the interview.]

**Alison:** Would you be open to another call with our CTO, Marcel Kornacker? He's the creator of F1, and I think he'd
be really excited to get some one-on-one feedback from you.

**Yuying:** Sure. I would be happy to meet Marcel, and I think we could share our experience from Google as well.

**Alison:** I think you have similar backgrounds, and he'd love to understand [the application] better. He might be able
to brainstorm about features or other elements you could use if you were prototyping with Pixeltable, or things we could
do on our side to make Pixeltable a better fit.

**Yuying:** Absolutely.

**Alison:** Before I let you go: it seems like Pixeltable is a really great fit for [the application], and for other
applications you might be working on. Is there anything that would stop you from using Pixeltable right now?

**Yuying:** Let me think for a moment. Mostly nothing at this moment. I don't see anything that would stop me from using
Pixeltable for the initial prototype of [the application].

[Alison asks about restrictions at Google on the infrastructure for this kind of project. Yuying's answer is omitted.]

**Alison:** Thank you so much for your time. We sincerely appreciate it, and thanks for reaching out.

**Yuying:** Thank you. Our conversation has been a great help for me, and I've learned a lot about Pixeltable. I'll wait
for the next meeting with Marcel.

**Alison:** I'll send you a message on Discord or LinkedIn. What's your preferred channel: email, Discord?

**Yuying:** Email or Discord, both would be okay.

[Transcription ended after 00:46:03.]
