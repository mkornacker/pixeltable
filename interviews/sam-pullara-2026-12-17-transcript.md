# Sam / Marcel - Transcript

Dec 17, 2026, 15:00 PST. Participants: Marcel Kornacker, Sam Pullara.

Edited for reading from the machine-generated Google Meet transcript in the "Transcript" tab of
https://docs.google.com/document/d/1CA7D2jT2PpqawVhsR6jIkxPLodiTOUmXw09oXtGvuoc/edit, which labels Sam as "Fuller Room".
Filler words, false starts, repetitions and acknowledgments such as "okay" and "mhm" are removed, and sentences split by
an interruption are joined. Square brackets mark editorial notes, and "[?]" marks a guess at a garbled word.

README reviewed: `README.md` on GitHub, as merged by PR #2132: main of pixeltable/pixeltable, commit 98f067e7.

## The Remember When port (00:00)

[The transcription starts while Sam fetches a coffee.]

**Sam:** Fifteen minutes ago, I told my agent to port Remember When to Pixeltable. Let's see where we're at here. It did
run into an issue: it didn't automatically upgrade your Postgres, so that pooped out. I don't know how big a deal that
is, but it was annoying. Maybe an old version of the vector index was installed.

**Marcel:** That must be reasonably old, because we switched over. I forgot exactly when that was.

**Sam:** But I would have expected a migration to occur.

**Marcel:** It should have. That's a good point. We have migration code and migration tests, but maybe there's no vector
index there, which is obviously a shortcoming. By the way, I updated the skill [?] a few weeks ago with a whole bunch of
other changes, so it should work a lot better now. If you update both Pixeltable and the skill [?], that should work a
lot better.

I wanted you to test-drive our updated GitHub README and give me a stream-of-consciousness audio track of it. Then I
have four questions for you at the end, as a test.

**Sam:** I'll be quizzed.

[Sam joins the call from his other account to share his screen.]

## README.md (00:06)

**Marcel:** Read it.

**Sam:** I somehow landed on this site, Pixeltable. I don't remember why I clicked on it. It's in my bookmarks
somewhere.

**Marcel:** Outstanding. Pretend you've never seen this before. Read the README not in order, not from beginning to end,
but the way you would normally read it. When you normally read something, you skip around, you do whatever you want.
It's only about what the uninitiated reader would do.

**Sam:** The About says "The backend agents build with - Multimodal database, orchestration, and serving in one file."
That's a little awkward as the About.

[Sam reads the About text in the sidebar of the GitHub repository. A Wayback Machine snapshot from Nov 22 has the same
text. Marcel has since changed it.]

**Marcel:** Forget it, I need to fix that. I meant: scroll down.

**Sam:** I understand. I might as well be thorough here. Oh, man, I already starred [?] this. I must have seen it
before. "Database and orchestration system for generative AI and ML." Apache 2. I like that tests are failing right now.
That's questionable.

Lots of Python support. That's good, because I have computers that have random versions on them. "Declare your tables as
Python classes, with model calls and media transformations as computed columns. Pixeltable runs them as data arrives,
stores the results and serves them over HTTP." I don't think most people... but "serves them": on the web? As an API, as
a web API? Or this is just a little too...

**Marcel:** For the sake of the transcript: you're highlighting the "HTTP" at the top.

**Sam:** Oh, you don't get video as well.

**Marcel:** No, it's just easier for the transcript.

**Sam:** "What can I do with Pixeltable? Backends for generative AI apps: chat with your videos and documents, agents
with tools and memory, AI image and video generation, structured data from PDFs and scans, each served over HTTP from
one Python file." I would also highlight things like complex multimodal pipelines. You're talking about how you're an
orchestrator. I would mention pipelines in here, as something you would replace with this. "Dataset curation and evals."

"What is Pixeltable?" "Multi-user, transactional database management system." By default, it's local, though, right?

**Marcel:** I can't answer questions, because the normal user wouldn't be able to ask me.

**Sam:** Normally it's local, like I'm running it right now. It is multi-user in theory, but that's not the way I use it
out of the box. "Media and document column types": video, yes. I wonder: does it support other object stores, like
Google's and R2, that I might also be using? Assuming it can, I would change "S3" to "object stores," and then in
parentheses list the ones that are supported.

"Complex orchestration logic via computed columns and views": I like that, as long as I personally understand what a
computed column or view is. But for many people, this may be an introduction to the terms, as they may have never made a
computed column or view. Most people who use databases have probably only used static views, is my guess. There might be
additional understanding necessary.

"Add any transformation or API call as a user-defined function, aggregate or iterator." That's nice. Then you've got the
example here.

[Sam reads the code in the "What is Pixeltable" image.]

**Sam:** It makes a TableModel. I guess this is what it inherits from, and this is what you're going to call it. This is
a typed column. This is a computed column. Both of these are computed columns, I guess.

"What's included": "Integrations for all popular inference providers and Hugging Face models." It doesn't mention Google
on here, but maybe it's in the 21 more. I'll click on this, just to see. All the stuff I use is in here. And it's not
just cloud and model hubs [?], but local: Llama [?], Ollama. WhisperX, Whisper.

I wonder if people want to see coding agents specifically as integrations, from the other side. Coming from the coding
agent background, I'm going to quickly scroll up here and see if there's a skill. I don't see one, and it hasn't been
mentioned yet, so I don't know how to teach my agent... Oh, here we go, that's next. I jumped the gun a little bit.
"Document chunking, video and audio segmentation, video frame extraction." "The Pixeltable skill": nice. Cursor doesn't
exist anymore, but that's okay. I might swap that out with AG [?]. I would make sure that you're grabbing the agent of
the day, so Antigravity should probably be in that list now.

"Low-latency CLI." "UDFs/UDAs." You talked about UDFs before, but I don't know if that's great [?]. I'd have to look at
the UDF [documentation] to see what that is. I don't know if this includes custom ones. Maybe it does. I'm not sure.

"Similar to SQLAlchemy ... class-based table declarations." I'm familiar with that stuff. Great. I saw that you guys
started on a TypeScript SDK. That's good. Both those things. Someone might wonder: what do I do if all my stuff's
written in Rust now?

"Pixeltable syntax is very compact." Let's look at an example here. I expected... This is much longer than I [expected].
"Upload ... search." The Videos table. Whisper. All this makes sense. I import whisper, import uuid7. It's a little bit
of boilerplate that's going to be confusing. This was introduced out of nowhere: a primary key for this stuff. Why is
that necessary? "string_splitter," "frame_iterator."

CLIP. It says "base=Videos," I guess. I had this video table: it's got a video in there, it automatically extracts the
audio in MP3 format, and it also has a column with the entire transcript. One thing that people might wonder is: what
happens if there's an exception? We haven't really talked about that, like if it runs out of memory. "One row per
sentence of each." We have a splitter for sentences and a splitter for frames.

If we look at this, we have Sentences. We take the TableModel, the base table is Videos, we create an iterator,
string_splitter(Videos.transcript.text, separators='sentence'), and that gives us back an iterator. Ah. This is very
implicit, but okay. I guess that's something you just have to know about string_splitter. And it doesn't look like I can
name it, which makes me wonder: what if I have two string splitters?

An embedding index on the text. Iterate on the frames, also embed those. "Serve uploads and search": "We create a
service with handlers..." This is easy: you get an API for uploading videos. That's nice. Then search: that's the result
of a search, we order by how well it matches, [take] all those, do the same thing with frames, and then we list both of
them. I would probably wonder: what would be a nice way to combine those two? How do I find the very best match?

"Create the table structures and start the service." "schema update," "service update." ffmpeg has to be installed. Then
we add these in, to make sure they're there. Since it's all declarative, it'd be pretty cool if it could install stuff
for me, without me having to know what to install.

**Marcel:** For the sake of the transcript: you're highlighting the "pip install -U 'pixeltable[serve]'" and so on.

**Sam:** And I have a list of things that I have to have there for it to work. Without looking at this document each
time, how would I know that? It's awkward. Since it's all declarative anyway, it ought to be able to declaratively
install its dependencies somehow.

Uploads, transcript, curl, job status. That's cool. I understand all that stuff. "Indexing a PDF library": probably very
similar. I can scan through this now. Still, some of the tables had primary keys and some of them don't, and it's not
exactly clear what the primary [key is for].

**Marcel:** This one is a very similar example, but now for documents.

**Sam:** I got it. All these are indexing examples.

**Marcel:** Very similar.

**Sam:** "Why use Pixeltable to build Gen AI application services": "A minimal stack to own." "Just like Postgres...
Pixeltable ties together all the data infrastructure... transactional storage..." "The alternative is to have your
coding agent generate a large amount of glue code to connect a number of disparate infrastructure pieces." "Minimal
request latency through optimal parallelism."

"ML examples": "Ingest samples... Preprocess... Pre-label with models... Curate: filter on model scores and metadata...
Evaluate models... Freeze..." "Computed columns are automatically updated." Here it defines a new UDF called
rate_quality. That is some quality model, and this is an example of how to do that. Load the photos, train the
classifier.

"Why use Pixeltable for ML": "Automatic data lineage and observability." "Easy data sharing within a team." "Automatic
data and schema versioning." "When not to use Pixeltable": this isn't to replace Postgres. Good. It's not Snowflake.
That's understandable. That's pretty short.

**Marcel:** Not necessarily... it probably needs some work.

**Sam:** [Reads the FAQ.] You can run this, to an extent: you need to install some of the extensions for it to be used
[?]. One of the questions they might ask is: how do I use my subscription with this, and is that legal? You shouldn't,
and it probably isn't. Ah, here's one of my questions from above: "the whole insert fails and stores nothing." Very good
description.

**Marcel:** That's it.

## The port's performance (00:25)

**Sam:** This thing's working now. One thing I will say, and I can help you fix this: Pixeltable is extremely slow for
doing the work that Remember When does.

**Marcel:** What are we looking at? That's 16 rows. You built a backend with this thing, and it did some rows.

**Sam:** Let me see what it's using. All CPU? No, that was just for a moment there. Python is not even using all the
CPU.

**Marcel:** Whoa. Not a single one. Not even a percent of one.

**Sam:** What the heck is it doing?

**Marcel:** Good question.

**Sam:** No GPU usage either.

**Marcel:** If you can share the sources, it would be interesting to debug this and figure out why it's so slow. Should
be easy to figure out.

**Sam:** This should run on your Mac. Here, I'll show you. The native version does about 10,000 per minute or more. Let
me share this. What's your GitHub?

[Marcel spells his GitHub handle, and Sam shares the repository with him.]

**Marcel:** That's me. I'll take a look. We'll debug it. I'm sure there's some low-hanging fruit that we're missing.
Maybe we're not turning on the... Are you running Hugging Face models? Local Hugging Face models?

**Sam:** I don't know what it did. Let's take a look at the code that my agent wrote for you, after looking at
Pixeltable. We have a geocache UDF, a reverse geocode UDF. Nice.

**Marcel:** [Reading the code.] Init catalog... that's all in an init lock. Whoa, an init lock. Interesting, that's
wild. Then it does create_table. That's terrible. That's too bad. Maybe the new skill would get rid of this. It should
have used a class-based schema. When did you do this? Just now?

**Sam:** Yes, 45 minutes ago now.

**Marcel:** But I guess with an old...

**Sam:** It was sitting in the Pixeltable directory when I did it. No, it wasn't the skill. I just said: here's the
Pixeltable directory, build this.

**Marcel:** Not the skill. I would have to look at it in [detail].

**Sam:** Let's try. Let's see: install the Pixeltable skill and see if you would have built it [the same way].

## The four questions (00:30)

**Marcel:** While we're there: I have four questions. Of course, they're not going to work well on you, because you knew
it already. But the first one would be: how would you describe Pixeltable in three sentences or fewer?

**Sam:** Pixeltable helps your agents build multimodal pipelines.

**Marcel:** Can you think of anything you have worked on or might work on in the future, any project where you might use
Pixeltable?

**Sam:** This was an example: turning Remember When into an app.

**Marcel:** Sure. That was easy. What would keep you from using Pixeltable?

**Sam:** It needs to be faster.

[Sam and Marcel read the agent's output: with the skill installed, it reviews the port.]

**Sam:** "Use Pixeltable CLIP instead of custom CLIP code." "TableModel classes."

**Marcel:** "SQLite." I see. Maybe that's why: "Opens a second [?] SQLite file on every row."

**Sam:** No, it's going to be fast. That's going [well].

**Marcel:** That's pretty good. It came up with... The last question was: what was not answered in the README? You went
through it. You must have had a question.

**Sam:** The error stuff was at the very end, but that was one thing I noticed was missing at the beginning. There are
some definitions of things... if they were explained more naturally in English, with references to their real names,
like...

**Marcel:** Like what?

**Sam:** UDF, like...

**Marcel:** User-defined function.

**Sam:** Every function is user-defined, but what do you mean? Why is this... Maybe there's a better way to describe it,
like "if you need to do custom logic for your use case." That's what they're for, right? Custom processing for your
stuff. People need to know why they would look at the UDF documentation.

And the primary key stuff: it wasn't really explained why I would want that. Why isn't it the name of my video? How am I
supposed to find this? I don't even know what these UUIDs are. Why would I use them as the way to look something up? Am
I supposed to guess one?

**Marcel:** That's true.

## After the questions (00:33)

**Marcel:** It looks like part of why it's so slow is that it built it wrong. I think it came up with all of the things
that would definitely [?]...

**Sam:** Maybe now let's rewrite it using the skill stuff, but try and keep the same schema if possible. If not, we can
restart the...

**Marcel:** I don't think that's a good idea, because if it wants to use the same schema, it will then have to refer to
these UDFs and stuff that it already identified as being wrong. I think you want a schema redesign here.

**Sam:** [Reads the agent's plan.] "Wrong kind of iterator: view on photos instead." "Primary key for incremental sync."
"No string path or date string." It's going to go rebuild. [Reads more of the agent's output.] "No faces detected in
that photo." That's not working. It doesn't have the real location lookup either. I'll mess around with this. I'll keep
pushing to that repo that you have access to as I'm messing around with it. Maybe it can figure it out.

**Marcel:** I'm really interested in what it produces now.

**Sam:** But I don't think you'll get as fast as mine.

**Marcel:** No, I'm fairly certain it won't. But at least it should have a reasonable baseline, and then we can see
where else we have to shape up.

**Sam:** It should at least be using a lot of CPU.

**Marcel:** For sure. I think this was because it was opening a single file for every row. That's what it said. I'm sure
it did a whole bunch of crazy stuff. We'll fix it. I'll check back in.

**Sam:** Talk to you soon.

[Transcription ended after 00:42:13.]
