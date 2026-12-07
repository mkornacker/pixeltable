# Randy / Marcel - Transcript

Dec 4, 2026, 08:59 PST. Participants: Marcel Kornacker, Randy Zwitch.

Edited for reading from the machine-generated Google Meet transcript in the "Transcript" tab of
https://docs.google.com/document/d/1tsEuVWGAmlZwUBZqyRGH2fyj6EWhQATwK_v-iek_Bvs/edit. Filler words, false starts,
repetitions and acknowledgments such as "okay" and "mhm" are removed, and sentences split by an interruption are
joined. Square brackets mark editorial notes, and "[?]" marks a guess at a garbled word.

READMEs reviewed: `README.md`, `readme7.md` and `readme-new-1.md` on the `readme` branch of mkornacker/pixeltable,
commit 5dd88098. In that commit, `readme-new-1.md` is called `readme2.md`.

## Introductions (00:00)

**Randy:** [The transcript starts mid-sentence.] As for me: Allison asked me whether I'd be interested in talking. I'm
in kind of a weird position right now: somewhat a failing small business owner, somewhat looking to get back into tech,
and possibly starting my own tech company. So I'm all over the place. Most of my career has been in data science:
machine learning, and large-scale data engineering with Hadoop and things like that. Once GPUs got more common in the
enterprise, around 2015 or 2016, I got really interested in GPUs, so I went over to developer relations and did a lot
of public talking about GPUs. Then I went to Streamlit. Are you familiar with Streamlit?

**Marcel:** I've never used it, but I'm familiar with it. And Snowflake bought it, right?

**Randy:** Yeah. I was an early employee at Streamlit, and Snowflake acquired us. Rather than continue on with
Snowflake, I started my own guitar company. It felt like a great idea in 2022, but I didn't assume the economy would
just keep going poorly. So that's where it puts me today: trying to figure out what I'm going to do, going back to
some technical thing. You're talking about databases: I'm actually writing a dataframe library, a database, but around
shared-memory architectures. Apple is the most recent, with Apple silicon sharing memory, and then of course the DGX
Spark from NVIDIA. We can talk about that stuff if you want. I don't know if there's a company that goes along with
what I'm doing right now, but I'm certainly going to find out.

**Marcel:** Good to know. How did you get into guitars? I'm assuming you were already into guitars and then decided to
start it as a business.

**Randy:** Yeah. I've been playing for 35 years or something at this point. I always worked on my own guitars, and I
was always handy, doing construction and things like that. It was funny: around 2019 my kids were little, and we just
needed somewhere to go. There was a guitar show in a big warehouse-type space, so we went to walk around, and my kids
said, "Oh, you should buy a bunch of parts," and I assembled a guitar. Then when Streamlit got acquired, I thought, if
I'm going to try to do this as a company, this is probably the best time. So I just kept going from there. I learned
CAD and all the digital manufacturing techniques, CNC machines and lasers and all that. It's been a lot of fun. It's
been a poor business.

**Marcel:** Interesting. I'm looking at the site right now. Do you basically custom build them, as in someone wants a
guitar and you make it?

**Randy:** Yeah. You can still get sued for having designs that are too close to other people's. So when people
approach me, I say: I will draw something in CAD for you if you can describe it, and we work like that. My guitars
tend to be very reminiscent of things, but they are not clones of anything.

**Marcel:** I see. Cool. And the economics of it are just not good, as in people don't want to pay?

**Randy:** A lot of things go along with it. Consumer sentiment is very low at this point. And most of my career is in
tech, and with LLMs, a lot of people there are like, "Oh geez, am I going to have a job in the next six weeks?" People
are just not spending money on most things.

**Marcel:** I guess that makes sense. The economy is in recession outside of tech, and AI in particular. Actually,
maybe it's mostly just AI, and everything else is not doing great.

Speaking of which: my goal is to let you browse two versions of our README at your own pace. You screen share and do
stream of consciousness. You don't have to read everything; just browse it the way you would if you stumbled upon it.
Then I'll have some questions at the end. The idea is to make it more consumable. I put the first one in the chat
panel.

## The original README.md (00:05)

**Randy:** I don't have any messages yet.

**Marcel:** Weird. Oh, is it because it's "only visible to you"? What the hell is this? Let me just do this again. Very
strange. Okay, now.

**Randy:** There you go. GitHub; certainly familiar with GitHub.

**Marcel:** Do you want to screen share?

**Randy:** Sure. [Shares his screen.] Do you want me to just go through this and comment?

**Marcel:** Yeah, the way you normally would. You don't have to read everything from beginning to end. Whatever you
would normally do if you ran into this yourself.

**Randy:** So the first thing that stands out to me... Since we were going to talk, I actually looked at what
Pixeltable was. What does "multimodal" refer to?

**Marcel:** By the way, when you voice questions, I'm not going to answer, because I just want to see where you get.
Any other user won't have me sitting next to them. But keep going; it's stream of consciousness.

**Randy:** So the first thing was just "multimodal". There are numerous types: analytics databases, relational
databases, transactional databases, graph databases and so on. So "multimodal" stands out to me: what is this? Then
Python: okay, everyone uses Python for AI apps. One thing that's interesting here: it says there's this database used
from Python, and the next thing is that you can build apps without writing scripts. Why would I use Python if I'm not
going to be writing scripts? That just stands out.

So we've got this interface here. Oh, that's moving on its own. To be honest, it's not really clear what this image is
trying to tell me. "Declare tables", okay. app.py, like a lot of apps. Insert a row. FastAPI, okay, makes sense.

When I look at this, I'm still not quite sure what kind of app I'm creating. Here, "Change the summary": the summary of
what? "Say the summaries are too long." "New uploads use the new prompt." So I guess you're trying to redo indexing or
something here.

[Reads "Why we built it": "Multimodal AI projects kept needing the same stack: a bucket, a metadata database..."] This
actually starts to answer more of the questions I had, so this could possibly be further up.

**Marcel:** I'm just commenting for the transcript: this is the "Why we built it" section.

**Randy:** So having the "Why we built it" section further up would be a little better, because it actually answers my
question of what multimodal is. I guess in this case you're talking about keeping all these systems that have various
types of data.

[Reads: "If you already use Pinecone, Postgres..."] "What you can build": I think this would be another section that
would be better further up. You get to the code section, or that animated GIF going back and forth, and it wasn't
really obvious what it was trying to tell me. But "What you can build", what kind of AI apps we're talking about here,
would be good further up, and this explains that. "Start from an example." "Where it runs": it runs in the cloud.

My immediate reaction to this would be: I would have to know that I have this problem first, as opposed to running
into this and saying, "Oh, this looks interesting to me." That's probably how I would explain this. Nothing really
stands out. What's a good example of this? Spotify Wrapped [?] is a good example. People talk about it: "Oh yeah, I
want to see it." It's self-explanatory; it's obvious why I would want to do it. Here, you really have to know that you
need a database before you even get into all this. In fact, I think it's a little confusing, because you're talking
about apps, but it's a database, right? So it's not clear: am I using Pixeltable to build apps, or do I want Pixeltable
because it's a data storage medium? It's not really clear which, or maybe it's both. I don't know.

**Marcel:** That's good. We can stop here; I have a few questions. Again, I'm not looking for a particular answer; I
just want your reflection. Then I'll show you a new README, and again you can read it at your own pace, in whichever
section and order you want. Then I'll ask whether it changes your answers. First: explain Pixeltable in three
sentences, or fewer, or more.

**Randy:** Pixeltable appears to be coordinating a bunch of different data sources and keeping them all in sync with
one another. It doesn't appear to matter where it runs: you have your own cloud, but you can run it in other places as
well, and S3, which you'd expect. Transcription: this appears to be very much about data searching. It seems like an
input to a bigger system. It doesn't seem like its own system. If I use my own experience: it's not the CAD software
itself, but more like how to look up the specs for a bolt. It seems to be that sort of thing: you're trying to
organize information. This isn't the app itself, but rather a way to surface all the information.

**Marcel:** Can you think of an application that you have worked on, or that is of interest to you, that you would or
could use Pixeltable for?

**Randy:** Well, that's the question you haven't answered, so I don't know. Is the point of this that it's a database,
or that you create apps? Or are you going to not answer?

**Marcel:** There's no right or wrong answer. I just want your reflection. So basically, you're not sure.

**Randy:** I'm not sure, because with the references to S3 and Postgres and all these other things, it strikes me as a
database. And there are any number of questions I have: why wouldn't I use bare Postgres? Why not use DuckDB [?]? Who
knows.

**Marcel:** I'm going to skip the next question. The fourth one is: what questions didn't get answered?

**Randy:** That's my main question. When I arrive on this, it seems like I have to know that this is the solution to
my problem, as opposed to having a problem and then asking whether something like this exists. "Build AI apps on
video": it's not really clear to me. Again, when you're talking about building AI apps, does Pixeltable build apps, or
is it structuring my data so that I can use something else to build apps? That's my biggest question.

## readme7.md (00:16)

**Marcel:** That makes sense. Let's move on to the next one. Let's go with this one here. Again, it's in the chat.

**Randy:** Oh, sorry, I'll share this tab instead.

**Marcel:** Again, read whatever you want. Stream of consciousness, no direction. You can pretend I'm here, but keep in
mind that I can't answer questions.

**Randy:** "Database system for Gen AI." Right off the bat, that answers my previous question of what this is: it's a
database for applications. [Reads the comparison with Postgres.] "File paths." I think this also answers a good
question of mine: what am I trying to do, what am I using this for? It's highlighting that this is not another Impala,
I guess, is a good way to put it. This is not just another engine. You're not competing with Redshift and all that
other stuff; rather, this is purpose-built. It's not purpose-built to be an analytical database or a transactional
relational database. It's got a specific use, so that's good to know.

I'm still missing the why, though. I don't see what problem this solves. It kind of has a stored procedure vibe, right?
You have these models and you want to keep them up to date. Why, and why a relational database, isn't so obvious from
this.

"Scoring images in bulk." Okay, so this is torch. It stands out to me: why not GPUs? I don't know how you're doing the
scoring, but if I'm already going to be dropping into torch, why not use the infrastructure I have there? "Retraining."
I'm still missing the why. I'm someone who uses agents and lets them run wild on my whole desktop, and they already
seem to know how to deal with relational databases and GPUs and things like that. So I'm not quite sure what problem
this solves off the bat. Maybe I'm not the target audience, I don't know. It's just the why of this. Agents can run
wild and delete your hard drive; even something as simple as that could say: this is a contained environment for your
corporate data, or for security. It's not clear to me why an agent couldn't just index some of these things.

The same thing here: if you're already wrapping all of this, what if I want to use something else? It's putting things
together. It actually reminds me of the web frameworks: you had Django, which is batteries included, and then you
had... what's the other one, Flask, which has nothing included. Is this trying to be like Django? Instead of giving you
free range, it's putting these tools together.

But I don't have this problem. Now that I know this exists, maybe I'll have the problem in the future, but nothing
stands out to me where I have this problem and would immediately reach for Pixeltable over any other database
structure.

**Marcel:** Going back to the questions: I asked you to explain Pixeltable in three sentences. Does this change your
answer?

**Randy:** Yeah. It's much clearer now that it's a database, and it appears to be a database that you're defining, for
lack of a better word, stored procedures for. You have these models, or you're rescoring images, or you're doing
something, and the whole point is that it will continue to do this. So that does make it a bit more obvious, I think.

**Marcel:** And again, can you think of an application that you worked on or would want to work on?

**Randy:** I can't. This again gets to one of those things: what improvement is this over S3? If I have all my images in
one place, is the overhead of a relational database something I want? I don't know. I don't tend to do a lot of work at
the enterprise level, where you may want audit trails and such. So I can't really think of why I'd want them bundled
together, as opposed to using Hugging Face directly, or opening a Jupyter notebook, or anything else.

**Marcel:** That partially answers the next one: what would keep you from using it? You mentioned that you think there
might be overhead; that's one aspect.

**Randy:** I think the bigger thing is this: if I'm starting a greenfield project and I start working with an LLM, it's
already going to start building and suggesting technologies. So do I want Postgres-flavored stuff? Do I want it to be
only torch, or only Pillow, or only Python? Any number of things. Like I said, I go back to the Django model. It's
constraints, and some people like that: these are the constraints I'm using, and I'm building with this framework. And
some people want to plug in all the bits themselves. I tend to be the latter: plug in all the bits and see how they
work. So I'm not sure how I would use this.

**Marcel:** And what questions didn't get answered?

**Randy:** The question that still doesn't get answered, and I might have the wrong terminology: other than the stored
procedure aspect of constantly recalculating or rescoring things, why wouldn't I use something like Airflow or dbt, if
I wanted to point to an S3 bucket and constantly classify images or something? It's still not clear to me what I want a
database for, since I think of databases for joins and such, especially Postgres. I think about it from an analytics
perspective or a transactional perspective. These feel like data frames or even just naked arrays to me. They don't
seem like tables per se. So I don't really get what I would use this for.

## readme-new-1.md (00:27)

**Marcel:** Makes sense. Let me give you the last one. Again, in the chat. Here it is. Look at that, and block out
everything you've seen so far.

**Randy:** Let's share this. "Multi-user database management system." Okay. It's video. This example is a lot better,
in the sense that in some ways I don't even need the code. The steps are super helpful here: it's about extracting the
information out of the data you have. If you just stored a video as a binary column in Postgres, you wouldn't be able
to see anything. This adds more information: you store your videos in the database, then they get transcribed. You have
the sentences. You can look up the sentences later, or you can find the images that are attached: the image that was
showing when that sentence was said. So that makes more sense.

This is not a question that's unanswered, just a comment: what if I don't want to use FastAPI? I haven't used it that
much, so maybe I do, maybe I don't.

"Extracts and indexes." This does highlight a bit more why I would want this to be in a relational database: the
indexing part makes sense. "And then you just write plain FastAPI." Okay.

"Why should I use Pixeltable? No more glue code." I don't know if I believe this. It sounds like you're still doing the
same thing; it's just in one place. You still need models and everything going in there. [Reads the two glue code
bullets.] It's not clear that these are two different points; I think the second is just a subpoint of the first.
"Guardrails for agents": okay, this goes back to what I was saying before. "Operational integrity": so this is more of
an enterprise thing, or at least more rigorous than a one-off data science project.

This gives more information about what I would do. I'm still not so clear about where the models start fitting in. I
come from a credit card marketing and database marketing background as well. I would build mostly logistic regression
models, and we would have them running in stored procedures for credit scoring. So I get that. But when you say there's
no glue code, I feel like making those models work with the things is inherently glue code.

But this is at least clearer about what the point of Pixeltable is: a purpose-built system for dealing with mostly
unstructured data, such as images, videos and audio, and generating more metadata from it. So I do think this one
explains it a bit better.

**Marcel:** Going back to the questions again: does this change your answer to the first one, describe Pixeltable in
three sentences? I guess you did that.

**Randy:** Yeah. In this case: generating metadata about heterogeneous data types. What's still not clear to me is why
Gen AI is involved. Everything has Gen AI, but if I asked an LLM to categorize images, it wouldn't need to be in a
database. I guess where the output of that goes is perhaps where the relational database comes in.

**Marcel:** And again, can you think of an application you've worked on or would want to work on that you would use
Pixeltable for?

**Randy:** Specifically, no, if only because I don't spend a lot of time thinking about image processing, video
processing or audio processing. I'm much more into numeric processing: linear algebra and that sort of stuff. I'm much
more of a lower-level programmer, not as much about user-facing things. So personally, I don't see something I would
use this for in the immediate future.

**Marcel:** And what would keep you from using it?

**Randy:** The same tinkerer's dilemma I talked about. Do I want to start off with everything up front, or do I want to
ease my way into it? This highlights that it's all supposed to work together, that it is defined for you, and I tend
to be one of those graybeard engineers who want to do it the way I want to do it.

**Marcel:** And what questions didn't get answered?

**Randy:** For me it's still unclear why. You can say "removing glue code", but it's still not clear to me why you'd run
this, why you wouldn't use a data orchestration tool like dbt or Airflow instead of keeping it inside a database. They
can write to databases just like anything else. Maybe I'm overindexing on how I know Postgres works, but do I want to
keep the business logic inside Postgres, versus any other way? I still don't have an answer for that.

## Marcel answers the open questions (00:36)

**Marcel:** That makes sense. That's all I have.

**Randy:** I'll stop sharing here.

**Marcel:** Thanks again. I'm happy to fill in some of the questions you voiced. I'll take your responses, go back to
the drawing board a little, and overhaul the README. And let's see whether answering the questions the README didn't
answer resonates.

One question was: why would I even do this inside the database, as opposed to outside, via an orchestration system?
Gen AI is used here as a proxy for complicated transformations that often dominate your workload in terms of total
runtime, that can fail, and that generate data you often can't store easily, data that's not just an integer. So,
three characteristics.

Combining the orchestration part with the transactional data part matters because if you have a separate
orchestration system that writes data into various places, you are now responsible for keeping those places in sync.
Say you update an external index: what if the update fails between your initial data write and the index write? Now
you have an application where you say, "I have five different pieces of data, and I don't know if they all reflect the
same semantic information," and you need to deal with that in the application. A database system gives you atomicity:
you know what you have. That's one thing.

By the way, feel free to tell me whether that makes sense to you, or whether you're like, "I don't care," or "why
should I care?"

For the data exploration side: you now have a schema that shows you all the data transformations, so you can go back
later. Say you have a bunch of scripts and a bunch of data sitting around on your hard drive, and four weeks later you
come back and ask, "What is this data?" You have to look through the scripts and try to figure out how they relate.
Here you have lineage. You can see the columns and the transformations: here's an audio file, and the audio file is
whatever came out of the video. These things go together. You also have data versioning: I put another thousand videos
in there yesterday, and you can see the data versions as well. So you have a trail where you can see what came from
where.

Another aspect is complex transformations. Say you have documents or videos, which you don't deal with, but say you
did. Often you want to do something with the parts: you need to chunk the documents, or get the frames out of the
video. In Pixeltable that's just a declared view, and it's kept in sync automatically. You insert a new video, and it
automatically does the frame extraction and the indexing of the frames, and you don't have to think, "I have 10 pieces
that all depend on this video. What is the state of these 10 pieces?" That's the glue you would normally write by
hand.

And media data that's generated or consumed can go into object stores, into buckets, or come from buckets, and you
don't need to deal with the mechanics of the data movement, all these things.

**Randy:** This is not a loaded question. Now that I'm thinking about this more as unstructured data and searching
through things, it strikes me as something like Palantir, where you're trying to distill information. Obviously it's
open versus closed. Is that a weird comparison?

**Marcel:** I've never used Palantir, so I don't know exactly what they do, but I'm assuming that's much more of an
exploratory setup. Here the idea is really: say you're building an app backend. One example: someone we work with is
doing a service for realtors. Realtors can upload images of a house they want to sell, and the service builds a video
via Gen AI that gets hosted on their site, so the realtor can point to it. They take the images and turn them, through
panning and zooming, into moving pieces of video, then stitch them together, put a narration on top, and use a
text-to-speech model to turn the narration into actual audio. So there's a multi-step media generation pipeline that
you can map easily onto a Pixeltable table, or a sequence of tables, and then turn easily into a serving backend. Like
I said, no glue code, in the sense that you don't have to deal with the data movement pieces, or with "I have a still
image, now I need to turn it into a 3-second video that does panning, and now I need to plug them together." The
mechanics of that are done for you, but you still decide on the business logic, and then you can spin up a service
easily. So this is probably not what Palantir does, is my guess.

**Randy:** So it's not for surfacing insight per se. Rather, I know I have videos coming in, and I have a consistent set
of outputs I want to produce. To your point: I input 100 images, I want a video out, and I don't want to deal with the
mechanics of that.

**Marcel:** Exactly. And of course you can also serve insights. A database, like you said, has indexing; you can just
put an index on it. A lot of services work this way: say you're a company that sells video analytics, your users upload
videos, and you have a fixed set of analytic outputs that often need things like frame extraction, or running an LLM on
some key frames. All of these things are still, in a sense, a database.

When you think about analytic databases, you use SQL to put your data in and get it out; your entire workload is
described by SQL. When you're doing stuff with Gen AI, that often involves putting new things together: generating
images, generating videos, or taking an image, putting it into an omni model and asking things about the image. Those
things are not really handled by analytic databases and SQL. There's an aspect of Gen AI where there's data creation,
and it can fail: a call can fail, and Pixeltable records the state of that. If you use an orchestration system, the
trace information about what you did is separate from the data. Say you uploaded a thousand images, you have a complex
pipeline, and 10 failed at various stages of the pipeline. How do you find them and rerun what failed? Not easy,
because you need to keep track of all of these pieces of information and figure out how to rerun only the pieces that
failed. Your typical orchestration pipeline takes one input, goes through a fixed set of steps, and then you're done.
Here you have a system where the data and the data about the data generation are kept in the same system, and you can
query it. You can go back later and ask Pixeltable which of your thousand images failed. So that's a very long-winded
answer to why there's an advantage to having the orchestration side and the data side know about each other.

**Randy:** No, I actually see the benefit now. In fact, I can think of an application I would use this for.

**Marcel:** That's good.

**Randy:** How you get that into the README will be interesting, I guess. But no, I get it. Like I said, a lot of my
questions are that cynical-engineer sort of thing: if I'm deciding between the two, what if I want to bring my own
tools? What if I don't want to use Python? What if I don't want to do X, Y and Z? But I understand what you're saying:
all of the information gets attached via the relational database. So this run is out of date; I'm creating a view on
top of this, so it's always updated, and then I'm serving it somewhere. So yeah, I get it.

**Marcel:** What application did you say you can think of?

**Randy:** To learn about guitar building, I spent hours, days, watching YouTube. That's a perfect example: I swear I've
seen somebody do this repair or this technique, but there are 100 hours there.

**Marcel:** Where?

**Randy:** Where is it? I just want the snippet where he's showing how to sharpen this obscure tool, or build an obscure
tool. So: have all of the people I respect in the guitar-building community, all of their YouTube videos, in one
system, and ask, "What's the best way to inlay pearl?" and get the choices back: here are the best five snippets, no
more than 10 minutes each. Otherwise you can say, "Oh, it starts right here," but it's seven hours long. So I could see
having an application like that, where you're indexing through and saying, "I've seen this before, but I don't know
where it exists."

**Marcel:** Makes sense. So, a typical media indexing application.

**Randy:** Yeah, a search engine type of thing.

## What you gain and what you give up (00:48)

**Marcel:** That makes sense. Thank you so much; that was extremely helpful. I agree those are questions the README
should really answer, because everybody will have them: I know technology roughly, so what are the boundaries? What do
I gain when I use this, and what do I give up? I think the answer is that it's similar to using a relational database
system. You gain semantic simplicity: you do an update to five different pieces, and you know they're all there. You
don't need to check afterwards.

You give up things like "I want to use my own B-tree index package." Well, you can't; it's integrated into the system.
You're not going to be able to say, "I want to use Pinecone for vector indexing." We give you vector indexing, and you
don't think about it. But you don't give up "I want to use this model for this image index and this other
model for that other image index." You can bring any model you want. One thing we didn't point out is user-defined
functions: you can bring any piece of logic as your own UDF, including models and embedding models, and then use them
in an index. So from a business logic perspective, it's not constraining you. Only the data plumbing pieces are given to
you, and you have no control over them. But that's the part where we're saying you don't want to control it, because
we're doing the atomicity part.

**Randy:** Well, I think that's actually a really great message: leaning heavily into "we're doing the parts that you
don't want to do." Yes, you could bring your own B-tree index, but you probably don't need to. If you really needed to
do that, you would know that you don't need to use our tool.

**Marcel:** Exactly. If you need that level of control.

**Randy:** We're telling you that we're trying to get rid of the annoying parts, the parts that are not a
differentiation. We're trying to build a system that gets all this stuff out of the way for most people.

**Marcel:** That's actually a good point, and much more on the nose. That's exactly true. That's exactly the tradeoff
you need to know you want to make. If you need to control all of this, don't use Pixeltable. That's maybe another
aspect of when not to use Pixeltable: if you really need to control how every byte of data travels, you don't want to
use it. That's a good point. Outstanding. Thank you so much, definitely very helpful. I would love to touch base again
in not too long, like a few weeks, and do a rerun to see how it resonates then.

**Randy:** Yeah, I enjoyed this conversation, so I'd love to see how this evolves.

**Marcel:** That would be great. Randy, thank you. Oh, and by the way: Allison sent me your blog, and I noticed that I
had independently bookmarked, and not yet read, your Transformers from scratch post. I discovered it a while ago and
have been meaning to read it.

**Randy:** All right. Well, if there's nothing else, have a lovely day.

**Marcel:** Same to you, and I'll reach out again. Thanks again. Happy Friday. Bye.

**Randy:** Take care.

[Transcription ended after 00:53:38.]
