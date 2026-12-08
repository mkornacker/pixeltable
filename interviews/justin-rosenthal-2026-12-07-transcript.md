# Justin / Marcel - Transcript

Dec 7, 2026, 15:00 PST. Participants: Marcel Kornacker, Justin Rosenthal.

Edited for reading from the machine-generated Google Meet transcript in the "Transcript" tab of
https://docs.google.com/document/d/16mLY9TRh9h4fIkXnuGyTnMokZkeaBVk-_kiumS9hGuE/edit. Filler words, false starts,
repetitions and acknowledgments such as "okay" and "mhm" are removed, and sentences split by an interruption are joined.
Square brackets mark editorial notes, and "[?]" marks a guess at a garbled word.

READMEs reviewed: `README.md` and `readme-new-2.md` on the `readme` branch of mkornacker/pixeltable, commit 9c48d98f.

## Introductions (00:00)

**Justin:** Hey, Marcel. How are you?

**Marcel:** I'm good. Sorry I'm late. I was still making last-minute edits, for your benefit.

**Justin:** What have you been cooking up?

**Marcel:** We've been working on the service, obviously; that's most of it. And we're really focusing on online
applications. Initially we started out more ML-focused, with data curation [?] and so on, but then, using the
orchestration functionality, we started thinking more about online services: powering application backends that use Gen
AI in some form, which requires a lot of data plumbing. That's the thinking behind it.

**Justin:** Cool. So this is Pixeltable Cloud.

**Marcel:** A lot of it. Most of the functionality is actually in the core package, right? The cloud is a way of not
having to run it yourself, of scaling it and so forth.

**Justin:** Yeah, totally.

**Marcel:** I'd love to run you through our updated README: the initial one, and then the updated one. I'm trying to
assess what other gaps there are. Messaging is obviously critical, so it's good to get user thoughts on that.

**Justin:** Sounds great.

## The original README.md (00:01)

**Marcel:** You can just go to GitHub. We can start out with the existing README. I'll dump the link into the chat.
There we go. Oh, "only visible to you." I don't know why.

**Justin:** I got it.

**Marcel:** That's weird. That's just the regular one. It might be helpful for you to share your screen. Read whatever
you would read if you were by yourself, without me watching you.

**Justin:** Sounds good. This is the right spot. [Reads the title.] "The backend agents build with."

**Marcel:** Again, I'm going to ask you four questions at the end. Like I said, read whatever you want, in any order you
want, and skip whatever you want.

**Justin:** As if I was just landing on this.

**Marcel:** Exactly: what you would do if I wasn't watching you. And you can talk out loud. If you have questions, just
voice them. I'm not going to answer them, because I wouldn't be there.

**Justin:** "...serving in one file." Okay, this graphic is a lot. It looks like it does tons of stuff, and I'd probably
just skip over it. It's just too dense. "Declared tables, computed columns, and routes." So I basically define my
database in Python, but it also serves an API. Very cool. Okay, I can run it in a notebook, so it's totally
self-contained. So it's ORM-looking [?] decorators to define queries. And FastAPI is the wrapper that's actually serving
it. Cool. And summary is a standard OpenAI call. That's fun. Transcript: you can tell it to use Whisper. Where are all
these models coming from? I don't know. I guess OpenAI gives you access to Whisper, maybe. In any event, extract_audio
is a built-in. And then I'm going to send it a video and get the JSON results.

I'm wondering in my head what happens while it's doing all this work, before I actually get a full result. "Pixeltable
runs model calls concurrently, throttles..." That sounds cool. It does rate limiting. I wonder if I can set all those
values in the definition or not. "Why we built it": that's too much for me to read. "What you can build." Cool. "Start
from an example." "With a coding agent." These days I'd probably want Claude to just do it, to be honest.

All right, cool. I think the README was pretty helpful. The next thing I would most likely do is start slamming some of
these commands into my terminal, try an install, and maybe install the skill. And I'd probably want to replicate this
exact demo, because now I feel like I understand it. Or I think there was a quick start.

[Opens the quick start.] So now I'm in the real docs. Great. It looks like it's going to spit out boilerplate for me.
What's this going to do? [Reads the quick start.] What's a computed column with no models? I guess it's this uppercase.
Oh, and there's a summary, which is a built-in. What is excerpt? Oh, here I see a custom function. Okay, so these are
computed, all just local. And then if I get an API key, I can start using models. The migration schema diff looks like
Terraform, which is pretty slick. "Safe." I wonder what unsafe ends up doing. Cool. I still haven't done it. I'd
probably do this, maybe. I thought the other one was cooler. I might go straight to the one from the README and just try
giving it an API key, because I feel like that'll be fun to see. Having it do a substring is maybe not as interesting.
But this all looks cool.

Oh, wow, I have an assistant. I like that I can see the schema migration stuff in there, and that it's going to host
this API. I really like that I get the REST API on top of this database straight away. I like that the README told me I
get scalability, concurrency and rate limiting; that all sounds great. And reading through this, I didn't get a great
understanding of where and how I can run it. I see up here there's Cloud, but...

**Marcel:** Let's pause here. Like I said, I'll ask you four questions. The first one is "Describe Pixeltable," which is
not a question; it's just a prompt. Describe Pixeltable in three sentences or so.

**Justin:** A database that is much more capable than just storing data, with native model integrations, asynchronous
workflows, schema management, etc., all wrapped in an API automatically.

**Marcel:** Would you say that's based only on what you just read, or did you have some prior exposure?

**Justin:** I'm sure it's slightly tainted, but I do think a lot of that was apparent to me.

**Marcel:** Next one: can you think of an application, either one you've worked on in the past or one you're personally
interested in, that you might want to use Pixeltable for?

**Justin:** Gosh, a ton of stuff. Every use case that's "I need a side effect to happen after this occurs" is always
painful, because you have to glue stuff together, whenever you need a message queue or Temporal or something like that.
It makes me feel like this would help me. I question how complex these workflows can be: the code that runs when I need
to talk to other systems. Am I going to get jammed up because it can't do all the things I want to do, and am I going to
end up having to reach for those tools anyway? But for simple stuff like sentiment analysis, summary generation and
basic image analysis, it seems pretty clear that I would reach for it.

**Marcel:** What would keep you from using Pixeltable? I guess you just mentioned one thing.

**Justin:** Yeah. Obviously that'll be a big concern of mine. There are often tools where, if they don't do everything
you need, you end up needing an escape hatch, and then I have this whole other system. The point of using Pixeltable was
that I wouldn't need that, and it's like, damn it, there's this thing I need, and it can't do it, so now I need the
whole parallel stack. So there's that. And in these cases I always have concerns about the longevity of the company.
Obviously, when it's open source, I can run it myself, which makes me feel a lot better. But if I really want a hosted
solution and this thing might just go away one day, that would be a concern for me. But that's less on the technical
side.

**Marcel:** That makes sense. And what questions do you have that the README didn't answer?

**Justin:** A few things came up. Where are all these models? Which ones can I use? I guess it's just using my OpenAI
account. And I saw a handful of built-ins, like extract_audio, and I thought, "Oh, that's cool." What's all the other
sweet stuff I can do for free?

## readme-new-2.md (00:14)

**Marcel:** That's the original. Now on to README number two, which is an ongoing project. I'll dump it into the chat,
and we'll repeat the exercise.

**Justin:** "Database system for Gen AI." My first comment is already resolved: the thing that didn't do much for me.
Oh, I'm not sharing that. [Shares the new tab.] Yeah, the image with the slider is gone.

**Marcel:** Right.

**Justin:** "What is Pixeltable." "Multi-user, transactional database management system." I didn't call this out before,
but I like that it's up front now that it's transactional. "Media and document column types." I find this very
text-dense. I really like this content, but it's overwhelming: this big wall of text.

**Marcel:** Kind of like a wall.

**Justin:** "Complex orchestration logic." To me, again, my brain goes straight to Temporal and Inngest [?]: is it a
replacement for that? "Integrations for all popular inference providers." Sure. "Open source and free." Okay, got it.
"Why use Pixeltable to build Gen AI application services." That was a lot. It's a mouthful. "Automates the
undifferentiated data plumbing of your application that you don't like to deal with anyway, and gives you complete
control over the parts you do care about." I'd try to tone that down [?]. "Frees the user from having to create the
domain-agnostic data plumbing." This feels a bit overbearing, wording-wise. I think "gluing this crap together sucks,
it's really hard, and we've made it easy and it works" is what we're trying to get across. "Why use Pixeltable for ML."
"Automatic observability." "Computed columns record the recipe for a piece of..."

**Marcel:** This is the dataset curation side. You may not care.

**Justin:** "Gen AI application example: indexing a video database." "Pixeltable lets you create serving backends for
online applications that deal with media data." Okay, I'm creating a table with a video column. Great. I don't recognize
this, but that may just be because I'm not in this world. "Index sentences." "A materialized view that never needs a
refresh. Inserting a video adds its sentences, already embedded..." So the base is Videos. So it's a materialized view.
It's like a more complicated column, I guess, with indexes: string_splitter of the transcript column, separated by
sentence, and frame_iterator of the video. So this is how I define materialized views on top of a base table. "Serve
uploads and search." Okay, I'm familiar with FastAPI. Then I define a search, with an order by. So I'm defining a query
in code. "sorted(sentences + frames)." So, "uploads and search, by text and image." It returns both. Interesting. That's
cool. I guess if I searched for "cat", it would give me back both: whether somebody said "cat" or the image had a cat.

It's pretty sweet. Looking at this, I'm immediately thinking: please God, let Claude know the syntax for this. It's yet
another PromQL or something that I would have to know. Hopefully my agent can spit these out, and I can just say, "Write
me a search query that can find cats." [Reads "When not to use Pixeltable."] "You need a drop-in replacement for
Postgres." That tells me I can't necessarily interact with this thing through normal SQL. "Analytical database." Fine.
"You need to control the exact path of every byte." Okay. I don't know. It's interesting. There are things I like more
about this one, but I feel like the example from the other one was clearer for me.

**Marcel:** Good to know. Back to the questions. Describe Pixeltable in three sentences or thereabouts. Does this change
your perspective?

**Justin:** I don't think so. I would only add the word "transactional" to my description, because that was actually
called out, and it's a meaningful word to me. I do think that's important. Otherwise, this feels the same. I'd probably
put a little more emphasis on multimodal, because this hammers that home, particularly when you understand the combined
search: it really does all of these different things at the same time. But probably similar.

**Marcel:** The second one was: can you think of anything you've worked on in the past, or that you're interested in,
that would be a good fit for Pixeltable? Does this change your perspective on what you said earlier?

**Justin:** I don't think so. I don't think there was anything in here that dramatically shifts how I would think about
that. We had "When not to use," but I wouldn't have considered it for those use cases. So no, I don't think I changed my
mind on that.

**Marcel:** What would prevent you from using it, or give you second thoughts?

**Justin:** Honestly, I can't think of anything different.

**Marcel:** And anything that didn't get answered?

**Justin:** I did see the link to Cloud. It was buried in here again, same as before. TypeScript was interesting; maybe
I hadn't noticed that in the other one. And then the one question, the one thing I pointed out: how good are the agents
at writing this syntax?

**Marcel:** With the skill, very good. It's not too hard.

**Justin:** Great. That's what I would expect. There's clearly a ton of functionality in here, so how much of it am I
going to need to dig through, versus the agent telling me "I can do this for you" and spitting it out? And if I were
really evaluating it, and thought I was going to productionize this, I would have more questions about scalability.
What's actually going on under the hood here? What are the limitations? Is this a big, complex distributed system that I
need to run? If I were going to build a real production system on this, I'd like to know a bit more about the actual
architecture. Basically: prove to me it's not a toy, right?

**Marcel:** That makes sense. That's an unanswered question.

## Layout and the case for Pixeltable (00:27)

**Marcel:** About the first two parts, the wall of text: is there something in there you think we should drop? Or should
we just arrange it differently, maybe with little panels or something to break it up visually, so it's not so imposing?

**Justin:** At least something like bullets with just the headline, and the description...

**Marcel:** Like an expandable, collapsible thing?

**Justin:** Or at least indented below, so I can quickly scan the headlines. And I found a lot of the language in here
hard to grok.

**Marcel:** Too long.

**Justin:** It's just, the "domain-agnostic data plumbing" and the "undifferentiated data plumbing": it can probably
just be crisper. [Reads "Pixeltable schema semantics."] I'm realizing I didn't land on the quick start.

**Marcel:** I guess I have to put the quick start in there.

**Justin:** I landed there from the other one, which gave me a lot of other context, and I got to see the schema
migration stuff, which was pretty nice. If this was all I had done, I wouldn't even have been exposed to that.

**Marcel:** Regarding the why: people mentioned before that they would like it pointed out why they should be using
Pixeltable, as opposed to just bolting things together. Is that something you'd want?

**Justin:** Hell yeah. That's the main thing I'd probably care about if I'm landing on this README from somewhere,
because someone mentioned this thing or said to go look at it. I probably have a sense for what it's going to do, but
the main thing is: why bother with this tool?

**Marcel:** Aside from the long text, the first point is that it deals with the crap you hate to do anyway. The second
one is optimal parallelism: it knows the graph, and it can schedule things optimally. And the third one is operational
failures. If you had to maintain a separate vector index, you could forget to update it, or if you accidentally used the
wrong model, you'd contaminate your index. If you have a large system with a bunch of code all over the place, it's
pretty hard to guarantee these things. Is that a selling point? Would you care?

**Justin:** If I'm someone who's done that before and been bitten by it, then I'll care. Otherwise, I feel like you may
not really feel that pain. It's like someone telling you to take these vitamins instead of this medicine; that old
analogy. But anybody who has written these asynchronous workflows should know pretty quickly that they're not always
straightforward. Often it's very difficult to get transactionality: when I insert this row into my database, I also want
to put this thing in a queue, but there's no guarantee that I did both. The fact that this is all one transaction is
very Spanner-like [?], right? That's a hard property to get.

## Workflows and Temporal (00:32)

**Marcel:** Knowing what you know of the system, is there anything we should add that would win you over? What do you
think is important and should be pointed out earlier?

**Justin:** Do you have a sense of what most people are reaching for this for? Is it ML-heavy stuff? Do we think most
applications should be built on Pixeltable, or is there really a class of stuff that this is best for?

**Marcel:** One objection was: if I need to talk to some other service and I cannot express that through a user-defined
function, then I have to build a separate stack, right? That was your point.

**Justin:** Yes.

**Marcel:** The question is: what would be an example of such a service? If it's inference providers, or other things
where you send something and get something back, we're happy to handle that for you. You can create a UDF that talks to
anything you like, and we'll just call it until it's done. So that's not a hurdle. The question, as you pointed out, is:
which services have behavior that's complex enough not to fit that model, so that you'd reach for a separate stack?

**Justin:** And there may not be that many. In my head it was: can I write any code here that talks to Stripe and to
some blockchain and whatever else? Can I just write whatever and import as many packages as I want?

**Marcel:** The answer is yes.

**Justin:** Cool. I think that was my main question: can I just write any arbitrary logic here? And if so: a lot of the
workflow products are written with checkpointing along the way. You break things into little components, so that if it
fails at some point, it doesn't replay the whole thing. Is there a way to get that behavior? Or does my entire function
need to be idempotent, every single time?

**Marcel:** Oh, right. So you're talking about external services with state.

**Justin:** Yeah.

**Marcel:** Those are a little more difficult, I guess.

**Justin:** It's not an unsolved problem, but how clunky is it going to be to do it through here? Say I have a Temporal
flow that's 15 steps: I do this, then this, then this, then I talk to these services and wait for them all to come back.
If this is a Temporal replacement, can I do that easily?

**Marcel:** So basically Temporal.

**Justin:** But it doesn't have to be. The answer can be: this isn't a Temporal replacement. This is a different thing
altogether that does a lot more multimodal analysis, and if you have really complex business logic, continue using a
workflow product. I'm not trying to say yes or no, but I think that's an acceptable answer, if that's what the product
should be.

**Marcel:** Exactly. It's not a workflow product. It's not like Temporal, where it does checkpointing. Every row is a
data item, and it runs through. It does record errors: if you have errors along the way, it records them, and you can
recompute columns that had errors. But it's not meant to hang around in a queue and then retry like that.

**Justin:** So I keep my Temporal, but I use this for other things. If you save me a lot of pain on some stuff, but it
doesn't wholly replace that, that's okay. But when I read through these, it gives me workflow vibes, because you can
write these custom functions that get triggered when the database does a thing, and I'm like, oh cool, I do that all the
time. Can I just go do all sorts of code?

**Marcel:** I guess we have to be more specific. Cool. Well, thank you so much. Definitely helpful.

## Operational tables and a prenup project (00:37)

**Justin:** How are things going? I haven't really caught up with you guys in a while.

**Marcel:** Like I said, we're working on the cloud side. We're adding operational tables. Until now, our tables were
built for the data exploration side, which is more about versioning: every update is versioned. For operational tables
you don't need that; you just want to run them as quickly as possible. So we're making some changes under the covers
there. And we're designing it for agents, really. The CLI is very complete now. The skill is much updated and better, so
it's pretty accurate given some description. And because the description is concise (you have a schema, the
transformation steps are all just columns, and you can look at it and see how the pieces fit together), we think agents
have fewer things to get tripped up by, right? And it's type-checked, too. You run a checker, and it tells you that you
can rotate an image, but you cannot rotate a document. You can't hand a document to an image function. It tells you that
before you run anything, rather than it just being a bunch of bytes flying around.

**Justin:** Sounds good. I'm thinking of something I was working on recently with another portfolio company. They do
prenups. We were trying to do analysis on all these prenups: you have 50-page PDFs, and you need to OCR them, and then
try to dig all these various things out of the prenup clauses [?]. Does it have a spousal support section? Does it have
child care clauses? All this stuff. The way we built it, they have ingest, and it's a whole bunch of one-off LLM calls.
That could almost certainly be a Pixeltable table.

**Marcel:** Each one of them would be a computed column. They would just be side by side, JSON somewhere, etc.

**Justin:** So then the question for a team like that is: everything's in Neon Postgres, and there's existing
infrastructure to do stuff. Will I add another database to my system in order to get some of this behavior? I think
that's the key: is the juice worth the squeeze, to complicate the architecture and bring in a tool people don't know? I
feel like you need to be hitting a lot of pain to say, "Yeah, I want to just abstract that away," or "I do this so
often." That's not a super common thing for them; they're more about selling prenups. So this analysis was more of a
one-off tool. But if that was more of their core business and they were hitting this regularly, then maybe.

**Marcel:** And I guess they put the prenups in, and they have Neon or some other cloud RDBMS, which is the core of
their existing service.

**Justin:** Yeah. The prenups themselves end up in GCS, in a bucket, and Postgres has a bunch of metadata about them.

**Marcel:** Makes sense. Pixeltable is obviously also a transactional database system, so it would be a replacement.
Would you have any concerns using it for a greenfield project?

**Justin:** If you picked this up from the jump, then you're in a much better spot, assuming it has all the other
Postgres tooling and RDBMS things that people expect. Neon does a lot of amazing stuff with preview branches and that
sort of stuff. This company is pretty AI-pilled and automation-pilled, so every PR gets its own preview deployment with
its own preview branch in Neon. You can go click around and use the app, and when you merge it, it tears it all down.
There's no way they would do away with that.

**Marcel:** Makes sense. Or at least similar functionality, I'm assuming.

**Justin:** Yeah.

**Marcel:** Cool. Well, thank you. We ran over a little bit, but it's good.

## Wrap-up (00:43)

**Marcel:** What's new with you guys? Are you seeing people build software systems totally differently now? Do you see
wholesale replacement of data infrastructure, as in, "We're just going to roll everything ourselves now; we don't buy
anything anymore"?

**Justin:** Interesting question. Things are changing day by day, even the tools people are using. One of the companies
I'm with is asking whether they should just get rid of Linear. They used to do all their project tracking in it, and do
standup and go through Linear. Now everyone just has their boxes and their agents, and the agent has its own to-do list
or whatever, so do we need that stuff? But for the infrastructure that's operating it, I don't see people rolling their
own just yet, and I can't imagine we're that close to "build me a database." So I suspect picks and shovels are still
valuable. Core infrastructure isn't going away.

As far as process goes, a lot of people are starting to talk about code factories, implementing their own or trying to
buy one. I think Ramp Inspect [?] just hit the market. People want more and more automatic stuff: a bug was found, go
make a fix, with a human orchestrating so many things. But when it comes to what everything is built on, I haven't seen
much change. Most of the change I'm seeing is in the process by which code and applications get built, not necessarily
in what they're built upon, so far. So for these core primitives, I think the more the agents know how to build on them
and get good at it, the better.

**Marcel:** That makes sense. Oh, and by the way, Aaron was going to reach out. You saw the mention of the TypeScript
SDK. It's not rolled out yet, but we're about to, so we would love to get your feedback on that.

**Justin:** Sweet. Sounds good.

**Marcel:** Thank you so much. I'll do another iteration of the README, and hopefully I'll talk to David at some point.

**Justin:** David Watson, right?

**Marcel:** Yeah.

**Justin:** Sounds good. And Alec on our team is probably our strongest at TypeScript, if we want to pull him in to take
a peek.

**Marcel:** Yeah, that's a good idea. Thanks again.

**Justin:** Nice to see you.

**Marcel:** Happy Monday.

**Justin:** You too. Bye-bye.

[Transcription ended after 00:47:23.]
