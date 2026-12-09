# Brandon Rohrer // Marcel re: Pixeltable - Transcript

Dec 9, 2026, 09:00 PST. Participants: Marcel Kornacker, Brandon Rohrer.

Edited for reading from the machine-generated Google Meet transcript in the "Transcript" tab of
https://docs.google.com/document/d/1yqTZ2y5oLeoAgkYTwb2UQUhx7T_ZIrT5wvd7RdwerRU/edit. Filler words, false starts,
repetitions and acknowledgments such as "okay" and "mhm" are removed, and sentences split by an interruption are joined.
Square brackets mark editorial notes, and "[?]" marks a guess at a garbled word.

READMEs reviewed: `README.md` and `readme-new-3.md` on the `readme` branch of mkornacker/pixeltable, commit eb58b522.

## Introductions (00:00)

**Marcel:** Hello. Hey, Brandon.

**Brandon:** Hi, Marcel [?]. Good to meet you.

**Marcel:** Good to meet you, too. Let me see: transcribing. Excellent, we got a transcript. Well, I'm happy Alison
managed to connect us. I wanted to tell you that I saw your blog, and I realized that I have bookmarked, and not yet
gotten around to reading, your... what was it? "Transformers from Scratch." I discovered that independently some time
ago, and I'm like, "Hey, I've seen this before." So, good to meet you.

**Brandon:** Oh, that's wonderful. It's a lengthy one, so it can take a little bit of doing. But I am flattered that
you've come across it. I was doing some reading on some of the work that you've done, and it's really impressive. So
it's really an honor to meet you. And I have a ton of trust in Alison. So when she said, "You have to talk to Marcel," I
was like, great, sign me up.

**Marcel:** Well, thank you. That's fantastic. Let's do a quick round of intros; I guess that's probably helpful. I can
start. I'm a database internals person. PhD at Berkeley. I was at Google from 2003 to 2010, mostly working on data
infrastructure, also their internal system called F1. I was the tech lead of the query engine side of that in the
beginning. Then I joined Cloudera and started a project there called Apache Impala, a scale-out SQL engine, back in the
Hadoop days, and also co-created the Parquet file format. Then I started Pixeltable as a personal project four years
ago, in response to talking to some computer vision people. So that was pre-LLM mania. That motivated it, and then we
formed a company in 2023, and that's where we are today. So basically, Pixeltable is taking my database background but
looking at it through the lens of Gen AI and ML.

**Brandon:** Wonderful. I took a moment to glance at the GitHub repository and at the website to get a sense, and I have
lots of fun follow-up questions, which I will table for later. I got my start in robotics, actually. But the common
thread has been the ability to interpret data that could be messy, learn from it, and then use it and store it
efficiently. Over the years, that looked like doing computational methods research and algorithms research at a national
lab, and then jumping on the data science bandwagon in 2013 and doing a kind of rotating residency at a number of
different companies since then. The work has transitioned over time from how we do this in a sandbox to how we do this
at scale. So my titles drifted from data science to machine learning engineer, and now I'm elbows-deep in pipelines and
orchestration. But the common theme is still: you can never forget about where the data came from and what it means. And
different data has different requirements when it comes to storing it efficiently and accessing it efficiently. That's
why I was really excited to see that Pixeltable was inspired by "Hey, not all data looks like a short piece of text. How
do we handle this?"

## The original README.md (00:04)

**Marcel:** That's great. So you're a practitioner and data engineer; that's what I'm hearing. The goal for me for this
conversation is to evaluate our messaging, in a sense. I was going to let you read through the existing README, with me
just observing. You already did, but pretend you hadn't read it, and now you're reading it as you would normally. So
don't do me the favor of reading it from beginning to end if that's not what you would do. Just read whatever, and skip
over whatever you would normally skip over, however you normally discover information. Then I'll ask you a few
questions, and then we'll do the same with a different README version, and I'll ask you the same questions again. The
idea being: can we communicate what Pixeltable is? It's slightly complicated, and we feel like we need to do a better
job there.

**Brandon:** I will be happy to. Would you like me to share my screen while I pull it up?

**Marcel:** Yeah, exactly. Just go to the GitHub and do that. And if you have questions, feel free to voice them. I'm
just not going to answer them, because obviously we're pretending that you're a user discovering Pixeltable on your own.

**Brandon:** I will be happy to do that, and I'll say some of them out loud, because that's often how I process, too.
[Shares his screen.] Is that coming through on your end?

**Marcel:** Yep. Got it.

**Brandon:** Great. So I come up here and scan the top-level directories, for one, to get a sense, and also to get a
sense of what tools were used to make it, just for a flavor. "Search indices" is interesting to me. [Looks at the
animation.] This communicates spaghetti mess, and then something very organized. So, not even absorbing this too much,
but yes: spaghetti mess, and this is one, very tight. I don't know what all the pieces mean yet. So, scrolling down.
"10-minute tour": mentally flagging that for going down the next level. Scanning the top-level organization: "What it
looks like," "what we built," "what you can build," "start from an example," "where," "contributing." Thinking about
personal use and use at a company [?] simultaneously. Love that there's an example. I'll come back and digest it later.
It's nice to get the imagination going. "Why we built it." Like this: "The trouble is in between." Problem, solution,
solution. I like the structure. It's a lot to digest, so I would probably skip it for a first skim, but the length of it
communicates that there's a lot of thought in the detail, which I love. And just cherry-picking: "Call models": usually
a job; "computed columns with stored results" [?]. It looks like that's specified at a high level instead of defined.
I'm imagining there's no specifying [?] EC2 instances and parameters and things like that, but that's just supposition.
And then jumping back up here. Wow, I love the "What it looks like." Very concrete. So, in Python, top-level, high-level
calls create a thing: class Videos. I think this means the table of videos.

[Marcel says that the audio sounds underwater, and Brandon speaks up.]

**Brandon:** So, looking at this example: the syntax isn't immediately obvious to me, so I'm flagging it to come back
to. But all of this looks like specifying high-level pieces. It gets neatly assembled behind the scenes, and then also
served using a bunch of machinery that's behind the scenes. A question that comes to mind: if I need to get behind the
scenes and play with it, can I, or is that not allowed? But also, it sure would be nice to spin up a prototype without
having to think about all of that. And then jumping back down here to revisit. What was not immediately obvious is that
this is not an AI tool itself, but it is a tool that AI agents can use well, because of the nature of the interface. It
doesn't require a lot of context to hold it all in the agent's memory and reason about it and make changes to it, which
is one of the real weaknesses, or real challenges, of working with agents. So my take is: yes, this is something agents
can build with, but that actually wasn't the problem it was originally built to solve. This is just a really nice thing
it can do, but it can do other things as well. I would like to come back here and dig just a little deeper. So: "...file
references and computed results in the same row." Oh, this sounds so convenient. That's very appealing. "Embedding
index," in my table: when I see this, I just imagine all the behind-the-scenes work that goes on there. And it makes me
think I would want to understand what happens, and its limitations, better before leaning on it too heavily. But also,
wow, so nice to be able to offload that.

**Marcel:** I'm just inserting this for the transcript: when you said "appealing," this was the row in "Why we built it"
called "Explore and query the results." I'm adding that for reference. And by the way, feel free to stop at any point.
You don't have to keep going through this; just do as you would normally, if you were here on your own.

**Brandon:** I think this is a natural stopping point. At this point, I would go deeper and maybe walk through an
example or two to see what it looks like in practice, but at least I felt like that gave me a sense of where it was and
where it fits in the tool space.

**Marcel:** Great. Thanks for taking the time. And now my questions. The first one is not really a question: explain
Pixeltable in three sentences, or briefly.

**Brandon:** Pixeltable is an abstraction that covers some pretty complex tools, like the backend database,
orchestration, how it gets connected and then how it gets served, so that you can specify it with a short file rather
than [building] all of that up from scratch with a lot of different languages and interfaces.

**Marcel:** Can you think of an application that you have worked on in the past, or that is of interest to you, that you
could or might want to use Pixeltable for?

**Brandon:** One that comes to mind: I happen to work at Patreon, and we work with posts that are multimedia, that have
videos, audio, images, and some of them are long-form text, and we have to handle each of those separately and think
about them separately. This seems like a way to unify that and simplify a lot of our tooling.

**Marcel:** What would keep you from using it?

**Brandon:** We often end up doing things like optimizing, whether for cost or for latency, where we're down in the
internals of the tools that write the tables, read the tables and index the tables. I don't have enough information yet,
but I would want to make sure that we had full visibility and the ability to get down in and make those changes: that it
was not a sealed black box. That's probably the biggest.

**Marcel:** And what questions didn't get answered in the README?

**Brandon:** I felt like my first-level questions all got answered: What is this? Why was it created? Where does it fit
in the tool space? Is this a thin wrapper on an API call to OpenAI? Which of course it's not, but that's a common
pattern. Next-level questions: when I love something, I try to find the limits, where it breaks. So: great, what can't
this do? Abstracting something out makes some things very easy, and if it's designed well, it makes the hard things
possible. But if it's not designed well, it makes the hard things impossible to do. So it's clearly a paved main road.
I'm curious where the limits of that are and how it behaves at those limits.

## readme-new-3.md (00:16)

**Marcel:** That makes sense. Now on to README number two. Let me pull it up, and I will give you the URL in the chat.

**Brandon:** Let me grab that URL and drop it in here. Got it.

**Marcel:** Unfortunately you have the whole stuff on the left here. Maybe you can collapse it, to give us a little more
space.

**Brandon:** Like so.

**Marcel:** Excellent. Again, same thing: read whatever you want, in any order, and voice whatever comes up,
stream-of-consciousness type stuff.

**Brandon:** Sounds good. Let's see. Based on the sidebar, this looks like a nice long doc [?]. So, top-level headings:
"What it is..."

**Marcel:** Oh, wait, wait, wait. What happened here? Something is not right. That looks wrong. This is not reflecting
the new version, and I don't know why. Let me just fix that. Sorry. Oh, okay: I didn't push. Easy explanation. Let's try
that again. If you just do a refresh. There we go.

**Brandon:** It says 19 minutes ago [?]. That's the right one.

**Marcel:** Yes.

**Brandon:** All right, good. So, top level: "database system for Gen AI applications." Great. And "What's included."
"Why." I like that. And then an example. And "Why use it for ML"? Another application space. And then, oh, "When not to
use." Oh my gosh. This immediately is interesting to me. And "FAQ." I'll return to these. So I will cheat and jump here,
because this talks about the limits.

**Marcel:** Let me ask you one thing. I saw that you skipped over all of what was at the beginning. Is that because you
already read the first README, and you feel like you have a sense of it?

**Brandon:** Actually, you know, I'm cheating.

**Marcel:** So that's probably not good, because it tries to reframe everything. You should really forget everything
you've read so far and pretend you're seeing this for the first time.

**Brandon:** Got it. Let me try and wipe that. So I'm thinking, in that case, very much like: Pixeltable, I don't know
what that is. "Database system for Gen AI applications." So I'm curious, because I don't know exactly what that means
yet. So let's go. "What is." "Transactional," "like Postgres." Okay, I know Postgres. So it's like Postgres in these
ways. Great. Also supports "video, audio, images, documents, arrays." Okay, extends to multi[media]. So now I'm thinking
Postgres for all kinds of media. I'm thinking very cool, and also wow, because that's a lot of things to understand, a
lot of different formats. Now, "Complex orchestration logic via computed columns and views." This immediately makes me
think of some combination of dbt and, in general, Airflow: calculating things, transforming things. So it sounds like
this is a wrapper around that. "Video/audio/image transformation." So it sounds like there are also some matrix
operations. Good. It sounds like there's good support for that, and text [?] processing. Yes. "And it's just part of the
schema." Nice. "Fully extensible." Oh, I like this. "Add any..." Okay, good, because there's always another kind of data
that hasn't been thought of yet, another format. So it can be extended. "User-defined," "user-defined." Good. So we can
bolt on the bits that aren't already paved. We can add our own. "Open source." Fabulous. Love that, for many reasons.

And then "What's included." "All popular inference providers." Great. We happen to use these, so that immediately checks
those boxes. "Comprehensive functionality for" all these: sounds very good. That's a very large claim, and I would be
interested in going deeper, but even basic functionality for all of those is huge. Integrations, Python packages: love
it. FFmpeg, PIL. And I love that the pain of ffmpeg has been paid already: there's some kind of wrapper around it that
makes it platform-independent, because it's such a powerful tool. Good. Document chunking. Good. So all those tools are
included. Very nice. Python is personally where I'm the most comfortable, so this speaks to me. And then also very
useful. Good.

At this point, the "Why use" I will bop back to, because that is interesting. The "When not to use" helps define the
limits. So if Postgres does the job, then... this is for where Postgres falls down. Okay, good, makes good sense.
"Analytical database." Yeah. Analytical databases are very specialized, and this is not saying "I am a huge-scale OLAP,"
and good, that says it's reasonably positioned. "Control the exact path of every byte." Yeah. This is like: hey, you're
willing to let some things be determined by the tool. That's fair, and saying that outright builds my confidence that
it's not pretending to be all things to all people. "Custom UDFs with exactly-once semantics." Got it. So it's like:
hey, by the way, for some things that are super critical, you want a specialized tool. So this is for multimedia
storing, serving, transformation. Good.

Then I'd come back here: the Gen AI application, "indexing a video database." Okay, this is useful if you happen to have
a lot of videos that need to be searched and served. "Transcribe": that is a ridiculously small number of lines of code
to do that work. That's what jumps out at me. Wow. "Index sentences," similarly. And the model is specified here, and
presumably you could change that to any other number of CLIP models. And then "Serve" and "search by text and image." I
am supposing that this similarity is a nice default function that could be swapped out, based on what I've seen so far.
That gives me confidence that this could be customized to any similarity function we wanted to wire up, if we wanted to
extend that. And look at that, also with images on the frames. Good. Oh, yeah. This would be a whole [?] page of Spark.

And then "Why use it for machine learning": "Automatic observability," "record the recipe." Also, there's presumably
lineage, at least the function that was applied. Can we track lineage? That's something in the back of my mind now.
Yeah, the alternative is much messier. And metadata tracking: a data catalog. Good. And then "Automatic data and schema
versioning," also good, on the catalog. So each one could be treated as a separate thing: experiments, runs, etc. This
is something that would be useful to us. And yeah, very terse and compact [?]: photos, "quality greater than 0.8." I'm
assuming here, based on what I've seen so far, that this quality function is something that could be customized if
desired, but there's a reasonable default to start with. Good.

And after reading this, I'm thinking, "Wow, cool. I wonder what the scale limitations are." If you get to millions or
billions or trillions of images, where does it fall over? Because that becomes a different design problem each time. But
that's the next level of questions. So at this point, I would follow up.

**Marcel:** You're satisfied; you would stop here.

**Brandon:** Yeah.

**Marcel:** Great. Let's go back to the same questions. The first one is: describe Pixeltable in three sentences or
thereabouts.

**Brandon:** It's a database like Postgres, but for images, videos, audio, anything you want to put in it: multimedia.

**Marcel:** Again, can you think of an application that you have worked on or would like to work on?

**Brandon:** Yes. Something like this seems like it would be very useful for taking, say, a Patreon post with
multimedia, storing it, indexing it, and then being able to retrieve it quickly and serve it, say, in response to a
search. It would take all of those steps and encapsulate them.

**Marcel:** What would keep you from using it?

**Brandon:** The scale question would be a big one. I would definitely want to get a better sense of where it would
break. I have confidence that it's customizable, but I'd still like to understand the limitations there. But at this
point, it seemed like the next step would be to actually take it, build a prototype out of it, and see what happened.
The licensing is something that I actually don't remember off the top of my head with Apache, but I think that's
something we would not hesitate at all to use in a corporate application.

**Marcel:** Yeah, it's completely permissive.

**Brandon:** That's definitely a plus.

**Marcel:** Apache is the most permissive. No limits on commercial use.

**Brandon:** And then, yeah, the scale and the customizability questions would be the big ones. Oh, and I suppose the
costs too, because right now we spend a fair amount of money on all of this functionality, and if that price tag goes up
or down significantly, that would also be a factor in the decision-making.

**Marcel:** And the last one: what questions didn't get answered?

**Brandon:** So, the limitations of scale. I'm still curious about exactly what is possible to do, what's easy to do,
and what would require customization, as far as extending how things are processed or adding a new format. So,
understanding those boundaries a little bit better. And then, like I said, cost and support effort.

**Marcel:** That makes sense. I'm happy to actually talk through the questions you have, given that the README didn't
address them, and there are answers to those questions.

## Local development, scaling and the cloud (00:31)

**Brandon:** Sure. One caveat, too: I'm the engineer audience. At the end of the day, I probably wouldn't be the one
writing the check or deciding to implement this.

**Marcel:** Well, the engineer audience is the one that would decide, "Okay, I'm just going to try it out locally." The
whole point is that you can pip install it locally, do something, run it locally, try it out locally, including a
service. And then, and this is I guess not spelled out, you can transfer the whole thing as is to the cloud. So there's
no break. The whole model is hybrid local-cloud development, because that's how it started out: computer vision
engineers often work locally, doing dataset curation and stuff like that. So everything applies equally, local or cloud.
And you would first have to win over the engineer before any checks get written anyway.

**Brandon:** Lovely. That was the check: that the engineers are the primary audience for this. So, good. That was the
right hat I was wearing.

**Marcel:** Yes. Regarding scaling: if you run stuff locally, everything runs locally. There's no scaling beyond your
local machine, but it's meant for you to try something out. Locally, we use Postgres as the structured storage backend.
In the cloud, we use PlanetScale, which is reasonably scalable, for structured storage. And for these services that you
can define, these endpoints, we basically have an autoscaling service: the services are a service, and they're
autoscaling. You can specify the size of your own cluster, minimum and maximum, with autoscaling in there, so you can
tailor the response time. That would be one example.

**Brandon:** Sorry: is that then the business model? You pay for the compute, and the code itself is free?

**Marcel:** Yeah, basically. And then, you said you use Anthropic and OpenAI: you can bring your own API keys,
obviously, and make all these calls, and there's obviously no charge for that. Soon we're going to add the ability to
call out into serverless GPU clouds like Modal or, who else is there, Baseten. I don't know if you care about local
models.

**Brandon:** Baseten is the one we're playing with right now.

**Marcel:** So then you would be able to say: I want to run this open-weights model, and I'm running it in my Baseten
account. There is a computed column in Pixeltable that does the model inference, and it will call out and run a server
in your Baseten account that handles these calls, without you having to set up any infrastructure. That's kind of the
whole point here.

**Brandon:** Ah, cool. That's pretty nice. I'm still fairly new at the company, and I don't know the exact level and
extent of our data infra and data engineering teams: how much of this they would be willing to let go of, and how much
they would need to hold on to. But I'm imagining that, especially the smaller the team, and the more you wanted to set
all of this up with minimal people, this would be a powerful lever [?] for that. Which cloud is it? Google Cloud, AWS?

**Marcel:** We're on AWS right now, but we eventually have to be on all clouds, because if you're dealing with video,
egress cost is considerable, and also the latency. You basically have to be in the same region or sub-region if you want
to do any amount of video processing. That's the thinking behind it.

## The skipped section and the Gen AI framing (00:36)

**Marcel:** Another question: if you can share that screen again. You skipped over a bunch of stuff, and I'm just
wondering why. Did you assume that you already know the answer, or...?

**Brandon:** It was probably sloppy reading.

**Marcel:** Well, there's that, but also the "why" question: you skipped over that. Maybe you figured...

**Brandon:** Ah, "Why use Pixeltable to build Gen AI application services." Yes, I think I just forgot. Initially I was
skipping to the end, because I really liked that other part. But let me come back here. This was right after "What's
included": "Gen AI application," "A minimal stack to own." I may have just been too excited to get to what was below.
And I think also, honestly, for me the ML applications are more applicable. So this didn't ping me quite as brightly.

**Marcel:** I guess if you're doing data engineering and stuff. And then "Gen AI applications": that term didn't really
resonate with you. Now that you know what this is about, what do you think is a better way of putting it? In a sense, it
was meant to convey that a large part of your workload is data generation: you're doing model inference, or some kind of
transformation, or whatever it is. It's not like OLAP or OLTP, where you run a SQL query and that's the end of it. So
what do you think is a good way to put it that would resonate?

**Brandon:** This is probably a very good way to do it. I'm a little bit AI-skeptical. It is part of my life, dawn to
dusk, every day, but in general I don't love the overemphasis on non-deterministic tooling, so I tend to gravitate
toward parts that don't lean on it quite so heavily. That said, as a sales pitch, I would absolutely lead with this,
because this is the way to go. And the parts calling out the minimal stack. And this is something that I should have
read more carefully the first time through: "minimal request latency." It's easy to build tooling that just induces a
lot of latency, so this is important to me. And "prevents the most common operational failures": I spend a lot of time
responding to warnings and alerts, and then tweaking our orchestration pipeline so that they happen less often. So, just
making sure we had observability into all of that and the ability to tweak things when they break. I assume everything's
going to break sooner or later. Just making sure we're not locked out of any piece of that, that we have full ability to
tinker and improve: that would be big to me, too.

**Marcel:** That makes sense. In terms of this, "prevents the most common operational failures": (a) does it make sense,
and (b) do you see this as a nice-to-have, or does it solve a real pain point?

**Brandon:** I feel like it's nice to have, and this is something I would love to dig deeper into, with further
evaluation. But what I hear when I read this is: we have taken things and connected them in a very reasonable and robust
way, for a given source, to do a given operation on a given piece of hardware. So as long as you stay with that flow,
we've ironed out the bugs, and you don't have to worry about that, which is really good news. But as soon as I change
something, how many things do I have to change to get off that happy path and induce new failures? That's just a
question in the back of my mind. But this is good. This is what I feel is the core proposition here: all these pieces
take so much wrangling, and Pixeltable has done the wrangling. "We have connected them well." Out of the box, you don't
have to get in there and tweak parameters in your Spark cluster or anything like that.

**Marcel:** Right. That's certainly true. And I'm wondering if I should change how I phrase it. This is trying to convey
that in Pixeltable you declare a schema that contains both your data and the data operations. In the example below,
there's an extract_audio UDF call. In "Transcribe videos," if you scroll down a little bit: here, the first one. This is
a table containing videos, with one input column, video. You can put a URL in there; let's say you have videos
somewhere. And then the first one calls the extract_audio UDF, which comes prepackaged. You see the import above: from
pixeltable.functions.video import extract_audio. So you're literally getting an audio file here; it's calling PyAV. Now
you have an audio column, an audio-valued column, and it is guaranteed to be playable audio. And then you're passing the
audio into the transcription model, and at that point you're also guaranteed that what you're passing in is actually
playable audio. You will never have an operational failure like "this is an empty file" or "this is not an audio file"
or "this is non-playable audio." There's a whole bunch of operational failures you can have, and these are excluded by
the data model. It's like in Rust, where certain memory errors are not possible because the compiler prevents you from
creating them. Here, if you try to pass in a text column or a document column, the Pixeltable runtime would come back
and say, "No, you can't do that; there's a type mismatch." That's a very long-winded way of expressing it.

**Brandon:** Yes. And I think that's what I take away when I see this: that is the promise of this. I don't have to
specify sample rates or encodings or anything like that.

**Marcel:** You can if you want to, but you don't have to.

**Brandon:** And if I don't, or if there's something wrong, it will let me know. I don't have to worry about all that.
That's both the promise and also, always in the back of my mind: how hard would that be to break? How wild would I have
to get before I violated some assumption there?

## Agents (00:44)

**Brandon:** I'm also trying to channel other engineers who are very AI-forward: the notion of being able to do with one
pair of hands what would have taken a dozen is really appealing. That's the promise of the agent that just sits there on
a loop and does things. So I think the point is that the specification file is terse enough, and the interaction with it
is short enough, that it's a really crisp handle for AI to get in. It's not an MCP interface, but it kind of has the
same benefits: it has limited options, they're well defined, and it's a nice tool for an AI-shaped thing. I don't know
how to communicate that briefly; I'd have to give that more time.

**Marcel:** And by the way, because tables in essence have inputs and outputs, they're kind of like a function, and the
services are based on tables. You can basically just create endpoints that take your input data and insert it, or do
something with it, and then give you the outputs back. We don't have that yet, but we're also going to allow you to just
turn on MCP mode and have that become an MCP server, without you having to do anything else on top. That's just another
example of reusing the same functionality in a different format.

**Brandon:** Beautiful. That will be really appealing. I know there's a whole school of thought: "I don't want to know
what's in the black box. I want to set my agent up and let it churn and try things, and if it has all of the levers to
do that, then great. I don't need to know anything past that."

**Marcel:** So maybe we should point that out, because one thought here, and we're not pointing that out, is that the
API has really been developed and evolved with agents in mind. The Rust allusion: why is Rust popular nowadays? Because
if you use agents to create your code, the semantic constraints of the Rust memory model make the output more correct.

**Brandon:** Yeah. It's the guardrails, right?

**Marcel:** Exactly. So there are basically agent guardrails, and here there's a type system that provides guardrails.
That's one thing: you cannot accidentally pass a document into a video function, and you don't have to discover that at
runtime; you'll get that right away. So agents can iterate, because they produce something that's fairly short. It's not
like 10,000 lines of glue code, where you run the glue code, something breaks, and they have to go back. It's this short
thing. And the other one: the CLI is good at self-discovery, so agents can use the CLI to see what functions and UDFs
are available in the system. And we've also made it so that error messages tell you, "This is wrong; do this instead,"
and agents are very responsive to error messages that give guidance. So the idea that an agent is able to iterate
quickly and produce something with high accuracy: we've made that an explicit goal of the API. So maybe that's something
we should point out somewhere.

**Brandon:** I think so. I think the notion of "here's a tool to do this that is built for agents": it's got an emphasis
on evals and verifiers, it's built to be naturally constraining in a productive direction, and it's built to have its
functionality discoverable by agents. It really paints the picture that this is a tool that will give your agents a lot
of traction. That's moving away from communicating information about it, to the most important things for this other
audience. I think those would be at the top of the list. If I'm a coder who likes to think of myself as a master of
puppets who sends agents forth to do things, and you're saying, "Hey, this will give your agent very long arms in this
multimodal data area, and let it use all of these tools in a very effective way," I think that would be a good pitch.

## Wrap-up and Patreon's workloads (00:49)

**Marcel:** That's a good way of phrasing it. Well, thank you so much. We would love to work with you, and maybe there's
a use case at Patreon. If nothing else, we would love for you to tinker. There's a whole bunch of quick starts and stuff
like that in the Pixeltable docs, and you can also sign up for the cloud service; there's a free tier. And from a data
engineering teamwork perspective, it actually makes sharing multimodal datasets really easy. All you have to do is copy
a local table that contains, let's say, images and derivations and all kinds of stuff into a cloud table, and then your
team members can do the reverse and have everything reproduced locally. You don't have to gzip stuff and things like
that. And you can put descriptions on columns, and, like I said, the computed columns: if you have some kind of scoring
or this or that, it's visible what you did. You can just look at it and say, "Oh, okay, this is how we scored."

**Brandon:** Oh, really cool. At work we have a whole Slack channel of "Hey, here's this cool new AI tool or AI-related
tool; y'all can try it out." The open source nature of it makes this a really natural thing to share. So I will happily
share it around. And we have regular hackathons, and that's a great way: if it's just one person for a week, you can try
some ideas out and really start to get your hands dirty with this. So it'll be a natural entry there. And, as a side
effect, thanks for introducing me to this. This is a pretty cool piece of work.

**Marcel:** Thank you. I appreciate your time, and we're way over time, but that was a very interesting conversation.
Like I said, I'm iterating on this right now. We're trying to get the README and the landing page in better shape, to
communicate this more accurately. I would love to reach out again in a week or two, show you the update, and see if this
answers more of your questions. I'm hearing it on the scaling limits, and maybe a description of how scaling works. I
think that was the one thing. And then about extensibility: what are the limits of extensibility? I think that's part of
it.

**Brandon:** Sounds good. Please feel free. I do consulting, with regular engagements; we could definitely set something
like that up. But I'm really happy to be involved at this level and give feedback on something that's got so much
promise.

**Marcel:** Great. Thank you. And if there's any interest at Patreon, like I said, we'd love to hear more, and also
understand if there are any built-ins [you'd need]. So what are you mostly dealing with? What's your, quote unquote,
media data? What are you operating on?

**Brandon:** The nugget of information is a post. Think of a Facebook post, where it could have an image associated with
it, or some audio, or some video. A lot of times these are hour-long podcasts or video podcasts, so they can be fairly
decent-sized. And those are associated with a creator, one person who creates them. They have kind of a channel, but
these posts are the source. As a result, there's a variety. We do things like transcribing the audio, and stripping the
audio out of the video; some of the examples you showed are very relevant. Also, when it comes to moderation, we need to
have models run on the images to make sure they meet our moderation guidelines. And then, of course, just a whole lot of
text that's useful to summarize and index and be able to compare similarity on. We run embeddings on them. So, a variety
of things.

**Marcel:** It sounds like they would actually all fit in there, if you think of it like a database application, but now
you can put in text and images, and content moderation as a computed column.

**Brandon:** Yeah. It actually is very much in the same space.

**Marcel:** Great, Brandon. Thank you so much.

**Brandon:** Great to meet you, Marcel. Have a good rest of your day.

**Marcel:** You too. Bye.

[Transcription ended after 00:55:24.]
