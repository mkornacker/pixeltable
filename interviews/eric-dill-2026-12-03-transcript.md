# Eric Dill // Marcel re: Pixeltable - Transcript

Dec 3, 2026, 09:00 PST. Participants: Marcel Kornacker, Eric Dill.

Edited for reading from the machine-generated Google Meet transcript in the "Transcript" tab of
https://docs.google.com/document/d/18-_856lWdLcNHm6kzgJOsa1ycRhKaRlG_uL5ucytrB8/edit. Filler words, false starts,
repetitions and acknowledgments such as "okay" and "mhm" are removed, and sentences split by an interruption are
joined. Square brackets mark editorial notes.

READMEs reviewed: `README.md` and `readme7.md` on the `readme` branch of mkornacker/pixeltable, commit 5dd88098.

## Introductions (00:00)

**Marcel:** Hello, Eric.

**Eric:** Hey, Marcel. How are you?

**Marcel:** Good. How are you?

**Eric:** Doing great.

**Marcel:** Good to meet you.

**Eric:** It's good to meet you as well.

**Marcel:** Let me turn off my heating, which is making a bunch of noise right now. I wanted to get your input on some
of our messaging, and I'll send you some GitHub links. Be right back.

[Marcel steps away.]

**Marcel:** Maybe we should start with a quick round of intros, and I'm happy to start. Are we transcribing? Yes. I'm
Marcel, co-founder of Pixeltable. I started working on it about four years ago. My background is entirely in databases
and database internals. I did that in grad school, and then worked at a bunch of startups and larger companies like
Google on database internals.

**Eric:** Oh, wow. So you're a proper database nerd.

**Marcel:** Yeah, a real database nerd. I went to UC Berkeley too. I started an open source project called Apache
Impala when I was at Cloudera, a scale-out SQL engine. As part of that I also co-created Parquet, the columnar format,
which is basically an open source implementation of Google's ColumnIO and Dremel. And my PhD was on concurrency and
recovery in database systems.

**Eric:** So you've been doing databases for a long time.

**Marcel:** Yes, 20 or 30 years. That's a long time. So that's me.

**Eric:** So, a proper expert. I'm a chemist by training. I went to grad school for chemistry and got a PhD in
chemistry. I found that I liked the kind of problem solving you get to do with numerical computing and computational
sciences, and I ended up pivoting fully into data science. Not as a data scientist, though: more as a software engineer
on a data science team, a bridge between the data science team and the rest of the company, somebody who could convey
in both directions. I've done a variety of user-facing numerical computing things. I did solution architecture at
Anaconda for a while. We worked together at Voltron Data...

**Marcel:** That's how you know Allison.

**Eric:** ...and then she joined Anaconda. So I was at Anaconda for a couple of years, then left to run a data science
org in weather analytics for a year, then joined the NVIDIA folks at Voltron Data, then went back to Anaconda. She also
joined Anaconda when I was back there the second time, so we got to work pretty closely.

I'm a really good problem solver and a fine engineer. I really like problem solving, and writing code is usually a
pretty effective way to do that. But I'm not wedded to any one approach or technique. It's about figuring out the
business constraints we're operating under, the immutables in this space that we have to work around, and then the
space of possible solutions given all of the constraints, such as the skill sets on the team and time-to-market needs.
How do we solve the key challenges in front of us? So whatever technologies are available are interesting to look at
and understand. I've been a software architect at Anaconda for four years, and I'm joining NVIDIA on Monday as a
software engineer. So again: really good problem solver, good enough engineer.

**Marcel:** Interesting. Do you still use your chemistry knowledge in any way?

**Eric:** Not the knowledge about chemistry, but the things I learned in grad school are still useful daily. Given a
poorly specified problem, how do you make progress on it? It's research 101, which you have to learn in grad school.
You find an adviser, and they say, "Cool, we're doing this," and you say, "But you haven't given me enough
information," and your adviser says, "I know, go figure it out." So it's that whole skill set: point me at a poorly
understood problem, let me figure out what the constraints are, and I'll come back to you with questions and we'll
figure it out together.

I've also recently gotten back in touch with my graduate adviser to finish chapter five of my PhD, which we never
finished and published. I just finished the paperwork for a two-year visiting researcher appointment at NC State, so I
can get access to the NC State libraries again to finish the research and read articles. A very strange little passion
project.

**Marcel:** I was going to say detour. It's funny. Great. I don't know how much Allison told you about Pixeltable.
Hopefully very little, because the less you know, the better. I was going to run three versions of the README by you
and get a sense of how much each one conveys.

**Eric:** Sure.

**Marcel:** I'm going to paste the link into the chat. I just need to do a little navigation on my desktop. I have a
Linux desktop as well, and that's where I do most of my work.

**Eric:** What's your preferred flavor of Linux?

**Marcel:** Ubuntu, just because I've been using it since I joined Google in 2003.

**Eric:** Ubuntu conveys "I just want it to work, but Linux is still nice." If you're an Arch Linux user, it's like,
oh, you're a control freak. It's always interesting what people's preferred flavor of Linux is.

## The original README.md (00:08)

**Marcel:** All right, here's one. Oh, wait, "only visible to you"? What the hell?

**Eric:** No, I can see it. It's the readme branch on your fork of Pixeltable.

**Marcel:** Yeah, exactly. Why don't you screen share? Then read it in any order you like, as much as you like.

**Eric:** I had gotten to here in your README literally five minutes before this call, when I thought, "Oh yeah, I
should probably go read their README." How different are these two? Or is this basically the same README?

**Marcel:** It's the same.

**Eric:** So my initial reaction is: but what is this? What am I doing? This tells me what it is, but it doesn't tell
me why it is, or what kinds of problems I would have where I would reach for this kind of solution. When I get down
here and read through this, I start to understand a little more about what this is. Okay, cool: you've got a video
column that you're uploading, you're pulling out audio, you're generating the transcript, you're providing context and
saying "summarize it". All of that makes sense. I also read through all of this, and it also makes sense: you've got a
lot of different things you're doing or capturing on the left, and a lot of the different things your request needs
here. This seems to mostly be trying to convey that it's complicated, and from that point of view it conveys well.

But I feel like it took me until down here to really start to grok what I do with it and why I would reach for this
tool. Given my background, what I'm looking for first is why I need this. I don't know if that belongs in the README,
but it would be nice to have it somewhere, like a landing page for someone technical, but not an expert, who's
exploring tools: what are the kinds of problems I would have where this is a useful thing to reach for? That would be
useful for me personally, right at the start. Then I had started to read this table, and the call started, so I
stopped.

**Marcel:** Makes sense. That's one long table. If the meeting hadn't been set up and you were reading this on your
own, would you have read all of it? How would you have navigated it?

**Eric:** My usual approach is to open a README and spend a few minutes with it. If I can see how it fits into the
technology space I understand in my head, I might keep reading, or I file it away: okay, cool, if I ever need to reach
for that kind of thing, this makes sense. It takes me a while to get there with this README, for the same reasons. My
first move is to skim through it and ask: how do I use this, and why would I want to use it? I think this is more
about what it is and less about why it is.

**Marcel:** That makes sense. For this original, I'm going to ask you four questions, then we look at the variants and
revisit the questions. The first one: explain Pixeltable in three sentences. You can say "I don't know". That's fine.

**Eric:** In three sentences, let's see. Pixeltable is a simplification of the pretty complex tech stack required to
interact with AI and turn AI capabilities into something more useful and usable, based on what you're trying to
accomplish. That's my understanding so far.

**Marcel:** Can you think of an application that you worked on, or that is of interest to you, for which you would use
Pixeltable?

**Eric:** I don't feel like I understand it well enough yet to know exactly where it would plug in. I'm sure I could
come up with answers given more time with this.

**Marcel:** That's fine, that's a good answer. Let's keep going; maybe the next README is more informative. The next
question doesn't really fit here: what would keep you from using it? If you can't think of something to use it for,
you can't really think of why you wouldn't use it. And what questions didn't get answered in the README? Did you have
specific questions, like "what about this, what about that"?

**Eric:** I feel like we covered most of that earlier, when we talked about this README.

## readme7.md (00:15)

**Marcel:** That makes sense. Let's try this one here.

**Eric:** "readme7". Good lord.

**Marcel:** Yeah, I'm doing some variants here.

[Eric shares his screen again.]

**Marcel:** Read as much or as little as you want, scroll around, whatever.

**Eric:** I haven't really had the problem yet where I'm trying to store a lot of media and audio and do repeated
iterations on it. Most of my personal AI projects are based on a one-off extraction of a transcript, say from an
all-hands meeting, so that my agent is aware of it when I'm trying to figure out how to navigate technology strategy
based on what our executives are saying for a portion of the business. So most of my corpus is already text. RAG is
really helpful there, because I've got all of our company's Confluence, or all of Slack, or all of Google Drive
already available and indexed. So how much of Pixeltable is about audio, video and media, versus text-based stuff?

**Marcel:** Keep reading. I just want to assess how useful the README is, because someone who just lands there can't
ask me questions.

**Eric:** Sure. Well, that's my initial question, based on this sentence here: does "media" mean audio and video, or
does it also include text-based things?

**Marcel:** That's a good answer to question four: what questions didn't get answered?

**Eric:** "Media". So there it is, right there; that answers my question of what "media" means here. "Materialized
view", okay.

I would assume all of this uses my own API access.

**Marcel:** Correct.

**Eric:** A little bit here about how that connects would help: is it using mine, or is it going through you?
Possibly both. And for packaging: how is it installable? pip, uv, Mamba?

"Transcribe videos." "Index sentences." Sentence indexing is interesting, because you have to figure out how to split.
Most transcription spits out chunks of audio and interprets periods and so on, but you get just lines, and something
else has to go and turn them into sentences. Is there speaker diarization you can do in here as well? That would be an
interesting follow-on. And then, of course, how does your thing compare to... I think superwhisper is the paid one.
There's some open source thing that does speaker diarization locally, which I had running at some point. How does that
compare?

"Scoring images." I'm skipping past this, because I don't have much background in what it's talking about.

[Reads the FAQ.] This FAQ feels like it's geared at an infrastructure person who's already thinking: if I'm going to
adopt this, what about my existing stuff? Where's the data stored? If that's the kind of person you're targeting, I
think this makes sense. This gets to the operational, on-call bits. I think cost is interesting here, because you say
"cost", but I don't think it's actually addressed. Is there a link to other examples somewhere?

**Marcel:** So, going back: explain Pixeltable in three sentences. Does reading this change your answer from earlier?

**Eric:** I'm able to add a bit more nuance. I feel like Pixeltable is much more about the data engineering and
infrastructure engineering of keeping a pipeline flowing where your input data can be very different. Pixeltable is
trying to abstract out all of the complexity of dealing with video and audio and text, so that you can interact
programmatically in Python without asking, "How do I decode this MP4 versus this M4A?" It's trying to handle a lot of
the complexity around media, in a way that feels database-native and Python-native. The AI elements are there, but
they're more about what you're doing with the data once it's ingested into your system.

**Marcel:** So it did change your perspective from the first README. Maybe I'm reading into it.

**Eric:** It would be interesting to hear your version of what changed for me between README one and README two,
because I don't necessarily know what I'm conveying right now. I'm just speaking off the cuff.

**Marcel:** No, that's good. That's the whole point: what picture can you form in your head? The next one: can you
think of an application, or something you would want to work on, that you could use Pixeltable for?

**Eric:** Again, the RAG part that was called out in the previous README was useful. The projects I was doing at
Anaconda weren't well enough understood for the problem to be scaling a data pipeline. It was very early R&D on how we
even solve these kinds of problems.

**Marcel:** So, exploratory.

**Eric:** Yeah. If there are examples of where Pixeltable can really help in the very early exploratory phase, that
would be very interesting for me to see, because that's where most of my time has gone over the last couple of years
at Anaconda.

Let me close my blinds real quick, because I'm getting full sun.

**Marcel:** That's nice. We don't have sun right now.

**Eric:** Where are you based?

**Marcel:** Oakland.

**Eric:** Isn't it always sunny there?

**Marcel:** Well, not today. Not this week. So: what would keep you from using it?

**Eric:** I'm still not fully grokking where I would use this kind of thing in early exploratory work. Say we've done
enough that we're seeing some interesting results, and we're getting ready to put our agents into production. I think
there's something there where Pixeltable could help, but it's very vague right now. The vague thing I'd be gesturing
at: we've got an agent in production that's giving a human some guidance. That human has feedback on how the agent is
doing. How do we capture that feedback in a way that we can use to make our agent better? Almost like capturing evals.
Then we use that to figure out what we need to change in our agent, and keep that feedback as evals to make sure our
agent doesn't regress in areas we've already fixed. It feels like there's something there, but I can't quite put it
into words yet.

**Marcel:** That makes sense. And what questions didn't get answered? You already gave a few, but maybe the biggest
ones in your head. I guess the biggest one would be: how do I use it for exploratory workloads? Maybe with an example.
Anything else? You already had how to install it: uv, and so on.

**Eric:** Well, I guess you can run it locally, and you've got Pixeltable Cloud. Part of me would be interested in how
I would deploy this on my own infrastructure, but you probably don't want to spend too much time on that, because
you've got to make money somehow.

**Marcel:** We want people to use it too.

**Eric:** For sure. You want people to use it, but you also want some funnel: you can deploy it on your own, but you
can also pay us and we can do all of these other things too.

## Pixeltable for exploratory work (00:30)

**Marcel:** Makes sense. Regarding the exploratory side: if you scroll down, the second example is more... no,
actually, that's step two of the first example. Scoring images in bulk is similar to doing eval. To your earlier
comment: yes, you can use the document splitter to split a large text transcript, and we also have a string splitter,
so you can do sentence splitting on a string, for example. There are also other ways of splitting, such as by token
length. Then you can index the split pieces. You can bring any model you want. We have a whole bunch of built-in ones,
but you can also call external inference providers or use any other model; it's extensible with UDFs.

I think the value for an exploratory workload is this. Often you're just accumulating data: you're running some
experiment, it's producing output data, and after a month you ask, what does all this stuff mean? Here the data is
organized into a table. You have a schema. You have versions. You can add more computed columns, and an evaluation
could just be a computed column. If you're doing LLM evaluation, you'd formulate a prompt: here's an input column,
here's your feedback column, and maybe you do some transformation, like splitting. Ultimately you want to evaluate it in
some form, maybe with an LLM. You have a prompt, and that evaluation is just another computed column. Then you can go
back later and ask yourself what you actually put in the prompt, because you can examine the schema, rather than it
being stuck in some script somewhere. With exploratory workloads you often end up with an evolving pile of scripts, and
if you're not very fastidious and organized, it deteriorates into "what does all this stuff mean?"

Here every modification is versioned, both what you collected, meaning the columns, and the data, and you can look at
it later. And something that's already in a table lends itself to comparison: the comparison is just one more column.
In fact, Pixeltable started out motivated by how computer vision people work, and that's a lot about dataset curation.
So that speaks to the exploratory aspects. It has versioning, it has schemas you can examine, and through Pixeltable
Cloud you can share within a team. You could create a table locally with your experiment and all your stuff in it, then
publish it, and your team members could look at it and use it. Part of it is lineage: it captures your data lineage,
so you can go back later and ask yourself what you did, when you introduced this, what it means, and so on.

## Possible applications (00:33)

**Eric:** So much of my life for the last four years at Anaconda has been Python packaging, and that's all text: text
and packages and logs. So the multimodal aspect hasn't been a big part of my life recently. But thinking a little
outside the box from my last four years in packaging: when I was working in weather analytics, that had some
interesting and compelling parts for this, because weather is so dynamic. You've got pictures from webcams, or videos,
and you've got time series of individual sensor readings. You have to figure out how to analyze and correlate all of
those things so you can ingest them into a more sophisticated weather model, and then you've got output from different
weather models. There's real data complexity in something like weather. I was at a company called DTN; we did weather
analytics, agriculture technology and some oil and gas. It was a strange company. I feel like this kind of tool would
fit a lot better when you do have that multimodal data. So, to your earlier questions about how I would use this, I
think that's probably the first compelling thing I would reach for.

Are you running to another call, or do you want to drop off?

**Marcel:** No, I don't have another call to run to. That was very helpful. Like I said, you can also work with text:
chunk it, index it and do stuff with it. And if you want to give it a shot while you're at NVIDIA, we'd be happy to
work with you and answer your questions.

**Eric:** The workflow I've landed on with AI is very text-based. I'm using Git as a text-based file system and archive
for the different projects I start and work on. I have one Git repository where I keep most of my working knowledge,
and because it's all in Git, I bias heavily toward text files. Everything else is throwaway, because it's so big and
doesn't easily fit into Git. I guess I could use Git LFS, but that feels strange to use for...

**Marcel:** Sorry, use what?

**Eric:** Git LFS, large file storage, to store images or large binaries. So I haven't set up a good enough way to store
non-text files, or I've got a multimodal data problem. But I think the research aspect might be an interesting angle on
this as well, because we've got large images from X-ray diffraction that we took. I feel like there's something there
as well.

## Wrap-up (00:37)

**Eric:** Do you have a third README you want me to look through?

**Marcel:** Right now I actually have to run to the office. Not a meeting, but it's an in-office day; we go in two days
a week. We're going to overhaul the README, and I would love to touch base again in a week or two and go through it
again. This was extremely useful. We're probably going to add two sections, something like Pixeltable for online
services and Pixeltable for dataset exploration, and maybe links to additional examples where you can do more of a deep
dive. The README is meant for someone who wants to skim and spend a few minutes figuring out whether something is
useful. The real intention is: does it convey enough for you to want to explore it more? That's really the point. This
was extremely useful, and I'll be in touch.

**Eric:** Thanks, Marcel. I think you've got my email from the calendar invite. Feel free to email me whenever. I can
give you my cell too, if you want to text.

**Marcel:** I'll send an email. That works. Thank you, Eric.

**Eric:** Thanks.

**Marcel:** Bye.

[Transcription ended after 00:38:58.]
