# Christian / Marcel - Transcript

Dec 11, 2026, 12:31 PST. Participants: Marcel Kornacker, Christian Beedgen.

Edited for reading from the machine-generated Google Meet transcript in the "Transcript" tab of
https://docs.google.com/document/d/1h0h6NKmcxxcjGvzGD42mq2X5yw8gM9HAfM5MZ4G3Qek/edit. Filler words, false starts,
repetitions and acknowledgments such as "okay" and "mhm" are removed, and sentences split by an interruption are joined.
Square brackets mark editorial notes, and "[?]" marks a guess at a garbled word.

README reviewed: `readme-new-4.md` on the `readme` branch of mkornacker/pixeltable, commit 0e551e3f.

## readme-new-4.md (00:00)

[The transcription starts as Christian begins to read.]

**Christian:** So I'll just talk out loud a little bit while I'm reading [?]. So, okay, this is a new GitHub thing.
Yeah, I'm going to look at it. "Pixeltable: a database system for Gen AI applications." Okay, interesting. So there's a
couple of links here. That's nice. Blah blah blah. Okay, it looks like it's a bunch of Python. So who is still using
Python these days? Never mind. "What is Pixeltable?" Okay, so that's a good starting point, because you want to very
quickly get somebody to sort of understand what the heck they're looking at. Okay, so "multi-user, transactional
database management system." You can also store media. So, this is pretty well written. This doesn't read like slop. I
often like the bullet format. I write [?] like that as well.

This starts with what it is, right? But I don't really know what I can do with it. So then it says "What's included." I
think this is definitely an important point. I think, knowing a little bit about what you guys are doing, I'm not coming
in completely cold. I would call this developer experience. I mean, I know that term, but... Oh, and it has TypeScript
as well. That's very cool. Okay. And so now it's trying to tell me basically what I can do with it: "indexing a video
database." Okay. Yeah, there's a lot of how here in general, versus why. So I think for somebody coming in completely
cold, my initial sense is still that you might want to start with three sample use cases up here to get people excited.
Okay, so "Transcribe videos" is cool.

So this gives me basically a class [?], and the idea here is that I'm defining the schema of the table videos. It has a
column video, and then... Okay. So, this defines the transformation. So, I'll get the audio and then I get... Okay. So,
cool. This code as it is, I can't really run. It won't do anything yet, I think. So now my question is: okay, but how
can I put a video there to see it? Oh, okay. So, this is cool, because basically what you're now saying is that a video
is a blob, but it also has frames, and then from the transcription there's sentences, and you probably want to do
speaker attribution [?] after that and all that. So the idea here would be that we're using the model to create these
extra columns. I guess these are new tables. Yeah. And now I would be wondering whether this is actually a new table, or
whether, given that it says "base=Videos" here, that means that there's no columns added to the other table, meaning
videos, that are essentially the indexes.

So now I'm wondering whether this is actually one, or if we now end up with three tables. I'm not sure. I have an
opinion on what it should be, but it seems to guide towards those being columns that I can then query, computed [?]
columns I guess. Or maybe I'm completely missing the point here. Let me read this again. Here it says it has "one row
per second of video." So I guess these are separate... These are probably just new tables, but with foreign keys or
something into the videos, so that I can look at this video and then link it and then list the sentences. Okay, cool. So
now I can finally build something. Okay. We put up a FastAPI thing, insert route. Okay. So, this will give me probably
something that I can put a video in. Yeah. Okay. So, the idea here is that I upload videos and I can then query for
sentences.

Yeah. And look, this is considerably less magic. Like, this is considerably less confusing than the last thing you
showed me, because I think here it just sort of shows the steps, and everybody might have a preference on "show me the
step first" versus the other step, or "show me one listing." But I think this is pretty reasonable. One thing I could
imagine is that for the impatient, which is probably all of us to some degree, just give a quick summary of what the
steps are, right? Like: okay, first we'll set up the transcription, then we'll index it, and then you'll build the app.
So don't worry if this comes across like something that doesn't seem to be like a program. So basically, we're going to
show you this in four steps, and then a brief thing as to what each step is. So, okay, I'm going to install this Python
thing. Should I do it, or do you want me to read more first?

**Marcel:** No, no. Just keep reading.

**Christian:** Oh, this is actually not that long. So, I was just going to read it. Then, okay, I'm going to do the pip
thing. I would much prefer uv, frankly, because pip always f\*\*\* me up. But, you know, I have learned that with uv
it's actually a little bit easier. But I don't know, you know this ecosystem better, whether uv is too modern and in
fact you want to use pip. But anyways, you know the problem with stuff.

**Marcel:** No, no, uv works.

**Christian:** And this is all local; it doesn't actually involve your service at all. So, I could basically go through
this myself, which I'll probably do later. I think you probably want to at some point here say: and now you go to this
URL and search for it, right? Now go to this URL to upload the first thing, and then go to this URL to search something.
At this level, when people curl [?] things on the command line, they can probably tease it apart, but most folks will
probably just copy-paste this and not fully understand what the routes are and stuff. I don't know.

Yeah, I feel like this "Why" thing should go to the top. I'm not sure that this is the optimal benefit statement for
somebody that comes in cold. But these are just notoriously hard to write. I think we are still writing new ones and
throwing the old ones away every week. So I have some sympathy for that. Okay. And so now I see... Okay, so at this
point... Yeah, this basically tells me I make a table model.

Okay, this to me sounds a little magical, but fine. I get some model thing, and then, okay, so now we're starting: I
have my photo thing, which is an image, and then the quality is basically computed via the `rate_quality` function. The
`rate_quality` function is batched [?]; that's very nice. And then there's some sort of torchy stuff going on there,
blah blah blah. Oh, this TableModel thing here just says this is actually a table. This is confusing, because it says
model here and then you say model there, but there's two different models. But, you know, as I said, I'm just going to
talk out loud.

[Marcel's replies here are garbled in the transcript.]

**Christian:** No, I think this is not bad actually. I don't know if in this particular context you also... Well, no, I
mean, you are explaining what it is. I still think you need to lead [?], like start with why [?], here.

## The four questions (00:12)

**Marcel:** Okay, let's continue in English; then Claude has an easier time with the transcription. So now I was going
to ask you four questions. It's not "do you like this, do you not like it?" Just four questions, kind of a test.

**Christian:** Yeah. Go for it.

**Marcel:** First one: describe Pixeltable in three sentences or something like that.

**Christian:** It's like dbt but for media and AI. That would be one. This is not a sentence, but basically what I'm
thinking is: if you are working with a lot of workflows that involve multimodal workflows that involve inference, and
you need a way to track what the f\*\*\* is actually happening, you can basically do this with Pixeltable, because it is
a database underneath, versus random scripts [?] that nobody understands anymore.

**Marcel:** That's good enough.

**Christian:** Yeah, I will stop there.

**Marcel:** Next one: can you think of an application that you have worked on or are interested in that you might want
to use Pixeltable for?

**Christian:** I am not really very multimodal and I'm not really an ML guy. So I think the other people will probably
give you much more relevant stuff on that. And, you know, multimodal doesn't mean it has to be images or videos; text is
obviously also a mode. I am thinking about this: one of the things that I have actually been doing this morning is
updating some of our case investigation stuff, the entity extraction, and added categorization to it, and I'm trying to
basically prove that with a prompt it does the right thing. So the AI wrote me a bunch of evals for it, basically as
unit tests, and now I'm thinking maybe it could be useful for that, but I would have to think about that more.

The only other thing was this. But, frankly, my UDM already does that. So I have cameras set up around the house, and
there's wildlife, and sometimes I find it interesting to look around: which particular set of raccoons or foxes or, as
of last week, apparently a coyote are running around. And so what the UDM does, this is the UniFi stuff, right, UniFi
Protect: it records all the time, but if it finds interesting stuff, it makes little clips, and it shows you those clips
based on movement, right? This is a surveillance thing. They use it for small offices, but it's kind of a semi-pro/pro
thing. And there's a filter for people and there's a filter for vehicles and there's a filter for animals. And I pretty
much always have the animals filter on, because the raccoons are swimming in the pool, and it's crazy.

And so, it doesn't classify the animal though. And when I came across what turned out to be a coyote, it was just like a
dog running around without [?] a leash or an owner. And I was like: that is probably a coyote. So, I basically just
downloaded the video and dumped it into Claude [?] and asked it, right? I mean, nerd Christian could imagine maybe just
prototyping something with Pixeltable for that, and basically it pulls the latest snippets from the UDM, uploads them
and then runs that. Their classifier is very high-level: person versus animal versus... okay, so what kind of animal is
it, right? Or let's say maybe if I'm some guy... there's these guys that run around and photograph... Well, this tool
probably already exists, but they make lots of pictures of birds and they want to identify them.

**Marcel:** It does.

**Christian:** You know, that does some sort of nerd hobby stuff. Other than that, since we are not doing anything
multimodal at the company and I'm not really doing much like that on my own, that would basically be it. Well, the other
thing I could imagine is use it to download songs and run one of those splitter things that extracts the different... we
can now demix audio, right, and the stems basically. And instead of doing it on demand, just basically dump a bunch of
files into a folder, set up one table once that basically does the demix, and then I have it in a manual [?] way. But
again, it's not professional. I wouldn't use it in a money-making kind of environment.

**Marcel:** What would keep you from using it?

**Christian:** I mean, I need a reason for it, but let's assume I have a reason. I mean, honestly, I would probably just
point Claude at it at this point. So, if Claude doesn't understand it, that would keep me from using it realistically.

**Marcel:** Okay, that makes sense. And what didn't get answered in the README?

**Christian:** Yeah, I think if you show it to somebody who doesn't know what you guys are doing, it's still... because
again, I have a lot of empathy. Yeah, I know what I'm going to say next is going to be upsetting, but it's still not
really clear: why, what is it and why do I want to do it? You know, what are sort of three killer use cases that this
allows me to do, right? Trust me, I have gotten this question so many times. I'd love to sort of throw it back at you,
but that's what you were asking for.

**Marcel:** Yep. So maybe a section after "What is Pixeltable?": "What can I do with Pixeltable?" Right.

**Christian:** Yeah, I would probably put it even at the top. But you can A/B [?] that, you know. Because if I don't
even know what it does and you dump me straight into "multi-user transactional data management system," you know,
average Joe Python weekend hacker is probably just going to be like...

**Marcel:** Yeah. Well, maybe as long as it's near the top, that's good enough.

## The tagline, dataset curation and evals (00:18)

**Christian:** Question for you. "A database system for Gen AI applications": that looks like it's sort of the category
framing that you're coming up with. The interesting thing about this is that it is obviously a database, and I know that
part is pretty crucial about it, right? But it's also a runtime, right?

**Marcel:** Yeah. It's an orchestration system too. Yes. That's the whole point, kind of: the data you generate ends up
in the database automatically, so you don't have a script here and a pile of files there. It's kind of the crucial part.

**Christian:** Yeah. Because, let me just rip into the statement now, because I think it's actually that level of
statement you want, and "Gen AI applications" is pretty good. The database system might just be too narrow. People might
just think: oh, but why do I need another database? I have Supabase [?], or I have, I don't know, Postgres, or whatever
the f\*\*\*.

**Marcel:** But then what else should we call it?

**Christian:** I do not have that on the tip of my tongue, but I understand. Maybe "database and runtime system," you
know, because you are serving applications. And so, really, like this: "a database system for Gen AI applications," and
okay, it's a database, but I still need to... how do I do the application? But you do the application. Well, yeah, I
mean, you have a very short snippet of FastAPI, it gets a basic application up and running, and you got a runtime for
it.

**Marcel:** Yeah. Exactly. It's too narrow. No, it's true. I mean, if it's just a database system, it sounds like a
passive receptacle as opposed to...

**Christian:** Exactly.

**Marcel:** But the question is: if you make it too general, "data infrastructure for Gen AI applications," then people
are like: what the hell is that? It's too...

**Christian:** No, like just literally, you know, like: it's a principled way of building applications that's based on a
multimodal database, something like that, right? I know that's not short enough, but you might be able to sort of slam
that around a bit more.

**Marcel:** Maybe, yeah, we have to think about that. There's actually the other use case, which is dataset curation. So
the ML use case: people who do dataset curation and understand it, they're like, oh yeah, this is super useful, I do
this all the time. So that's kind of...

**Christian:** It goes back to my... Dataset curation would be like: okay, which snippets from various... like, maybe we
get a couple customer traces and this and that, can we use for evals, and how do we map that, and the version that.

**Marcel:** Yeah, exactly. An eval would be a typical use case. Especially in an eval, you kind of want a table for an
eval, right? An eval is like: I have a bunch of stuff here, and now for each sample I want to do something, and then
maybe you want to score the eval, or blah blah blah. Well, those are all basically computational steps, right?

**Christian:** Right. And then you want to actually figure out whether you have the right... Like, I was literally doing
this this morning. And then you tell it: okay, in our case it's these case investigations, pull in three more and see
whether the classifier, the sort of pseudo-classifier we have, still works. Of course it breaks, and you start changing
the prompt. There's also the versioning of that, right?

**Marcel:** Exactly. Then you want to do other things.

**Christian:** I could see that being... Right now, Claude [?] just wrote it in a TypeScript file, but it's a test at
this point. We're not yet at that level; there's no ML team really, but okay.

**Marcel:** Yeah. If you want to do something more principled anyway. Yep.

[The rest of the call, from 00:23 until the transcription ended at 00:32:05, was about other topics and is omitted.]
