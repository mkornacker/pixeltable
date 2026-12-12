# Vinod // Marcel re: Pixeltable - Transcript

Dec 11, 2026, 09:59 PST. Participants: Marcel Kornacker, Vinod Anbalagan.

Edited for reading from the machine-generated Google Meet transcript in the "Transcript" tab of
https://docs.google.com/document/d/1MssbljH73T1Kj75i73I2u7rdfnYbpSQEXFJGak43vto/edit. Filler words, false starts,
repetitions and acknowledgments such as "okay" and "mhm" are removed, and sentences split by an interruption are joined.
Square brackets mark editorial notes, and "[?]" marks a guess at a garbled word.

README reviewed: `readme-new-4.md` on the `readme` branch of mkornacker/pixeltable, commit 0e551e3f.

## Introductions (00:00)

**Marcel:** Hello, Vinod [?]. I can't hear you. Oh, you're muted.

**Vinod:** Hi, Marcel. How are you doing?

**Marcel:** I'm good. How are you?

**Vinod:** I'm good, thank you. Thanks so much for the chat.

**Marcel:** Well, thank you for your time. Let's start. I'm glad Alison reached out to you. Should we start with a quick
round of intros? I'm also transcribing the call and summarizing it later, and stuff like that.

**Vinod:** Sure.

**Marcel:** Happy to start. My background is entirely in database internals. I did that in grad school. I was at Google
in the 2000s and worked on data infrastructure and database technology there as well. I joined Cloudera in 2010 and
started a project there called Apache Impala, and also co-created the Parquet file format. So, again, all analytic
database stuff. Pixeltable is actually kind of a departure, but still in the database context. I started working on it
about four years ago, motivated by talking to computer vision people about their processes. So it's sort of an
adaptation of database technology, but really for generative AI use cases: initially computer vision, but equally
applicable to LLMs or omni-models or what have you. That's how things got there, and where things are.

**Vinod:** That's awesome. It's quite stellar, and what I would have to say would pale in comparison. I first saw
Pixeltable on Hugo's podcast. I've been working as a data analyst in the data space, for supply chain and cold foods and
places like those. Then I got more intrigued with machine learning and then artificial intelligence, to know how I can
find out before things go bad, or how I can optimize my supply chain. Then I took some programs at UofT [?] and also
Andrew Ng's program. I did some machine learning work as an intern, and then this year, at Cohere, they have an open
source lab where I was doing some research on how we test language models, to see if they actually understand nuance and
culture. We wrote a research paper, and that just came out. After that, I'm now thinking of doing my PhD in robot
learning. So, yeah, I'm all over the place.

**Marcel:** Are you working for a company right now?

**Vinod:** No. I'm just doing some reading for my PhD and doing my own research in robotics.

## readme-new-4.md (00:04)

**Marcel:** So, what I'm hoping for: obviously you are already exposed to Pixeltable, but I want to run you through a
new version of the README. The idea is that you read it in whichever order you want, however much you want; pretend I'm
not there. You don't have to read everything: do whatever you would do if you were coming to it without knowing anything
about it. And then afterwards I'll ask you a few questions, basically to test what it actually conveyed. Before we do
that, let me just commit; I'm just doing some updates.

**Vinod:** All good. I actually read the README just now, and I do have five things I wanted to share about it.

**Marcel:** Ideally, you blank out that you actually know it. The idea is that we're trying to test how a new user would
relate to it.

**Vinod:** A fresh one. Yeah.

**Marcel:** Let me bring up the new version. Here it is, and I'm going to post it in the chat. And again, I'm also not
here, so feel free to voice thoughts and questions, but I'm not going to answer any questions. There it is. And if you
want to share your screen, then I can see what you're scrolling through and what you're looking at.

**Vinod:** [Shares his screen.] Do you see it? The first thing is: I wonder if this part is for an agent or for me. Docs
[?] would be better. Is it okay if I speak out loud?

**Marcel:** Of course. Feel free to just commentate, stream of consciousness, if you want to. And again, like I said,
you don't have to read it. Read it whichever way you would read it if I wasn't there, however you approach something
like that.

**Vinod:** The first thing I'm thinking is that here I would want to say it more prominently, because a lot of students
and researchers would use Pixeltable, and they might not always have Anthropic and OpenAI. They might use small models
from Hugging Face [?]. So I think it would be a good option to explicitly say: we also have local models.

**Marcel:** That's a good point.

**Vinod:** "...videos." "Create table structures." "Transcribe." Oh, it's good that you have these in steps: "Transcribe
videos," "Index sentences and frames," "...uploads and search," "Create the table structures," "...stack." "Scripts and
notebooks." Oh, great. Here you have the ML [?] version. "Why use Pixeltable for ML." "When not to use Pixeltable."
"...database." "Custom UDFs." Oh, that's great: "Where is my data stored?" It's one of the first questions I had when I
started with Pixeltable. So, yeah, it's great to have that. "How do I use my own Anthropic..." Yeah, here we can add
Hugging Face, or open source: if you don't have an OpenAI API [key], you can use your own local models.

"How do I run it in production?" Okay, perfect. "How does this scale?" Oh, yeah, that'll be really good to have, about
scale, because I do have a use case that I don't think Pixeltable talks about yet. A huge space in AI research is
dataset formation. I've done some work with the Adaption platform, where they build synthetic datasets. And then I was
thinking: if I'm doing robot learning, and say I have my camera and I'm recording my robot doing things, and I drop that
small clip in a row, and then I take a VLM, and now I want the VLM to do a dense [?] annotation of this clip. That will
save me a lot of time. And then I'm using Pixeltable to make the dataset that I can use to train my model. Say I could
make a world action model, and this would be an ideal dataset, with columns that are computed, and it knows there are
duplicates, etc. I feel like Pixeltable is already ideally suited for that. So that is something I thought could be
added: how to build a dataset with Pixeltable, so that it could be done at scale. I just saw this, "How does this
scale?", and that popped into my head, and it has nothing to do with apps or anything like that.

**Marcel:** That's the data curation [?] part, right? That's the ML. Exactly. That's correct.

**Vinod:** And we can also use, say, Claude [?] to do that work. So I can ask Claude to build a dataset with Pixeltable.
So it'll be a great skill to have on here as well.

**Marcel:** That's a good point. Actually, the section right above that was meant as an ML example. If you scroll up a
little, it's the actual use case, which is scoring images in bulk and exporting it as a PyTorch [dataset]. Does it
actually do that? No.

**Vinod:** No, it doesn't show it.

**Marcel:** I guess we should add an example of how to export something as a PyTorch dataset and stuff like that, which
is actually possible.

**Vinod:** Oh, cool. And also it does Parquet [?]. Oh, I think it's here: "...dataset."

**Marcel:** Oh, yeah. That is a PyTorch dataset.

**Vinod:** Something I would do often is to build things and send them to Hugging Face as Parquet [?]. So, yeah, it's
great to have this in there.

**Marcel:** Okay, yeah, we can definitely do that. Now, after you consume this... Obviously you already know Pixeltable,
so it's not... But the first question is: how would you describe Pixeltable in three sentences, or briefly? After
reading the README, pretend you didn't know it before.

**Vinod:** I would say it's a table where I can ask my agent to make me... It's hard to explain it in three. Do you want
three words, or...?

**Marcel:** Whatever you feel is appropriate.

**Vinod:** I feel like it does all the things I need: it does RAG, it does transcription, and I can do all this with my
agent. So I would say it's automating agentic multimodal workflows.

**Marcel:** And can you think of an application that you have worked on in the past, or that you are interested in, that
you might want to use Pixeltable for?

**Vinod:** Yes. The one I was talking about: robot learning is one. And two: when I fine-tune vision-language models, I
have to make a dataset. Say, I was part of a hackathon where I had to fine-tune a model to read charts, so I had to make
a lot of chart data. I collected data from everywhere, and then I had to annotate it, and say where it's wrong, and
build a whole table that I can use to fine-tune a model. That job would be done like this with Pixeltable. It'll be
super fast if I could import a VLM and do the annotation, and calculated columns as well, like, "In this chart, what is
the mean of something?" or "How much was in Q4?" So all of that would have been sped up. So those two things are what I
could think of: a fine-tuning dataset and a robot learning dataset. I haven't been thinking about apps in the last year
or so, because I've been thinking about how we make a golden dataset and how we can use that to fine-tune models. So
that's where my mind automatically goes.

**Marcel:** So: dataset curation, the ML use case. What would keep you from using Pixeltable?

**Vinod:** Scale. I'm still not sure how fast it would be. So, speed and scale, if I have to do it in large volumes. And
also, I would like to know: does it happen on my device, or is it happening in the cloud? That information would help.

**Marcel:** That makes sense. And the fourth one: is there anything that the README didn't answer? Questions in your
head.

**Vinod:** I think in terms of text, it answered whatever I need: how it's used, what it is and what it is not.
Something I would love to have is a small demo video at the top about the top five features. It could be fast, whatever,
seconds to a minute, showing the top five features of Pixeltable. That would be great. I would have most of the answers
there. I think it covers a lot of ground.

## Links, agents and the CLI (00:23)

**Marcel:** Great. And then, you remember the old README. You know the old README; you even said you had some thoughts
on it. Can you... Actually, I need to run to the restroom. I'll be back in a minute.

[Marcel steps away and comes back.]

**Marcel:** All right, here I am. What's...

**Vinod:** Something I would have wanted is more information about MCP. I went into the "For agents" link. I wasn't sure
if it stayed raw for a reason: the "For agents" link goes to a raw Markdown file. So I was not sure if it was for me or
for an agent, or if it has the MCP information. Oh, yeah, it's there. It's in there. Okay, I see it. Point number three
is... and then how to use it in Claude Code. Okay, yeah, it's there. So is that part for an agent to...?

**Marcel:** Let me see. Which one are you looking at right now?

**Vinod:** At the top, it says... Yes.

**Marcel:** The "For agents" link. I'm not totally sure; I haven't looked at this before, so I have to investigate more.

**Vinod:** The documentation is great, though. So I wonder if the "For agents" link could point at the documentation
link for agents. That would be ideal as well, because the "For agents" documentation section is quite detailed.

**Marcel:** Yes, that's a good point: put more links in the README that guide you. Maybe even the top part: in the new
README, the top part talks a little bit about what's included, and agents and stuff like that. Maybe even put some links
in there.

**Vinod:** Exactly. With Adaption, they just made a small demo where they showed...

**Marcel:** Wait, who?

**Vinod:** Adaption, Sarah Hooker's company. At first, when they started, their documentation wasn't great. I've been in
their Discord channel from the start until now, and I saw how much they have changed it. Now they have an interface with
Claude Code or Codex: you can go into Cursor and just add how to make a dataset with them. If it's okay, I can share a
small clip from Adaption.

**Marcel:** Did they provide this clip? Is that a video clip?

**Vinod:** Yes, a small clip. I think they shared it on LinkedIn. I'm just going to share it in the chat. I thought it
was cool.

**Marcel:** Okay, I'll watch it later.

**Vinod:** They integrated MCP as well, so that it made workflows fluent.

**Marcel:** That's a good point. We do have an MCP server; you can run that as well. And there's also a skill. I should
probably put more links in there.

**Vinod:** I saw that. Alison had the skill link on her GitHub as well, and I used it from her link. It's good to have.

**Marcel:** You can also install it through the CLI, actually. If you do `pxt -h`, you see all the commands, and then
there's `pxt skills`.

**Vinod:** Oh, that one's new, right?

**Marcel:** Why is it skills, plural? Okay: `pxt skills install` [?]. There it is. And we actually recently updated the
skill, so it should work quite a bit better.

**Vinod:** Oh, cool. I saw a post about nouns, or adjectives. Did that have to do with that? Alison shared something
about updating skills, or the CLI, I think.

**Marcel:** Yeah. If you do `pxt -h`, you're getting a list of all of the commands, and a lot of them are like `pxt db
update`: there is a noun, db or schema or service, and then there is a verb, something you do with it. Not everything
works that way, but there's a bunch that work that way. We now especially recommend `pxt schema` and `pxt service` [?],
together with class-based schemas as opposed to the imperative API, because they're easier to consume. You look at it,
and it's pretty intuitive, and so forth.

**Vinod:** Something else that would be great to add: how fast is it? Maybe benchmark the speed of it on something,
because that'll be a great invitation for people.

**Marcel:** That's a good point. Something to think about.

## Wrap-up (00:34)

**Marcel:** Vinod, thank you so much.

**Vinod:** Thank you so much, Marcel. It was good talking to you.

**Marcel:** If there's anything else, feel free to reach out again. But those were extremely helpful suggestions, also
with the video and putting more links in there. So we'll overhaul it.

**Vinod:** Thank you. I think it's an amazing product. I know I've said that could improve and this could improve, but I
should have started with: what you guys have done is amazing.

**Marcel:** Well, great. I'm happy to hear that. But we're in the business of improving things, so that's why I'm very
interested in that feedback. And, you know Alison: if you ever want to do a blog post or something...

**Vinod:** I did a short project with Pixeltable. I'll do a blog post about it soon. I took a silent film, and then I
asked a model to find foley for it. I take a frame, and I used a model to explain what's happening in the frame, and
then I used another model to fetch sounds I can add for the frame: like adding foley to a silent film. It was fun.

**Marcel:** Cool. Thanks again, and we'll be in touch. Bye.

**Vinod:** Thank you, Marcel. Take care. Bye.

[Transcription ended after 00:36:51.]
