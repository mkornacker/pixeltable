# README interviews

After reading each README variant, the interviewee answered four questions:

1. **Describe Pixeltable** in a few sentences.
2. **Applications:** what applications can you think of for Pixeltable, in your own work or interests?
3. **What would keep you from using it?**
4. **Unanswered questions:** which of your questions didn't the README answer?

Answers are quotes from the edited transcripts, shortened with "...". Plain text between quotes is context added here.
The commits are on the `readme` branch of mkornacker/pixeltable. In commit 5dd88098, `readme-new-1.md` is called
`readme2.md`.

| Interviewee | Date | Commit | READMEs, in reading order | Transcript |
|---|---|---|---|---|
| Eric Dill | 2026-12-03 | 5dd88098 | `README.md`, `readme7.md` | [eric-dill-2026-12-03-transcript.md](eric-dill-2026-12-03-transcript.md) |
| Randy Zwitch | 2026-12-04 | 5dd88098 | `README.md`, `readme7.md`, `readme-new-1.md` | [randy-zwitch-2026-12-04-transcript.md](randy-zwitch-2026-12-04-transcript.md) |
| Justin Rosenthal | 2026-12-07 | 9c48d98f | `README.md`, `readme-new-2.md` | [justin-rosenthal-2026-12-07-transcript.md](justin-rosenthal-2026-12-07-transcript.md) |

## Eric Dill (2026-12-03)

Chemist by training (PhD), then a software engineer on data science teams. Solution architect and later software
architect at Anaconda, with stints at Voltron Data and in weather analytics; joining NVIDIA. His own AI projects are
mostly text: meeting transcripts, and RAG over Confluence, Slack and Google Drive.

### README.md (read first)

**1. Describe Pixeltable**

> Pixeltable is a simplification of the pretty complex tech stack required to interact with AI and turn AI
> capabilities into something more useful and usable, based on what you're trying to accomplish. That's my
> understanding so far.

**2. Applications**

> I don't feel like I understand it well enough yet to know exactly where it would plug in. I'm sure I could come up
> with answers given more time with this.

**3. What would keep you from using it**

Not asked: Marcel skipped it, because Eric had no application in mind.

**4. Unanswered questions**

> I feel like we covered most of that earlier, when we talked about this README.

His earlier comments, while reading:

> So my initial reaction is: but what is this? What am I doing? This tells me what it is, but it doesn't tell me why
> it is, or what kinds of problems I would have where I would reach for this kind of solution.

> My first move is to skim through it and ask: how do I use this, and why would I want to use it? I think this is more
> about what it is and less about why it is.

### readme7.md (read second)

**1. Describe Pixeltable**

> I'm able to add a bit more nuance. I feel like Pixeltable is much more about the data engineering and infrastructure
> engineering of keeping a pipeline flowing where your input data can be very different. Pixeltable is trying to
> abstract out all of the complexity of dealing with video and audio and text, so that you can interact
> programmatically in Python without asking, "How do I decode this MP4 versus this M4A?" It's trying to handle a lot
> of the complexity around media, in a way that feels database-native and Python-native. The AI elements are there,
> but they're more about what you're doing with the data once it's ingested into your system.

**2. Applications**

> Again, the RAG part that was called out in the previous README was useful. The projects I was doing at Anaconda
> weren't well enough understood for the problem to be scaling a data pipeline. It was very early R&D on how we even
> solve these kinds of problems. ... If there are examples of where Pixeltable can really help in the very early
> exploratory phase, that would be very interesting for me to see, because that's where most of my time has gone over
> the last couple of years at Anaconda.

**3. What would keep you from using it**

> I'm still not fully grokking where I would use this kind of thing in early exploratory work. Say we've done enough
> that we're seeing some interesting results, and we're getting ready to put our agents into production. I think
> there's something there where Pixeltable could help, but it's very vague right now. The vague thing I'd be gesturing
> at: we've got an agent in production that's giving a human some guidance. That human has feedback on how the agent
> is doing. How do we capture that feedback in a way that we can use to make our agent better? Almost like capturing
> evals. ... It feels like there's something there, but I can't quite put it into words yet.

**4. Unanswered questions**

Marcel summarized the biggest one: "How do I use it for exploratory workloads? Maybe with an example." Eric added:

> Part of me would be interested in how I would deploy this on my own infrastructure, but you probably don't want to
> spend too much time on that, because you've got to make money somehow.

Questions he asked while reading. Marcel counted the first one as an answer to question 4.

> Does "media" mean audio and video, or does it also include text-based things?

The comparison table answered that one a moment later.

> I would assume all of this uses my own API access. ... A little bit here about how that connects would help: is it
> using mine, or is it going through you? Possibly both.

> And for packaging: how is it installable? pip, uv, Mamba?

> Is there speaker diarization you can do in here as well? That would be an interesting follow-on. And then, of
> course, how does your thing compare to... I think superwhisper is the paid one.

> I think cost is interesting here, because you say "cost", but I don't think it's actually addressed. Is there a link
> to other examples somewhere?

### After Marcel described exploratory use (00:30)

Marcel explained how schemas, versions, lineage and computed columns help with experiments and evals. Eric then came
up with applications without being asked again.

**2. Applications**

> When I was working in weather analytics, that had some interesting and compelling parts for this, because weather is
> so dynamic. You've got pictures from webcams, or videos, and you've got time series of individual sensor readings.
> ... I feel like this kind of tool would fit a lot better when you do have that multimodal data. So, to your earlier
> questions about how I would use this, I think that's probably the first compelling thing I would reach for.

> But I think the research aspect might be an interesting angle on this as well, because we've got large images from
> X-ray diffraction that we took. I feel like there's something there as well.

## Randy Zwitch (2026-12-04)

Data science and large-scale data engineering (Hadoop), then GPU developer relations, then an early employee at
Streamlit. Now runs a custom guitar business and is writing a dataframe library for shared-memory architectures. He
calls himself a lower-level, numeric programmer who prefers to "plug in all the bits" himself.

### README.md (read first)

**1. Describe Pixeltable**

> Pixeltable appears to be coordinating a bunch of different data sources and keeping them all in sync with one
> another. It doesn't appear to matter where it runs: you have your own cloud, but you can run it in other places as
> well, and S3, which you'd expect. Transcription: this appears to be very much about data searching. It seems like an
> input to a bigger system. It doesn't seem like its own system. If I use my own experience: it's not the CAD software
> itself, but more like how to look up the specs for a bolt. It seems to be that sort of thing: you're trying to
> organize information. This isn't the app itself, but rather a way to surface all the information.

**2. Applications**

> Well, that's the question you haven't answered, so I don't know. Is the point of this that it's a database, or that
> you create apps? ... I'm not sure, because with the references to S3 and Postgres and all these other things, it
> strikes me as a database. And there are any number of questions I have: why wouldn't I use bare Postgres? Why not
> use DuckDB [?]?

**3. What would keep you from using it**

Not asked: Marcel skipped it.

**4. Unanswered questions**

> That's my main question. When I arrive on this, it seems like I have to know that this is the solution to my
> problem, as opposed to having a problem and then asking whether something like this exists. "Build AI apps on
> video": it's not really clear to me. Again, when you're talking about building AI apps, does Pixeltable build apps,
> or is it structuring my data so that I can use something else to build apps? That's my biggest question.

Questions he asked while reading:

> What does "multimodal" refer to?

> It says there's this database used from Python, and the next thing is that you can build apps without writing
> scripts. Why would I use Python if I'm not going to be writing scripts?

> When I look at this, I'm still not quite sure what kind of app I'm creating. Here, "Change the summary": the summary
> of what?

### readme7.md (read second)

**1. Describe Pixeltable**

> It's much clearer now that it's a database, and it appears to be a database that you're defining, for lack of a
> better word, stored procedures for. You have these models, or you're rescoring images, or you're doing something,
> and the whole point is that it will continue to do this. So that does make it a bit more obvious, I think.

**2. Applications**

> I can't. This again gets to one of those things: what improvement is this over S3? If I have all my images in one
> place, is the overhead of a relational database something I want? I don't know. I don't tend to do a lot of work at
> the enterprise level, where you may want audit trails and such. So I can't really think of why I'd want them bundled
> together, as opposed to using Hugging Face directly, or opening a Jupyter notebook, or anything else.

**3. What would keep you from using it**

Marcel noted the overhead from answer 2. Randy:

> I think the bigger thing is this: if I'm starting a greenfield project and I start working with an LLM, it's already
> going to start building and suggesting technologies. So do I want Postgres-flavored stuff? Do I want it to be only
> torch, or only Pillow, or only Python? Any number of things. Like I said, I go back to the Django model. It's
> constraints, and some people like that: these are the constraints I'm using, and I'm building with this framework.
> And some people want to plug in all the bits themselves. I tend to be the latter: plug in all the bits and see how
> they work. So I'm not sure how I would use this.

**4. Unanswered questions**

> The question that still doesn't get answered, and I might have the wrong terminology: other than the stored
> procedure aspect of constantly recalculating or rescoring things, why wouldn't I use something like Airflow or dbt,
> if I wanted to point to an S3 bucket and constantly classify images or something? It's still not clear to me what I
> want a database for, since I think of databases for joins and such, especially Postgres. I think about it from an
> analytics perspective or a transactional perspective. These feel like data frames or even just naked arrays to me.
> They don't seem like tables per se. So I don't really get what I would use this for.

Questions he asked while reading:

> I'm still missing the why, though. I don't see what problem this solves. It kind of has a stored procedure vibe,
> right? You have these models and you want to keep them up to date. Why, and why a relational database, isn't so
> obvious from this.

> If I'm already going to be dropping into torch, why not use the infrastructure I have there?

> It's not clear to me why an agent couldn't just index some of these things.

> If you're already wrapping all of this, what if I want to use something else?

### readme-new-1.md (read third)

**1. Describe Pixeltable**

While reading, before Marcel asked:

> But this is at least clearer about what the point of Pixeltable is: a purpose-built system for dealing with mostly
> unstructured data, such as images, videos and audio, and generating more metadata from it. So I do think this one
> explains it a bit better.

His answer:

> In this case: generating metadata about heterogeneous data types. What's still not clear to me is why Gen AI is
> involved. Everything has Gen AI, but if I asked an LLM to categorize images, it wouldn't need to be in a database. I
> guess where the output of that goes is perhaps where the relational database comes in.

**2. Applications**

> Specifically, no, if only because I don't spend a lot of time thinking about image processing, video processing or
> audio processing. I'm much more into numeric processing: linear algebra and that sort of stuff. I'm much more of a
> lower-level programmer, not as much about user-facing things. So personally, I don't see something I would use this
> for in the immediate future.

**3. What would keep you from using it**

> The same tinkerer's dilemma I talked about. Do I want to start off with everything up front, or do I want to ease my
> way into it? This highlights that it's all supposed to work together, that it is defined for you, and I tend to be
> one of those graybeard engineers who want to do it the way I want to do it.

**4. Unanswered questions**

> For me it's still unclear why. You can say "removing glue code", but it's still not clear to me why you'd run this,
> why you wouldn't use a data orchestration tool like dbt or Airflow instead of keeping it inside a database. They can
> write to databases just like anything else. Maybe I'm overindexing on how I know Postgres works, but do I want to
> keep the business logic inside Postgres, versus any other way? I still don't have an answer for that.

Questions and doubts he voiced while reading:

> "Why should I use Pixeltable? No more glue code." I don't know if I believe this. It sounds like you're still doing
> the same thing; it's just in one place.

> I'm still not so clear about where the models start fitting in. ... when you say there's no glue code, I feel like
> making those models work with the things is inherently glue code.

> This is not a question that's unanswered, just a comment: what if I don't want to use FastAPI?

### After Marcel answered the open questions (00:36)

Marcel explained atomic updates across derived data, lineage and versioning, views kept in sync, and finding and
rerunning failed rows. Marcel didn't ask the questions again; these are Randy's own statements.

**1. Describe Pixeltable**

> So it's not for surfacing insight per se. Rather, I know I have videos coming in, and I have a consistent set of
> outputs I want to produce. To your point: I input 100 images, I want a video out, and I don't want to deal with the
> mechanics of that.

> I understand what you're saying: all of the information gets attached via the relational database. So this run is
> out of date; I'm creating a view on top of this, so it's always updated, and then I'm serving it somewhere.

**2. Applications**

> No, I actually see the benefit now. In fact, I can think of an application I would use this for. ... To learn about
> guitar building, I spent hours, days, watching YouTube. That's a perfect example: I swear I've seen somebody do this
> repair or this technique, but there are 100 hours there. ... So: have all of the people I respect in the
> guitar-building community, all of their YouTube videos, in one system, and ask, "What's the best way to inlay
> pearl?" and get the choices back: here are the best five snippets, no more than 10 minutes each.

**3. What would keep you from using it**

> Like I said, a lot of my questions are that cynical-engineer sort of thing: if I'm deciding between the two, what if
> I want to bring my own tools? What if I don't want to use Python? What if I don't want to do X, Y and Z?

## Justin Rosenthal (2026-12-07)

Works with several portfolio companies, among them one that sells prenups. He knew Pixeltable before the interview.
His reference points for orchestration are Temporal and message queues.

### README.md (read first)

**1. Describe Pixeltable**

> A database that is much more capable than just storing data, with native model integrations, asynchronous
> workflows, schema management, etc., all wrapped in an API automatically.

Asked about his prior exposure:

> I'm sure it's slightly tainted, but I do think a lot of that was apparent to me.

**2. Applications**

> Gosh, a ton of stuff. Every use case that's "I need a side effect to happen after this occurs" is always painful,
> because you have to glue stuff together, whenever you need a message queue or Temporal or something like that. It
> makes me feel like this would help me. ... But for simple stuff like sentiment analysis, summary generation and basic
> image analysis, it seems pretty clear that I would reach for it.

**3. What would keep you from using it**

He raised the first concern in answer 2:

> I question how complex these workflows can be: the code that runs when I need to talk to other systems. Am I going
> to get jammed up because it can't do all the things I want to do, and am I going to end up having to reach for those
> tools anyway?

> There are often tools where, if they don't do everything you need, you end up needing an escape hatch, and then I
> have this whole other system. The point of using Pixeltable was that I wouldn't need that, and it's like, damn it,
> there's this thing I need, and it can't do it, so now I need the whole parallel stack.

> And in these cases I always have concerns about the longevity of the company. Obviously, when it's open source, I can
> run it myself, which makes me feel a lot better. But if I really want a hosted solution and this thing might just go
> away one day, that would be a concern for me.

**4. Unanswered questions**

> Where are all these models? Which ones can I use? I guess it's just using my OpenAI account. And I saw a handful of
> built-ins, like extract_audio, and I thought, "Oh, that's cool." What's all the other sweet stuff I can do for free?

Questions he asked while reading:

> Where are all these models coming from? I don't know. I guess OpenAI gives you access to Whisper, maybe.

> I'm wondering in my head what happens while it's doing all this work, before I actually get a full result.

> I wonder if I can set all those values in the definition or not.

> And reading through this, I didn't get a great understanding of where and how I can run it. I see up here there's
> Cloud, but...

### readme-new-2.md (read second)

**1. Describe Pixeltable**

Marcel asked whether this README changes his description.

> I don't think so. I would only add the word "transactional" to my description, because that was actually called
> out, and it's a meaningful word to me. ... I'd probably put a little more emphasis on multimodal, because this
> hammers that home, particularly when you understand the combined search: it really does all of these different
> things at the same time.

**2. Applications**

> I don't think so. I don't think there was anything in here that dramatically shifts how I would think about that.

**3. What would keep you from using it**

> Honestly, I can't think of anything different.

**4. Unanswered questions**

> I did see the link to Cloud. It was buried in here again, same as before. TypeScript was interesting; maybe I hadn't
> noticed that in the other one. And then the one question, the one thing I pointed out: how good are the agents at
> writing this syntax?

Marcel answered: "With the skill, very good." Justin continued:

> And if I were really evaluating it, and thought I was going to productionize this, I would have more questions about
> scalability. What's actually going on under the hood here? What are the limitations? Is this a big, complex
> distributed system that I need to run? ... Basically: prove to me it's not a toy, right?

Questions and doubts he voiced while reading:

> "Complex orchestration logic." To me, again, my brain goes straight to Temporal and Inngest [?]: is it a replacement
> for that?

> Looking at this, I'm immediately thinking: please God, let Claude know the syntax for this. It's yet another PromQL
> or something that I would have to know.

> "You need a drop-in replacement for Postgres." That tells me I can't necessarily interact with this thing through
> normal SQL.

**Layout and wording**

This isn't one of the four questions, but Justin commented on it while reading, and Marcel asked about it afterwards.

> "Media and document column types." I find this very text-dense. I really like this content, but it's overwhelming:
> this big wall of text.

> "Frees the user from having to create the domain-agnostic data plumbing." This feels a bit overbearing,
> wording-wise. I think "gluing this crap together sucks, it's really hard, and we've made it easy and it works" is
> what we're trying to get across.

> There are things I like more about this one, but I feel like the example from the other one was clearer for me.

Marcel asked how to break up the wall of text:

> At least something like bullets with just the headline, and the description... Or at least indented below, so I can
> quickly scan the headlines. And I found a lot of the language in here hard to grok.

> I'm realizing I didn't land on the quick start. ... I landed there from the other one, which gave me a lot of other
> context, and I got to see the schema migration stuff, which was pretty nice.

### After the questions (00:27)

Marcel asked whether the README should make the case for Pixeltable, and what would win Justin over. He didn't ask the
four questions again; these are Justin's own statements, grouped by question.

**2. Applications**

> I'm thinking of something I was working on recently with another portfolio company. They do prenups. We were trying
> to do analysis on all these prenups: you have 50-page PDFs, and you need to OCR them, and then try to dig all these
> various things out of the prenup clauses [?]. ... The way we built it, they have ingest, and it's a whole bunch of
> one-off LLM calls. That could almost certainly be a Pixeltable table.

**3. What would keep you from using it**

> So then the question for a team like that is: everything's in Neon Postgres, and there's existing infrastructure to
> do stuff. Will I add another database to my system in order to get some of this behavior? I think that's the key: is
> the juice worth the squeeze, to complicate the architecture and bring in a tool people don't know?

On a greenfield project:

> Neon does a lot of amazing stuff with preview branches and that sort of stuff. ... There's no way they would do away
> with that.

After Marcel said that Pixeltable isn't a workflow product:

> So I keep my Temporal, but I use this for other things. If you save me a lot of pain on some stuff, but it doesn't
> wholly replace that, that's okay.

**4. Unanswered questions**

Marcel asked whether the README should say why to use Pixeltable instead of bolting things together:

> Hell yeah. That's the main thing I'd probably care about if I'm landing on this README from somewhere ... the main
> thing is: why bother with this tool?

Marcel then listed three reasons: it handles the plumbing, it parallelizes optimally, and it prevents operational
failures such as a stale vector index.

> If I'm someone who's done that before and been bitten by it, then I'll care. Otherwise, I feel like you may not
> really feel that pain. It's like someone telling you to take these vitamins instead of this medicine ... Often it's
> very difficult to get transactionality: when I insert this row into my database, I also want to put this thing in a
> queue, but there's no guarantee that I did both.

> Do you have a sense of what most people are reaching for this for? Is it ML-heavy stuff? Do we think most
> applications should be built on Pixeltable, or is there really a class of stuff that this is best for?

> Can I just write any arbitrary logic here? And if so: a lot of the workflow products are written with checkpointing
> along the way. ... Is there a way to get that behavior?

In the call, Marcel answered the last two questions: a UDF can run arbitrary code, but Pixeltable doesn't checkpoint
the way Temporal does.
