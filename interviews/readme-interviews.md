# README interviews

After reading each README variant, the interviewee answered four questions:

1. **Describe Pixeltable** in a few sentences.
2. **Applications:** what applications can you think of for Pixeltable, in your own work or interests?
3. **What would keep you from using it?**
4. **Unanswered questions:** which of your questions didn't the README answer?

Answers are quotes from the edited transcripts, shortened with "...". Plain text between quotes is context added here.
The commits are on the `readme` branch of mkornacker/pixeltable, except 98f067e7, 907885f4 and 8e7271fd, which are on
main of pixeltable/pixeltable. In commit 5dd88098, `readme-new-1.md` is called `readme2.md`.

| Interviewee | Date | Commit | READMEs, in reading order | Transcript |
|---|---|---|---|---|
| Eric Dill | 2026-12-03 | 5dd88098 | `README.md`, `readme7.md` | [eric-dill-2026-12-03-transcript.md](eric-dill-2026-12-03-transcript.md) |
| Randy Zwitch | 2026-12-04 | 5dd88098 | `README.md`, `readme7.md`, `readme-new-1.md` | [randy-zwitch-2026-12-04-transcript.md](randy-zwitch-2026-12-04-transcript.md) |
| Justin Rosenthal | 2026-12-07 | 9c48d98f | `README.md`, `readme-new-2.md` | [justin-rosenthal-2026-12-07-transcript.md](justin-rosenthal-2026-12-07-transcript.md) |
| Brandon Rohrer | 2026-12-09 | eb58b522 | `README.md`, `readme-new-3.md` | [brandon-rohrer-2026-12-09-transcript.md](brandon-rohrer-2026-12-09-transcript.md) |
| Vinod Anbalagan | 2026-12-11 | 0e551e3f | `readme-new-4.md` | [vinod-anbalagan-2026-12-11-transcript.md](vinod-anbalagan-2026-12-11-transcript.md) |
| Christian Beedgen | 2026-12-11 | 0e551e3f | `readme-new-4.md` | [christian-beedgen-2026-12-11-transcript.md](christian-beedgen-2026-12-11-transcript.md) |
| Sam Pullara | 2026-12-17 | 98f067e7 | `README.md` from PR #2132 | [sam-pullara-2026-12-17-transcript.md](sam-pullara-2026-12-17-transcript.md) |
| Yuying Zhang | 2026-12-21 | 907885f4 or 8e7271fd | `README.md` on main | [yuying-zhang-2026-12-21-transcript.md](yuying-zhang-2026-12-21-transcript.md) |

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

## Brandon Rohrer (2026-12-09)

Started in robotics, then did computational methods and algorithms research at a national lab. Data scientist since
2013, now a machine learning engineer working on pipelines and orchestration. Recently joined Patreon, whose posts mix
video, audio, images and long-form text. He calls himself a little AI-skeptical, and he glanced at the repository and
the website before the call.

### README.md (read first)

**1. Describe Pixeltable**

> Pixeltable is an abstraction that covers some pretty complex tools, like the backend database, orchestration, how it
> gets connected and then how it gets served, so that you can specify it with a short file rather than [building] all of
> that up from scratch with a lot of different languages and interfaces.

**2. Applications**

> I happen to work at Patreon, and we work with posts that are multimedia, that have videos, audio, images, and some of
> them are long-form text, and we have to handle each of those separately and think about them separately. This seems
> like a way to unify that and simplify a lot of our tooling.

**3. What would keep you from using it**

> We often end up doing things like optimizing, whether for cost or for latency, where we're down in the internals of
> the tools that write the tables, read the tables and index the tables. I don't have enough information yet, but I
> would want to make sure that we had full visibility and the ability to get down in and make those changes: that it was
> not a sealed black box.

**4. Unanswered questions**

> I felt like my first-level questions all got answered: What is this? Why was it created? Where does it fit in the tool
> space? ... Next-level questions: when I love something, I try to find the limits, where it breaks. So: great, what
> can't this do? ... I'm curious where the limits of that are and how it behaves at those limits.

Questions and comments while reading:

> A question that comes to mind: if I need to get behind the scenes and play with it, can I, or is that not allowed? But
> also, it sure would be nice to spin up a prototype without having to think about all of that.

> What was not immediately obvious is that this is not an AI tool itself, but it is a tool that AI agents can use well,
> because of the nature of the interface. ... So my take is: yes, this is something agents can build with, but that
> actually wasn't the problem it was originally built to solve.

> "Embedding index," in my table: when I see this, I just imagine all the behind-the-scenes work that goes on there. And
> it makes me think I would want to understand what happens, and its limitations, better before leaning on it too
> heavily.

> "Why we built it." ... It's a lot to digest, so I would probably skip it for a first skim, but the length of it
> communicates that there's a lot of thought in the detail, which I love.

### readme-new-3.md (read second)

From the headings, Brandon first jumped to "When not to use", because it talks about the limits. Marcel asked him to
read as if he hadn't seen the first README. He then read the rest, but skipped "Why use Pixeltable to build Gen AI
application services" and the FAQ.

**1. Describe Pixeltable**

> It's a database like Postgres, but for images, videos, audio, anything you want to put in it: multimedia.

**2. Applications**

> Something like this seems like it would be very useful for taking, say, a Patreon post with multimedia, storing it,
> indexing it, and then being able to retrieve it quickly and serve it, say, in response to a search. It would take all
> of those steps and encapsulate them.

**3. What would keep you from using it**

> The scale question would be a big one. I would definitely want to get a better sense of where it would break. I have
> confidence that it's customizable, but I'd still like to understand the limitations there. But at this point, it
> seemed like the next step would be to actually take it, build a prototype out of it, and see what happened.

> Oh, and I suppose the costs too, because right now we spend a fair amount of money on all of this functionality, and
> if that price tag goes up or down significantly, that would also be a factor in the decision-making.

He wasn't sure about the Apache license; Marcel confirmed that it places no limits on commercial use.

**4. Unanswered questions**

> So, the limitations of scale. I'm still curious about exactly what is possible to do, what's easy to do, and what
> would require customization, as far as extending how things are processed or adding a new format. So, understanding
> those boundaries a little bit better. And then, like I said, cost and support effort.

Comments while reading:

> And then, oh, "When not to use." Oh my gosh. This immediately is interesting to me.

> "Control the exact path of every byte." Yeah. This is like: hey, you're willing to let some things be determined by
> the tool. That's fair, and saying that outright builds my confidence that it's not pretending to be all things to all
> people.

> "Complex orchestration logic via computed columns and views." This immediately makes me think of some combination of
> dbt and, in general, Airflow: calculating things, transforming things.

> "Comprehensive functionality for" all these: sounds very good. That's a very large claim, and I would be interested in
> going deeper, but even basic functionality for all of those is huge.

> "Transcribe": that is a ridiculously small number of lines of code to do that work. That's what jumps out at me.

> Can we track lineage? That's something in the back of my mind now.

> If you get to millions or billions or trillions of images, where does it fall over? Because that becomes a different
> design problem each time.

### After the questions (00:31)

Marcel answered some of the open questions. An app moves from local development to the cloud unchanged; he said the
README doesn't spell that out. In the cloud, services autoscale. Model calls will soon be able to run in your own
Baseten or Modal account. He didn't ask the four questions again. Brandon's statements are grouped by question where
they answer one, and by topic otherwise.

**2. Applications**

At the end, Marcel asked what kind of media Patreon handles:

> We do things like transcribing the audio, and stripping the audio out of the video; some of the examples you showed
> are very relevant. Also, when it comes to moderation, we need to have models run on the images to make sure they meet
> our moderation guidelines. And then, of course, just a whole lot of text that's useful to summarize and index and be
> able to compare similarity on. We run embeddings on them.

**3. What would keep you from using it**

> I'm still fairly new at the company, and I don't know the exact level and extent of our data infra and data
> engineering teams: how much of this they would be willing to let go of, and how much they would need to hold on to.
> But I'm imagining that, especially the smaller the team, and the more you wanted to set all of this up with minimal
> people, this would be a powerful lever [?] for that.

> I spend a lot of time responding to warnings and alerts, and then tweaking our orchestration pipeline so that they
> happen less often. So, just making sure we had observability into all of that and the ability to tweak things when
> they break. ... Just making sure we're not locked out of any piece of that, that we have full ability to tinker and
> improve: that would be big to me, too.

**The Gen AI section**

Marcel asked why Brandon had skipped "Why use Pixeltable to build Gen AI application services":

> Initially I was skipping to the end, because I really liked that other part. ... I may have just been too excited to
> get to what was below. And I think also, honestly, for me the ML applications are more applicable. So this didn't ping
> me quite as brightly.

Marcel asked for a better term than "Gen AI applications":

> This is probably a very good way to do it. I'm a little bit AI-skeptical. ... That said, as a sales pitch, I would
> absolutely lead with this, because this is the way to go. And the parts calling out the minimal stack. And this is
> something that I should have read more carefully the first time through: "minimal request latency." It's easy to build
> tooling that just induces a lot of latency, so this is important to me.

Marcel asked whether "prevents the most common operational failures" makes sense, and whether it is a nice-to-have or
solves a real pain point:

> I feel like it's nice to have, and this is something I would love to dig deeper into, with further evaluation. ... But
> as soon as I change something, how many things do I have to change to get off that happy path and induce new failures?
> That's just a question in the back of my mind. But this is good. This is what I feel is the core proposition here: all
> these pieces take so much wrangling, and Pixeltable has done the wrangling.

Marcel explained the claim with the example: the audio column always contains playable audio, and passing a text or
document column to the transcription model is a type error, much as the Rust compiler rules out certain memory errors.
Brandon:

> Yes. And I think that's what I take away when I see this: that is the promise of this. I don't have to specify sample
> rates or encodings or anything like that. ... That's both the promise and also, always in the back of my mind: how
> hard would that be to break? How wild would I have to get before I violated some assumption there?

**Agents**

Brandon raised agents himself:

> I'm also trying to channel other engineers who are very AI-forward: the notion of being able to do with one pair of
> hands what would have taken a dozen is really appealing. ... So I think the point is that the specification file is
> terse enough, and the interaction with it is short enough, that it's a really crisp handle for AI to get in. ... I
> don't know how to communicate that briefly; I'd have to give that more time.

Marcel said that the API was designed for agents, and that the README doesn't say so: type checks catch mistakes early,
agents discover functions through the CLI, and error messages suggest a fix. Brandon:

> I think the notion of "here's a tool to do this that is built for agents": it's got an emphasis on evals and
> verifiers, it's built to be naturally constraining in a productive direction, and it's built to have its functionality
> discoverable by agents. ... If I'm a coder who likes to think of myself as a master of puppets who sends agents forth
> to do things, and you're saying, "Hey, this will give your agent very long arms in this multimodal data area, and let
> it use all of these tools in a very effective way," I think that would be a good pitch.

At the end, Marcel listed his takeaways: the scaling limits, a description of how scaling works, and the limits of
extensibility.

## Vinod Anbalagan (2026-12-11)

Data analyst in supply chain, then machine learning: an internship, and research at Cohere's open source lab on whether
language models understand nuance and culture. Now preparing for a PhD in robot learning, and not working for a company.
He knew Pixeltable from Hugo's podcast and had used the skill. He also read the README just before the call, so Marcel
asked him to read it as a new user would.

### readme-new-4.md (the only README)

**1. Describe Pixeltable**

> I feel like it does all the things I need: it does RAG, it does transcription, and I can do all this with my agent. So
> I would say it's automating agentic multimodal workflows.

**2. Applications**

> Yes. The one I was talking about: robot learning is one. And two: when I fine-tune vision-language models, I have to
> make a dataset. ... That job would be done like this with Pixeltable. It'll be super fast if I could import a VLM and
> do the annotation, and calculated columns as well ... I haven't been thinking about apps in the last year or so,
> because I've been thinking about how we make a golden dataset and how we can use that to fine-tune models.

**3. What would keep you from using it**

> Scale. I'm still not sure how fast it would be. So, speed and scale, if I have to do it in large volumes. And also, I
> would like to know: does it happen on my device, or is it happening in the cloud?

**4. Unanswered questions**

> I think in terms of text, it answered whatever I need: how it's used, what it is and what it is not. Something I would
> love to have is a small demo video at the top about the top five features. It could be fast, whatever, seconds to a
> minute, showing the top five features of Pixeltable.

Comments while reading:

> The first thing is: I wonder if this part is for an agent or for me.

He meant the "For agents" link at the top, and came back to it after the questions.

> The first thing I'm thinking is that here I would want to say it more prominently, because a lot of students and
> researchers would use Pixeltable, and they might not always have Anthropic and OpenAI. They might use small models
> from Hugging Face [?]. So I think it would be a good option to explicitly say: we also have local models.

> Oh, that's great: "Where is my data stored?" It's one of the first questions I had when I started with Pixeltable.

> "How does this scale?" Oh, yeah, that'll be really good to have, about scale, because I do have a use case that I
> don't think Pixeltable talks about yet. A huge space in AI research is dataset formation. ... So that is something I
> thought could be added: how to build a dataset with Pixeltable, so that it could be done at scale.

Marcel pointed him to the ML example and asked whether it shows a PyTorch export. Neither of them saw it at first; then
Vinod found `to_pytorch_dataset()`:

> Something I would do often is to build things and send them to Hugging Face as Parquet [?]. So, yeah, it's great to
> have this in there.

### After the questions (00:23)

Marcel started to ask about the old README, which Vinod had read before. After a short break, Vinod went on to links and
agents instead. Marcel didn't ask the four questions again.

**Links and agents**

> I went into the "For agents" link. I wasn't sure if it stayed raw for a reason: the "For agents" link goes to a raw
> Markdown file. So I was not sure if it was for me or for an agent, or if it has the MCP information.

> The documentation is great, though. So I wonder if the "For agents" link could point at the documentation link for
> agents. That would be ideal as well, because the "For agents" documentation section is quite detailed.

Marcel agreed that the README needs more links, perhaps in the top sections. Vinod described the documentation of
Adaption, a company that builds synthetic datasets:

> Now they have an interface with Claude Code or Codex: you can go into Cursor and just add how to make a dataset with
> them.

> They integrated MCP as well, so that it made workflows fluent.

Marcel mentioned the MCP server, the skill, and `pxt skills`, and said he should link them from the README.

**Benchmarks**

> Something else that would be great to add: how fast is it? Maybe benchmark the speed of it on something, because
> that'll be a great invitation for people.

**2. Applications**

At the end, he described his own Pixeltable project:

> I took a silent film, and then I asked a model to find foley for it. I take a frame, and I used a model to explain
> what's happening in the frame, and then I used another model to fetch sounds I can add for the frame: like adding
> foley to a silent film.

Marcel's takeaways: the demo video and more links in the README.

## Christian Beedgen (2026-12-11)

Not an ML engineer, and his company's work isn't multimodal: that morning, he had added categorization to the entity
extraction in case investigations, and the AI had written evals for it as unit tests. He knew a little about Pixeltable
before the call. The transcription starts as he begins to read, and the transcript omits the end of the call, which was
about other topics.

### readme-new-4.md (the only README)

**1. Describe Pixeltable**

> It's like dbt but for media and AI. ... If you are working with a lot of workflows that involve multimodal workflows
> that involve inference, and you need a way to track what the f\*\*\* is actually happening, you can basically do this
> with Pixeltable, because it is a database underneath, versus random scripts [?] that nobody understands anymore.

**2. Applications**

> I am not really very multimodal and I'm not really an ML guy. ... One of the things that I have actually been doing
> this morning is updating some of our case investigation stuff, the entity extraction, and added categorization to it,
> and I'm trying to basically prove that with a prompt it does the right thing. So the AI wrote me a bunch of evals for
> it, basically as unit tests, and now I'm thinking maybe it could be useful for that, but I would have to think about
> that more.

He also described two hobby projects. His UniFi Protect cameras record clips of animals around his house, but they don't
say which animal:

> I mean, nerd Christian could imagine maybe just prototyping something with Pixeltable for that, and basically it pulls
> the latest snippets from the UDM, uploads them and then runs that.

> Well, the other thing I could imagine is use it to download songs and run one of those splitter things ... we can now
> demix audio, right, and the stems basically. And instead of doing it on demand, just basically dump a bunch of files
> into a folder, set up one table once that basically does the demix ...

**3. What would keep you from using it**

> I mean, I need a reason for it, but let's assume I have a reason. I mean, honestly, I would probably just point Claude
> at it at this point. So, if Claude doesn't understand it, that would keep me from using it realistically.

**4. Unanswered questions**

> I know what I'm going to say next is going to be upsetting, but it's still not really clear: why, what is it and why
> do I want to do it? You know, what are sort of three killer use cases that this allows me to do, right?

Marcel suggested a "What can I do with Pixeltable?" section after "What is Pixeltable":

> Yeah, I would probably put it even at the top. ... Because if I don't even know what it does and you dump me straight
> into "multi-user transactional data management system," you know, average Joe Python weekend hacker is probably just
> going to be like...

Marcel said that near the top might be good enough.

Comments while reading:

> Okay, so "multi-user, transactional database management system." You can also store media. So, this is pretty well
> written. This doesn't read like slop.

> This starts with what it is, right? But I don't really know what I can do with it.

On "AI-optimal DevX" in "What's included":

> I would call this developer experience.

> Yeah, there's a lot of how here in general, versus why. So I think for somebody coming in completely cold, my initial
> sense is still that you might want to start with three sample use cases up here to get people excited.

In step 2, he wasn't sure whether `Sentences` and `Frames` are new tables or columns of `Videos`:

> And now I would be wondering whether this is actually a new table, or whether, given that it says "base=Videos" here,
> that means that there's no columns added to the other table ...

> So I guess these are separate... These are probably just new tables, but with foreign keys or something into the
> videos, so that I can look at this video and then link it and then list the sentences.

> Yeah. And look, this is considerably less magic. Like, this is considerably less confusing than the last thing you
> showed me, because I think here it just sort of shows the steps ... One thing I could imagine is that for the
> impatient, which is probably all of us to some degree, just give a quick summary of what the steps are, right? ... So
> basically, we're going to show you this in four steps, and then a brief thing as to what each step is.

In step 4:

> I would much prefer uv, frankly, because pip always f\*\*\* me up.

Marcel said that uv works.

> I think you probably want to at some point here say: and now you go to this URL and search for it, right? Now go to
> this URL to upload the first thing, and then go to this URL to search something. At this level, when people curl [?]
> things on the command line, they can probably tease it apart, but most folks will probably just copy-paste this and
> not fully understand what the routes are and stuff.

> Yeah, I feel like this "Why" thing should go to the top. I'm not sure that this is the optimal benefit statement for
> somebody that comes in cold. But these are just notoriously hard to write.

On `TableModel` and the PyTorch `model` in the ML example:

> Oh, this TableModel thing here just says this is actually a table. This is confusing, because it says model here and
> then you say model there, but there's two different models.

### After the questions (00:18)

**The tagline**

Christian asked about "A database system for Gen AI applications":

> The interesting thing about this is that it is obviously a database, and I know that part is pretty crucial about it,
> right? But it's also a runtime, right?

Marcel agreed that Pixeltable is an orchestration system too: the data you generate ends up in the database
automatically.

> The database system might just be too narrow. People might just think: oh, but why do I need another database? I have
> Supabase [?], or I have, I don't know, Postgres, or whatever the f\*\*\*.

Marcel asked what else to call it:

> Maybe "database and runtime system," you know, because you are serving applications.

Marcel said that "data infrastructure for Gen AI applications" would be too general:

> No, like just literally, you know, like: it's a principled way of building applications that's based on a multimodal
> database, something like that, right? I know that's not short enough, but you might be able to sort of slam that
> around a bit more.

**Dataset curation and evals**

Marcel mentioned dataset curation as the other use case, with an eval as a typical example. Christian:

> Dataset curation would be like: okay, which snippets from various... like, maybe we get a couple customer traces and
> this and that, can we use for evals, and how do we map that, and the version that.

> And then you tell it: okay, in our case it's these case investigations, pull in three more and see whether the
> classifier, the sort of pseudo-classifier we have, still works. Of course it breaks, and you start changing the
> prompt. There's also the versioning of that, right?

Marcel's takeaway: a "What can I do with Pixeltable?" section near the top. Christian said he would probably go through
the installation steps himself later.

## Sam Pullara (2026-12-17)

Comes from the coding agent side. About 15 minutes before the call, he had told his agent to port his app Remember When
to Pixeltable, and he had probably seen the README before ("I must have seen it before"). He read the README on GitHub,
as PR #2132 merged it. The call also covered the port, before and after the reading.

### README.md from PR #2132 (the only README)

**1. Describe Pixeltable**

> Pixeltable helps your agents build multimodal pipelines.

Before asking, Marcel said that the questions wouldn't work well on Sam, because he knew Pixeltable already.

**2. Applications**

> This was an example: turning Remember When into an app.

**3. What would keep you from using it**

> It needs to be faster.

His port ran far slower than the native app:

> Pixeltable is extremely slow for doing the work that Remember When does.

> The native version does about 10,000 per minute or more.

**4. Unanswered questions**

> The error stuff was at the very end, but that was one thing I noticed was missing at the beginning. There are some
> definitions of things... if they were explained more naturally in English, with references to their real names,
> like...

On UDFs:

> Every function is user-defined, but what do you mean? ... Maybe there's a better way to describe it, like "if you need
> to do custom logic for your use case." That's what they're for, right? Custom processing for your stuff. People need
> to know why they would look at the UDF documentation.

On primary keys:

> And the primary key stuff: it wasn't really explained why I would want that. Why isn't it the name of my video? How am
> I supposed to find this? I don't even know what these UUIDs are. Why would I use them as the way to look something up?
> Am I supposed to guess one?

Comments while reading:

On the About text in the sidebar of the GitHub repository, "The backend agents build with - Multimodal database,
orchestration, and serving in one file," which Marcel has since changed:

> That's a little awkward as the About.

On "serves them over HTTP" in the opening paragraph:

> "serves them": on the web? As an API, as a web API?

On "What can I do with Pixeltable":

> I would also highlight things like complex multimodal pipelines. You're talking about how you're an orchestrator. I
> would mention pipelines in here, as something you would replace with this.

On "Multi-user, transactional database management system":

> Normally it's local, like I'm running it right now. It is multi-user in theory, but that's not the way I use it out of
> the box.

On "locally or in S3":

> I would change "S3" to "object stores," and then in parentheses list the ones that are supported.

On "computed columns and views":

> But for many people, this may be an introduction to the terms, as they may have never made a computed column or view.
> Most people who use databases have probably only used static views, is my guess.

On coding agents:

> I wonder if people want to see coding agents specifically as integrations, from the other side. Coming from the coding
> agent background, I'm going to quickly scroll up here and see if there's a skill. I don't see one, and it hasn't been
> mentioned yet, so I don't know how to teach my agent...

> Cursor doesn't exist anymore, but that's okay. ... I would make sure that you're grabbing the agent of the day, so
> Antigravity should probably be in that list now.

On "UDFs/UDAs" in "What's included":

> I don't know if this includes custom ones.

On the SDKs:

> Someone might wonder: what do I do if all my stuff's written in Rust now?

In Example 1:

> This is much longer than I [expected].

> I import whisper, import uuid7. It's a little bit of boilerplate that's going to be confusing. This was introduced out
> of nowhere: a primary key for this stuff. Why is that necessary?

> One thing that people might wonder is: what happens if there's an exception? We haven't really talked about that, like
> if it runs out of memory.

> This is very implicit, but okay. I guess that's something you just have to know about string_splitter. And it doesn't
> look like I can name it, which makes me wonder: what if I have two string splitters?

On the search handler, which returns the sentences and the frames as two lists:

> I would probably wonder: what would be a nice way to combine those two? How do I find the very best match?

On the installs in step 4:

> Since it's all declarative, it'd be pretty cool if it could install stuff for me, without me having to know what to
> install.

> Without looking at this document each time, how would I know that? It's awkward. Since it's all declarative anyway, it
> ought to be able to declaratively install its dependencies somehow.

In Example 2:

> Still, some of the tables had primary keys and some of them don't, and it's not exactly clear what the primary [key is
> for].

On "When not to use Pixeltable":

> This isn't to replace Postgres. Good. It's not Snowflake. That's understandable. That's pretty short.

On the FAQ:

> One of the questions they might ask is: how do I use my subscription with this, and is that legal? You shouldn't, and
> it probably isn't. Ah, here's one of my questions from above: "the whole insert fails and stores nothing." Very good
> description.

### The Remember When port (00:00 and 00:25)

**The Postgres upgrade**

Before the reading, Sam reported that the port stopped because Pixeltable didn't upgrade its Postgres, maybe because of
an old vector index:

> But I would have expected a migration to occur.

Marcel said that Pixeltable has migration code and migration tests, but maybe none for the vector index.

**Performance**

The port used no CPU and no GPU. Sam shared the repository with Marcel, who wants to debug it. The agent's code creates
its tables with create_table calls, and Marcel said that it should have used a class-based schema. Sam had pointed the
agent at the Pixeltable directory, not at the skill. With the skill installed, the agent found that the port opens a
SQLite file on every row, and it planned a rebuild. Sam wanted to keep the schema; Marcel recommended a redesign,
because the old schema refers to UDFs that the agent had already identified as wrong. Sam will keep pushing to the
shared repository:

> But I don't think you'll get as fast as mine.

Marcel expects the rebuild to set a reasonable baseline; from there, they can see where Pixeltable has to improve.

## Yuying Zhang (2026-12-21)

Leads the architecture and development of the query optimization infrastructure for Google's F1 query platform. C++ is
Yuying's strongest language, with Python for prototyping. Alison Hill ran this interview; Marcel didn't attend. The
transcript and this summary omit the details of the application Yuying is building.

Alison's format differed from ours. The call started with Yuying's background and applications, Alison answered Yuying's
questions during the reading, and Alison asked only two of the four questions. So this section has questions 1 and 3 as
Alison asked them, a note on Yuying's applications under question 2, and Yuying's questions among the comments while
reading. Question 4 is missing: Alison answered each question as Yuying raised it, so none were left unanswered at the
end.

### README.md on main (the only README)

Yuying read either 907885f4 (`readme-new-8.md`) or 8e7271fd (Alison's PR #2142): PR #2142 reached main at about the time
Yuying opened the README.

**1. Describe Pixeltable**

Alison asked how Yuying would describe Pixeltable to a peer at Google, and what Yuying had thought it was before the
call. Alison had explained error handling during the reading, which shaped the answer:

> When we first joined the call, I thought of Pixeltable primarily as a multimodal database with integrated AI model
> execution and vector search: essentially a convenient way to combine PostgreSQL, a vector database and machine
> learning libraries.

> If I were describing Pixeltable to a colleague at Google now, I would call it a declarative data processing and
> orchestration system for multimodal workflows, built around database abstractions. What differentiates it for me is
> the ability to treat computational failures as queryable data and selectively recompute affected results.

**2. Applications**

Alison didn't ask this after the reading. At the start of the call, Yuying described two applications in development,
one for video search and one for manufacturing quality inspection; their details are omitted.

**3. What would keep you from using it**

Alison asked twice. During the reading:

> So it's not going to be an immediate blocker to adopting Pixeltable for the prototype. What I would consider before
> committing to it for production would be scalability, execution control, query [?] optimization and model lifecycle,
> things like that.

At the end of the call:

> Mostly nothing at this moment. I don't see anything that would stop me from using Pixeltable for the initial prototype
> of [the application].

Comments while reading:

On the Videos table in Example 1:

> The one thing that stands out to me is that you're treating model inference as part of the data schema rather than a
> separate processing pipeline. I really like this abstraction.

> When we insert a video, does the row become visible immediately, or does the transaction wait until both audio
> extraction and transcription finish?

After Alison explained iterators and views:

> One thing I would suggest is illustrating the relationship: one parent video, multiple segment rows, and computed
> transcripts and embeddings attached to each segment.

On error handling, after Alison explained `on_error` ignore and queryable errors:

> When I initially read the README, my impression was that Pixeltable simplifies multimodal data processing and model
> orchestration. What I didn't immediately understand was that it also solves a meaningful part of production failure
> management.

> What I would recommend is adding a short section to this README: configure a computed column with `on_error` ignore,
> and query failed computations using the error metadata.

> In fact, the operational side might be Pixeltable's most compelling value proposition for me. Integrating Hugging Face
> models, generating embeddings and building vector search interfaces are relatively straightforward, I think.

On "When not to use Pixeltable":

> The statement about controlling the exact data path gives me a little pause [?], though. Coming from a query
> optimization background, I would like to understand which execution parameters developers can configure and which are
> abstracted away.

On the FAQ:

> It answers several of my earlier questions, including error recovery, retries and production deployment. I think it
> would be better to move some of these answers higher. The operational guarantees are important enough to be part of
> the main value proposition, rather than something developers discover at the bottom of the README.

On retries:

> But what matters to me isn't just having automatic retries; it's having intelligent, granular and observable recovery.

Yuying agreed to a follow-up call with Marcel.
