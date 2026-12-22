# TerraWatch | Group 7 speaking script

## How to use this script

This is written the way you'd actually say it out loud, not as bullet points. Read it aloud a couple of times until it feels like your own words. You don't have to say it word for word: if a sentence comes out differently on the day, that's fine. Keep the numbers exact, though.

- **Words in [square brackets] are actions.** Don't read them out. They tell you where to point, when to pause, or what to click.
- **Each new paragraph is a natural breath.** Pause briefly between paragraphs. Pausing feels long to you but normal to the listener.
- **"In one line"** at the end of each slide is your fallback. If you blank out, say that sentence and hand over.
- **Lines marked (optional)** are extra explanations. Use them if the panel looks confused or you're ahead of time. Skip them if you're running late.
- **Handoffs.** Each speaker ends by naming the next person. That's Shoaib's cue to move to the next slide.

## Running order for Google Meet

We have 40 minutes before questions. Aim for about 18 minutes on the slides (including pointing and handoffs), about 16 minutes of live demo, and a one-minute close. That leaves five minutes of slack for loading and interruptions. The panel gets the remaining 20 minutes for questions. Rehearse once with a timer. **Timing warning:** the slide script below is about 3,800 words. Read at a natural pace (around 140 words a minute), that's roughly 25 minutes, not 18. Before the day, either borrow about 7 minutes from the demo (cut the blur/haze toggle and the Gradio interface), or trim the slide script. To trim, drop the (optional) lines first, then say only the first sentence or two of each explanation and keep the "In one line" summary.

Shoaib shares one browser window throughout. Open TerraWatch.html locally and press F for full screen. Arrow keys or Space move between slides, and Home and End jump to the first or last slide. Press F again and switch tabs for the demo. Keep this script on a second device. If the browser blocks local files, use the PDF instead.

| Elapsed | Slides | Who |
|---|---|---|
| 0–2 | 1–2 | Shoaib sets up the problem |
| 2–4 | 3–4 | Priyanshu explains the data and the overall system |
| 4–7 | 5–7 | Sarthak explains the change detector and the stress tests |
| 7–9 | 8–9 | Sujal explains the captioner and its metrics |
| 9–10 | 10 | Priyanshu shows the image crops |
| 10–12 | 11–12 | Shoaib explains how claims are checked |
| 12–13:30 | 13 | Priyanshu explains the human review |
| 13:30–15 | 14 | Sarthak explains where the system fails |
| 15–16:30 | 15 | Sujal explains speed and deployment |
| 16:30–18 | 16 | Shoaib opens the application |

**Private rehearsal check.** The instructor message we received reserves 23 December, 7–8 PM. Shoaib mentioned the 24th, so check the current Meet invite. Slide 16 describes the team's expected presentation setup. Before you use that wording, run a real GPU escalation, check the service log for the device and model, and submit a Gradio pair that gets a ZeroGPU allocation. If either fails, skip slide 16 and go straight from slide 15 with: "Let's open the workspace and look at the evidence behind that first caption." The CPU timing on slide 15 holds up on its own either way.

# Spoken script

## Slide 1 · Shoaib · TerraWatch

Good evening, everyone. We're Group 7, and this is TerraWatch.

Let me start with a small scenario. Imagine it's your job to keep track of new construction across a whole district. Every time new satellite images come in, you get two pictures of every site: one from before and one from after.

There are AI models now that can look at those two pictures and write a sentence about what changed. That sounds really useful. But here's the catch. Say that sentence contains three facts. How do you know which of those three you can actually trust? Which ones could you safely put in a report?

That question is what our whole project is built around. We're not just asking whether a model can describe a change. We're asking whether we can check each part of what it says.

Let me show you a real example. We'll come back to this exact image later in the live demo.

**In one line:** an AI can describe a change, but we need to know which parts of that description are actually backed by the image.

*Evidence: LEVIR-MCI / test_000123*

## Slide 2 · Shoaib · What changed in this clearing?

[Pause for about five seconds and let them look. If the swipe slider works, drag it slowly between the two dates. Then point at the upper left.]

Look at this clearing next to the tree line, up here in the top left. In the before image it's empty ground. In the after image there's a roof.

Now read the sentence our model wrote: "some buildings appear in the woods."

It sounds like one simple statement, but it actually packs in three separate claims. One: a building appeared. Two: there's more than one, because it says "some buildings". Three: the surroundings are woods.

And these three claims aren't equally easy to check. Our detector was trained to find buildings, so it can give us real evidence for the first claim. But it was never taught what a forest is. It has no woodland category at all. And when it sees one connected roof shape, it can't tell you whether that's one house or several houses joined together.

So the person reviewing this needs to know exactly where the evidence stops. That's what TerraWatch is designed to show.

A quick word on scope. We only look at visible changes to buildings and roads. We can't tell you who owns a building, whether it had permission, or whether it's legal. None of that is in the pixels.

Priyanshu will now show you how we turned this into something we could actually measure, starting with the data.

**In one line:** one sentence can hide several claims, and our detector can only back up some of them.

*Evidence: LEVIR-MCI / test_000032 / TerraWatch sample caption*

## Slide 3 · Priyanshu · How we separated training and test scenes

Thanks, Shoaib.

We used a dataset called LEVIR-MCI. The reason we picked it is that everything for one location is tied together under a single ID. You get the before image, the after image, a pixel map marking exactly which pixels are road changes and which are building changes, and five descriptions written by people.

Each image is 256 by 256 pixels, and each pixel covers about half a metre on the ground. So one image shows an area of roughly 128 metres by 128 metres. That's detailed enough to see individual roofs.

[Point at the numbers on the slide.]

We started with 10,077 image pairs. First we checked that all four files for every pair actually opened and decoded properly. But the bigger problem was labels that contradicted each other. In 511 cases, the written caption and the pixel map disagreed about whether anything had changed at all. Picture a caption that says "nothing changed" while the map marks a new building. If we train on that, we're teaching the model to contradict itself.

We also found the same scenes repeated in the data, including five groups of duplicates where the same scene was in both training and test. (optional) That's a bit like a student seeing the exam questions while studying: the test score looks better than it really is.

So we kept the test copy where the labels agreed, and we set the conflicting records aside. Some pairs broke more than one rule, so in total we removed 533 pairs. That leaves the 9,544 you see here: 6,444 for training, 1,242 for validation and 1,858 for the final test. All five captions always stayed with their own image pair. We used validation to choose our settings, and we only ran the final test once, at the end.

**In one line:** we removed contradictory and duplicated pairs so the test results would be honest.

*Evidence: M2 §§5–10 / LEVIR-MCI and LEVIR-CC*

## Slide 4 · Priyanshu · Two models examine the same scene

Here's the whole system in one picture. Let's follow it from left to right.

[Point at "Two dates" on the left.]

We start with the two images, and we always keep them in time order. That matters more than it sounds. If you swap before and after, a new building turns into a demolished one.

[Point at the two middle boxes.]

Then the two images go down two separate paths at the same time. The first model, BIT, answers the question "where did something change?" Its output is that coloured map of changed pixels. The second model, RSCaMa, looks at the same two original images and writes a sentence describing the change.

The important part is that these two never talk to each other. The map doesn't tell the caption model what to say. (optional) Think of them as two witnesses interviewed separately. If their stories match, that's reassuring. If they don't, we know exactly where to look.

[Point at "Match claims to regions".]

Next, we break the sentence into individual claims and find the matching area in the before and after images.

[Point at "Verifier".]

Finally, the verifier decides for each claim: accept it, reject it, or defer it to a person. The app always keeps the model's original wording, so an analyst can still read a claim we rejected.

One more thing that's easy to miss. For evaluation, we compare against the dataset's answer key in a separate step. We never give that answer key to the verifier while it's running, because that would be cheating.

Sarthak will now take you through the first path: the model that finds where things changed.

**In one line:** one model maps the change, another describes it, and the verifier checks the description against the map.

*Evidence: M3 §§2–4 / M6 §2*

## Slide 5 · Sarthak · BIT maps changes to roads and buildings

Thanks, Priyanshu.

[Trace the road from the earlier image to the later one, then point at the third image.]

You can see a new road appear between these two images. The third image is what our detector predicted, laid over the later picture.

So how does it work? First, both images go through the same image encoder, a network called ResNet18. Same network, same weights. (optional) It's like using one pair of eyes to look at both photos instead of two different people. Because the same "eyes" look at both, the features at the same spot in each image can be compared directly.

Then BIT, which stands for Bitemporal Image Transformer, compresses each image into a small number of tokens. You can think of tokens as a short set of notes summarising the scene. Then a step called attention lets every pixel check those notes from both dates. So when it decides about one pixel, it has the context of the whole scene. Finally, it labels every pixel as one of three things: background, road change or building change.

Now, here's the hard part. About 91 percent of all the pixels are plain background, where nothing changed. A lazy model could just predict "no change" everywhere and still be 91 percent accurate, while missing every single change. So ordinary accuracy is useless here.

To deal with that, we trained with two loss functions together. Focal loss makes the model pay extra attention to the pixels it keeps getting wrong. Dice loss rewards it for matching the shape of the changed area as a whole.

And to measure results we used IoU, intersection over union. You take the overlap between what we predicted and what's really there, and divide it by the total area covered by either one. A hundred percent is a perfect match. We calculate it separately for roads and for buildings and give the two equal weight, so the smaller road class doesn't get drowned out.

**In one line:** BIT compares both dates with the same network, and we trained it so it can't cheat by predicting "no change" everywhere.

*Evidence: M3 §4 / M4 training design / LEVIR-MCI test_000789*

## Slide 6 · Sarthak · 33 full-data training runs

We didn't just train one model and hope for the best. We ran 33 full training runs, each using all 6,444 training pairs. Across detection and captioning together, that's 681 epochs. An epoch is one full pass through the training data.

For the detector, we varied things like the learning rate, the batch size, the loss function, the learning-rate schedule, and when to start fine-tuning the pretrained part of the network. We also trained completely different architectures, both convolutional networks and transformers, to compare against.

[Point at the table.]

This table answers one specific question: was our result just luck? Every training run starts from a random starting point, called a seed. So we kept the exact same recipe, called D03, and only changed the seed. The three results are 74.54, 74.15 and 74.00 percent. That's a spread of just over half a percentage point. So the recipe is stable. It's not a lucky draw.

In that recipe, the new part of the network learned at a rate of three times ten to the minus four, and the pretrained backbone learned ten times slower. (optional) The backbone already knows a lot from pretraining, so we only nudge it gently, while the new part needs to learn faster.

Our selected run reached 74.54 percent overlap on validation. We fixed that exact checkpoint before touching the test set.

Now, the next slide shows why choosing a model wasn't as simple as picking the biggest number.

**In one line:** 33 runs, and when we changed only the random seed, the result barely moved, so it's not luck.

*Evidence: M4 detector sweep and seed repeats / M6 executive summary*

## Slide 7 · Sarthak · BIT won 12 of 17 stress tests

Each number here is that same overlap score, averaged over roads and buildings. We're comparing BIT against a strong alternative, a Siamese U-Net we call A03.

[Point at the first row.]

I want to be upfront about this first row. On clean test images, A03 actually beats BIT, by eight tenths of a point. Another baseline, A01, did even better at 77.36 percent. So we can't claim BIT is the best on clean images. It isn't.

So why did we keep it? Because real satellite images aren't always clean. So we stress-tested the models. We deliberately damaged the test images to imitate a bad satellite day: lower resolution, blur, haze.

[Point at the half-resolution row.]

Look at half resolution. That's the kind of detail loss a real analyst might deal with. BIT keeps about 72 percent, but A03 drops to about 60. With severe blur both models struggle, but A03 collapses to under 7 percent while BIT holds on at about 40.

[Point at the haze row.]

And this last row is a fair counterexample. With haze, A03 does better. We're showing it because it matters.

Overall, BIT won 12 of the 17 conditions. These stress tests were run after we'd already chosen the model, so they don't change the choice. What they do tell us is when to trust the model and when the app should show a warning.

Sujal will now explain how the system turns an image pair into a sentence.

**In one line:** BIT isn't the best on perfect images, but it holds up much better when images are degraded, except in haze.

*Evidence: M5 / 1,858 test pairs and selected stress conditions*

## Slide 8 · Sujal · False alarms on unchanged scenes

Thanks, Sarthak.

Here's something about caption models that surprised us. They can write a really convincing sentence about a change even when the two images are basically identical. So the most revealing test is to show the model pairs where nothing changed, and see how often it makes something up.

[Point at the RSCaMa steps on the right.]

Our captioner is called RSCaMa, and it works in three steps. First, a pretrained image model called CLIP turns each image into a set of features, basically a numerical description of what's in it. We keep CLIP frozen, meaning we don't retrain it. We keep what it already learned. Second, a component called Mamba compares the before and after features and learns what's different. (optional) Mamba is a newer, efficient way of processing sequences. It plays a similar role to a transformer. Third, a text decoder writes the description one word at a time.

We compared nine full training runs for the captioner. We trained with all five human captions for each pair, and the model's vocabulary is only 388 tokens, built from the training captions. That's small, because these captions are quite repetitive. We also compared the frozen CLIP against partly fine-tuning it, and tried different optimiser settings. The winner, C06, used an optimiser called AdamW with a learning rate that gradually slows down, called cosine decay.

[Point at 3.57%.]

The result we care about most: on unchanged test scenes, it invented a change only 3.57 percent of the time. That's about 38 percent of the rate of the original reference recipe we started from, so roughly a two-and-a-half-times reduction. But 3.57 percent is still a real source of false alarms, which is why we also measured the opposite problem: changes it misses.

**In one line:** our captioner rarely invents changes on unchanged scenes, but rarely isn't never.

*Evidence: M4 caption experiments / M5 unchanged-scene analysis*

## Slide 9 · Sujal · A fluent caption can still miss a change

[Point at the two scores on the left.]

These two numbers are the standard ways people score caption models. Both measure how similar our sentence is to the human-written ones.

BLEU-4 counts matching runs of words, up to four words in a row. BERTScore compares meaning rather than exact words, so if we say the same thing in different words it still gets credit.

Both of our scores are good. But here's the problem: neither score tells you whether the facts are right. Imagine the reference says "two houses were built" and the model says "three houses were built". Almost every word matches, so the score barely moves, but the fact is wrong.

There's a second trap. A model that always says "nothing changed" would look excellent on all the unchanged images. (optional) In fact, a dummy that always says "no change" already gets a BLEU-4 of about 0.51 on this data, just because those captions are so repetitive.

[Point at 11.78% on the right.]

So this number is the reality check. On scenes where something really did change, our captioner missed it 11.78 percent of the time. That's roughly one in eight.

That's exactly why we always keep the detector's map next to the text, even when the caption says nothing changed.

Priyanshu will now show how we use both sources together to check individual claims.

**In one line:** high caption scores mean the wording is similar, not that the facts are right.

*Evidence: M5 caption evaluation / 1,858 image pairs*

## Slide 10 · Priyanshu · The roof is visible. What about the woods?

[Point at the same spot in the two crops.]

This is our opening example again, zoomed in. You can see the roof sitting on what used to be part of the clearing.

So how does the system check a claim? First it breaks the caption into parts: what the object is, what happened to it, where it is, and how many there are, whenever the sentence gives that information. For "some buildings appear in the woods", the object is buildings, the action is appear, the quantity is "some", and the location is "in the woods".

Then it uses the detector's predicted class and location to find the matching region in both images. We deliberately crop a bit wider than the change itself. A really tight crop might just show a bright edge, and you wouldn't be able to tell it's a roof.

Next, we run some simple image checks using OpenCV. They compare brightness and edges between the two dates, and flag things like poor visibility or images that don't line up. Think of these as reasons to look closer, not as proof.

What they can't do is count houses that share a roof. And "in the woods" describes the setting. It doesn't prove that trees appeared or disappeared between the two dates. So we show that part of the claim separately, for a person to review.

Shoaib will explain how the system decides what to do with each claim.

**In one line:** the crops back up the roof, but not the woods or the number of buildings, so those go to a person.

*Evidence: M6 visual evidence / LEVIR-MCI test_000032*

## Slide 11 · Shoaib · How the verifier handles each claim

Thanks, Priyanshu.

[Point at the table row by row.]

The verifier starts with the cheap, simple question first: does the object the caption mentions match the region that actually changed, and is the image good enough to judge?

If the road or building evidence is clear, we accept the claim. If the images contradict the caption, we reject it. Those cases are settled straight away, without any expensive model.

If the evidence is ambiguous, then we call in a bigger model called Qwen3-VL. It's a vision-language model, meaning an AI that can look at images and answer questions about them. We don't retrain it, we just ask it to look at both dates. All the cut-off points for these decisions were fixed on the validation set beforehand.

And some questions go straight to a person. Exact counts, or land cover like woods that we have no labels for. Sending those to a bigger model wouldn't help, because the missing piece isn't model size. Even a bigger model would still leave us without labels for individual buildings, or any ground truth for vegetation. So we defer them directly.

That also means one image pair can stay open for review even if one of its claims was accepted.

(optional) It works a bit like a hospital triage desk. Most cases are handled at the front, and only the tricky ones get sent to the specialist.

[Point at the bottom line.]

In our test on 185 claims from 150 image pairs, just under one in ten, 9.73 percent, actually needed the big model. That's the practical reason for this design.

The next question is obvious: were the claims we let through actually correct?

**In one line:** easy claims are settled with the map, tricky ones go to a bigger AI, and the ones nobody can check go to a person.

*Evidence: M5 verification audit / 150 test pairs*

## Slide 12 · Shoaib · Which claims matched the reference labels?

These bars show accepted precision. That means: out of all the claims a method said yes to, what percentage turned out to be correct according to the dataset's labels.

[Point at each bar in turn.]

The first bar is the raw captions with no checking at all: 73.51 percent. The second is asking Qwen directly about every claim: 78.82 percent. The last two both use the detector's map. Checking against the map alone gives 93.66. Our hybrid verifier gives 93.94.

So notice where the big jump happens. It's when we bring in the map. Our hybrid is only 0.28 points ahead of using the map alone. I'll be honest: on this sample, that's not a decisive win over the map on its own.

There's also a catch with this kind of number. Each method accepts a different set of claims. A method could look very precise just by refusing to decide on most claims. So precision on its own can hide a lot of deferring.

So why keep the hybrid? Because it handles the ambiguous cases explicitly, and it always records a reason that a reviewer can read.

These checks are automatic, though, and automatic labels can miss things. So we also asked people to judge the evidence independently.

**In one line:** the detector's map gives most of the improvement, and the hybrid adds a clear, reviewable reason for every decision.

*Evidence: M5 / automatic reference checks on 185 claims / accepted precision*

## Slide 13 · Priyanshu · Reviewers supported 65 of 67 accepted claims

Thanks, Shoaib.

There are a few numbers on this slide, so let me take them one at a time. There are really three totals to keep in mind.

First, we picked 120 claims, and we deliberately included more of the difficult cases. Two people rated each claim independently, so that's 240 ratings to start with. Each of our four team members did sixty. Where the two raters disagreed, which happened 18 times, the claim went to a third adjudicator to settle it.

Second, out of those 120 claims, the system accepted 67. That's just under 56 percent.

[Point at 97.01%.]

And third, of those 67 accepted claims, the reviewers supported 65. So two wrong claims still got through.

Now, I want to be careful with this number. The other 53 claims were rejected or deferred to a person. So it would be wrong to say the system is 97 percent accurate across every case. It's 97 percent of the claims it chose to accept.

[Point at the interval at the bottom.]

The 95 percent interval runs from 89.75 to 99.18 percent. It's wide because 67 is a fairly small number of claims.

So this is stronger evidence about whether the facts are right than any caption score. But it also shows why analysts still need to see the original images.

Sarthak will show you where that matters most.

**In one line:** of the 67 claims the system accepted, reviewers backed 65, but that's only among accepted claims, not every case.

*Evidence: M6 final adjudication / 120 claims / Wilson 95% interval*

## Slide 14 · Sarthak · Small changes are easiest to miss

Thanks, Priyanshu.

[Point at the bars from top to bottom.]

Here we've grouped the test images by how big the real change was. The score is binary F1. It balances two questions. Of what we highlighted, how much was really change? And of the real change, how much did we find?

Look at the top bar. For the smallest changes, 1 to 250 pixels, F1 drops to about 13 percent. To put that in real terms, 250 pixels is only about 60 square metres on the ground, roughly a small extension or a shed. As changes get bigger, the score climbs, up to almost 88 percent for the largest ones.

So the practical lesson is this: if a small extension matters to you, an empty map from our system should never be the end of the investigation.

There's a second limit, which shows up when we move to a new region. We tried a different dataset, SECOND-CC, without retraining. There, about 70 percent of the changed pixels belonged to categories our model doesn't know, things other than roads and buildings. Building recall dropped to just 22.8 percent.

So the app warns users about unfamiliar imagery, haze and small changes.

If we kept going, our next experiments would be: using overlapping high-resolution tiles to catch small structures, training on more regions, adding properly labelled land-cover categories, and testing whether sending hazy images to a second detector helps. We haven't tested that last one yet.

Sujal will cover the speed and deployment side.

**In one line:** tiny changes and unfamiliar regions are where we're weakest, so the app warns about them.

*Evidence: M5 / binary F1 by changed area / the under-1% group overlaps the size bands*

## Slide 15 · Sujal · Processing time on CPU and GPU

Thanks, Sarthak.

There are two different kinds of timing on this slide, so let me separate them.

[Point at the table.]

The table times only the detector. These are milliseconds, thousandths of a second. On the same Apple M4 laptop, moving from CPU to GPU roughly halves the time, from about 44 to about 21 milliseconds.

The caption model had its own bottleneck. Its core step, called the selective scan, was running as lots of small separate operations on the GPU. Shoaib wrote a custom GPU kernel in Triton that fuses them into one step, so the data doesn't keep going back and forth to memory. On the RTX 4060, that cut caption time from 89.35 to 23.30 milliseconds. That's 3.83 times faster.

We also removed 13 embedding tables that the model never actually uses. That shrank the caption model file from 1,715 to 757 MiB, without changing any of the weights the model uses. That makes the file smaller. On its own, it doesn't make the model faster.

[Point at the 1.09 s figure.]

Now, the big number is different. It times a whole request: uploading the images, decoding them, generating the caption, and putting all the evidence together. On our Cloud Run CPU service, a warm request, meaning the service is already running and we're not counting startup, took about 1.09 seconds.

That's a CPU-only number, so it gives us a reliable fallback. It's also why we report the cost of calling the bigger GPU model separately.

**In one line:** the detector takes milliseconds, a full upload takes about a second on CPU, and our custom kernel made captioning almost four times faster.

*Evidence: M5 compute profile / M6 serving and checkpoint measurements*

## Slide 16 · Shoaib · What the analyst sees

Thanks, Sujal.

Let's finish in the actual application.

Our main workspace runs on FastAPI, and every review an analyst makes is saved in a database. The heavier vision-language model runs on a Google Cloud GPU. We also have a second version on Hugging Face using Gradio, which runs on their shared ZeroGPU service.

Whichever one we use, the goal is the same. An analyst should always be able to click on a sentence and go back to the evidence behind it.

There's also a replay mode, which loads saved examples so we can look at exactly what happened before. I'll tell you which mode we're in as we go.

Sujal and I will start with the same clearing you saw at the very beginning. Then we'll try a case where the caption disagrees with the image, and we'll record a review.

[Switch to the workspace.]

**In one line:** every sentence in the app links back to its evidence, and every review is saved.

*Evidence: M6 application architecture / presentation deployment*

# Live demonstration (Shoaib drives, Sujal narrates with him)

## 18–21 min · Shoaib · Back to the clearing

[Exit full screen. Open Workspace and choose "House in woodland", test_000032. Leave "Original" selected. Say out loud which mode you're in. If it's replay, say: "This is a saved test prediction. The app is loading known evidence so we can look at exactly what happened."]

Okay, so here's the clearing from the very beginning.

I'm going to hide the coloured overlay first. Keep your eye on the top left while I move this swipe control. See how the new roof pops out when the trees around it stay still?

Now I'll bring the overlay back at about half strength. The coral colour is where the detector thinks a building appeared. Blue would be road changes. And if I switch to "Mask", you see only what the detector marked. Notice how much of the scene it leaves out.

[Switch back to "Side by side". Expand the building finding, focus the crop, zoom in, then reset. Point at the decision score.]

This score is for this one decision only. It is not the chance that every word in the caption is true.

So the building has support. But the "woods" part still needs a person to check it. That's why the overall case says "Needs review".

## 21–24 min · Shoaib · Saving a review

[Open the woodland finding and read the explanation. Click "Review finding". Select "Request further review", enter your real name, and type: "Building footprint visible. Please check woodland context against a land-cover source." Save once. Open "Review history", search for your surname, reload and reopen. Show the latest entry. Only export from a clean demo account.]

So here's the nice part. I can agree that there's a building without signing off on the whole sentence.

I'm asking for a second look, because our model simply has no woodland label.

[Point at the two entries.]

Here's what the AI originally decided, and here, separately, is what I did and why. If another analyst disagrees later, they add a new review, and mine stays in the history. Nothing gets overwritten.

Sujal, let's try the opposite kind of mistake.

## 24–27 min · Sujal · Challenging the caption

[Shoaib picks "Possible missed change", test_000175. Show the raw caption first, before revealing the mask.]

So here the caption says the scene is the same. Nothing changed.

Take a second and look at both images yourself.

[Reveal the mask.]

Now compare that sentence with the highlighted area. The detector sees a structural change here, so the system pushes back on the "no change" claim. A rejection tells us the two sources disagree. We still need a person to look at what actually happened.

[Shoaib picks "House count", test_000389.]

In this one, the model says "two houses". But one roof can have several sections, and two houses that touch can merge into one blob in the map. To defend that exact number, I'd need separate outlines for each building or an independent visual check. So the system defers it. It's a plausible sentence, but we can't prove the number.

## 27–30 min · Sujal · Finding a small change

[Pick "Small corner structure", test_000050. Reset the zoom.]

Okay, quick challenge for everyone. Can you spot the new roof in this one?

[Pause for a few seconds, then focus the region.]

It's right here in the corner. This is the kind of case where looking at the whole image can actually hide the change. Zooming in makes it easier to inspect, but it can't add detail that wasn't in the original image.

[Show the size warning.]

And this warning matters, because, as Sarthak showed you, the model struggles with changes this small.

[If available, apply blur or haze, then go back to "Original". In replay mode, don't suggest a changed overlay came from a fresh model run. For an unchanged control, open test_000013. Only now expand the reference annotations.]

These reference labels exist for our benchmark images, so we can compare after the prediction is made. But a brand-new upload won't have an answer key like this. That's the whole point of the review workflow.

## 30–34 min · Shoaib · Live upload

[Check "System" first. Use the live endpoint. Upload T1.png, then T2.png, from data/samples/test_accepted_road__levir_mci_test_test_000789. Name it "Road demonstration". Leave the optional statement empty. This is a known test example sent through the normal upload path. Read the actual output. If the mode says replay or OpenCV, say clearly that it's the fallback.]

Now let's do a real upload. I'm sending the actual image files through the upload form, just like a user would. I've left the statement box empty, so you see exactly what the live service produces on its own.

[When the result appears:]

Here's the caption we got back. Let me compare it with the road outline and open the reason behind the decision.

The processing panel shows how long this request took. It might not match the benchmark exactly, because of startup time and the hardware it's running on.

[If verified beforehand, show the same pair in Gradio. Show a pre-checked GPU request log with identifiers and secrets hidden. Never claim Qwen ran just because a GPU is present.]

The main app keeps the review history. This second interface lets us run a pair on demand. Whether a particular request needs the bigger model depends on the decision path, not on whether a GPU is available.

## 34–35 min · Shoaib · Closing

Let's go back to that clearing one last time.

We had good evidence for the building, and much weaker evidence for the woods around it. TerraWatch makes that difference visible. It lets a reviewer inspect it, and it records what they decide.

In our difficult-case audit, people supported 65 of the 67 claims the system accepted. Those two errors, and the 53 other decisions, are exactly why the review step matters.

Thank you. We're happy to take your questions.

# Recovery and rehearsal

- **Before the call.** Turn off notifications, share computer audio only if you need it, and set browser zoom to 100%. Open the slides, the live workspace, the local fallback and the verified Gradio page in one window. Keep credentials, logs containing tokens, and personal reviews off screen.
- **Local backup.** From the repository root, in the configured environment, run `python scripts/reproduce_all.py --offline-sample`, then `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`. Open http://127.0.0.1:8000/ and check which mode it's in. Use a separate review database for rehearsal.
- **If live inference hangs for 20 seconds,** switch to local replay and say so out loud: "The live service is slow, so I'm switching to the saved replay." If the API fails completely, use slides 2, 5 and 10, plus the saved T1, T2, mask_overlay and report.json under data/samples. Never call these a live run.
- **If you're running late,** cut the second interface and the blur/haze toggle first. Keep the mixed decision, the saved review, the rejected claim and the live upload. Finish the demo by minute 39.
- **For code questions,** follow api/main.py → src/models/claims.py → src/evidence/visual_inspector.py → src/inference/verification_pipeline.py, and the audit write in api/main.py. Open REPRODUCIBILITY.md and configs/model_registry.json beforehand.

# Panel questions: who answers and what to say

The named person answers first. Others can add to it. Keep each answer short and offer to show the evidence if they want more.

**Sarthak: "Why keep BIT when the U-Net scored higher?"**
"Good question, and you're right that it did on clean images. We chose the model on the validation set, before seeing the test results. On the clean test, A01 and A03 were ahead. But BIT held up much better when the images were degraded, like lower resolution and blur. We report both results. Haze is the exception, and we'd test a haze-aware alternative separately."

**Sarthak: "What is IoU?"**
"It's overlap divided by total area. You count the pixels that both the prediction and the true label marked, and divide by all the pixels that either of them marked. We work it out for roads and buildings separately and average them equally. Binary F1 lumps both classes together, so it can hide cases where we mix up a road and a building."

**Sarthak: "Could you deploy this in India?"**
"Not without testing first. Our training images come from Texas, and when we tried a different dataset without retraining, building recall dropped a lot. So we'd need a local labelled study before claiming it works there."

**Priyanshu: "How did you prevent data leakage?"**
"We kept the official splits, set aside pairs with contradictory labels, and removed repeated copies from training. One honest limit: exact image checks catch duplicates, but without location coordinates we can't prove two different images aren't from the same neighbourhood."

**Priyanshu: "What counts as human evidence here?"**
"Every claim got two independent ratings, and the 18 where the raters disagreed went to third-party adjudication. The 97.01 percent is only among the claims the system accepted, and on a sample we deliberately made difficult. So it doesn't measure recall, and it isn't city-wide accuracy."

**Priyanshu: "Why can't you count buildings?"**
"Because the map can merge neighbouring houses into one blob, and it can also split one building into pieces. To count properly, we'd need labels for each individual building and a separate test for counting."

**Sujal: "Why freeze CLIP?"**
"CLIP already learned strong image features from a huge amount of data, so freezing it keeps that knowledge while we train the parts that compare dates and write text. We picked that recipe on validation, and we looked at false alarms, not just text similarity. To be fair, our comparison changed more than one thing at once, so we can't say every gain came from freezing alone."

**Sujal: "Does a high BERTScore mean the description is true?"**
"No. It only means the wording is similar in meaning to the human captions. A wrong number of houses can still score high. That's why we separately measure whether claims are supported, how often it invents changes, and how often it misses them."

**Sujal: "Can someone else run it?"**
"Yes. A teammate on macOS ran it from a fresh clone using the offline test harness. That's a reproducibility check, though, not an outside usability study. For any claim about outside installations, we'd point to the signed records in REPRODUCIBILITY.md."

**Shoaib: "What's your actual contribution?"**
"We break a caption into separate claims, check each one against the spatial evidence, and only call the big model when we need it. Honestly, checking against the map alone is already very strong. Our argument for the hybrid is that it uses the big model selectively and leaves a traceable reason for every decision."

**Shoaib: "Couldn't you just defer everything and get perfect precision?"**
"You could, which is why we always report coverage, meaning how many claims were actually decided, alongside precision. In the human audit, the system accepted 67 of the 120 claims. The other 53 include rejections and deferrals. And the 9.73 percent escalation rate comes from a separate 185-claim experiment, so we keep those two numbers apart."

**Shoaib: "Why prune the checkpoint?"**
"Removing the unused embedding tables made the saved file 55.84 percent smaller. The speed-up came from the separate fused Triton kernel. A smaller file by itself doesn't prove it runs faster."

**Shoaib: "Can it detect illegal encroachment?"**
"No. It can flag visible physical changes. Deciding whether something is illegal needs official boundaries, permit records and a qualified person to judge."

# Quick glossary (if someone asks "what does that mean?")

- **Change mask / map:** a picture where every pixel is labelled as no change, road change or building change.
- **Epoch:** one full pass through the training data.
- **Seed:** the random starting point of a training run. Changing it tests whether a result is luck.
- **Validation set:** data used to choose settings. **Test set:** data used once, at the end, for the final score.
- **IoU (intersection over union):** overlap between prediction and truth divided by their combined area.
- **F1:** a balance between precision (how much of what we flagged was right) and recall (how much of the real change we found).
- **Focal loss:** makes training focus on the examples the model keeps getting wrong. **Dice loss:** rewards matching the shape of the changed area.
- **Frozen model:** a pretrained model whose weights we don't change during training.
- **Vision-language model (VLM):** an AI that can look at images and answer questions about them in text. Ours is Qwen3-VL.
- **Accepted precision:** of the claims a method accepted, the share that were correct.
- **Wilson interval:** the range the true value probably falls in, given a small sample.
- **Triton kernel:** custom code that runs directly on the GPU. "Fused" means several steps combined into one.
- **Warm request:** a request sent while the service is already running, so startup time isn't counted.
- **ZeroGPU:** Hugging Face's shared GPU service, which hands out a GPU only when a request needs one.

# Evidence index

The repository snapshot is 979de8b. See reports/Milestone1_Report.md for scope, Milestone2_Report.md for exclusions, Milestone3_Report.md for interfaces, Milestone4_Report.md for training and seeds, Milestone5_Report.md for held-out metrics, and Milestone6_Final_Report.md for the adjudicated audit and deployment. The final audit supersedes the earlier consensus-only score. The extra GPU and ZeroGPU arrangements come from Shoaib's presentation brief.
