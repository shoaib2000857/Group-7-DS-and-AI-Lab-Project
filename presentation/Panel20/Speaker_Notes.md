# TerraWatch   /   Panel script

Use 35 minutes 50 seconds of scheduled material plus 4 minutes 10 seconds for the evidence views, handovers and questions. If uninterrupted, spend about 30 seconds each on the records for slides 4, 7, 8, 10, 13, 14, 15 and 16. The clock below excludes these pauses. Allow the panel to interrupt. Return to slide 20 by minute 39.

Share one browser window with the deck, workspace and /health in adjacent tabs. Keep this script on a second device. F toggles full screen. Arrows navigate. E opens and closes the embedded evidence. Source links open GitHub in a new tab. The results and code excerpts work offline. Escape dismisses it. End returns to the conclusion. The training register follows the script. Click outside a slider to resume arrow navigation. Use the PDF if the browser fails.

Before the session open the two demo folders. Check the runtime and confirm the review database is for demonstration. In VS Code open scripts/train_detector.py, src/models/claims.py, src/evidence/visual_inspector.py, src/inference/verification_pipeline.py and api/main.py. Use mask_only_decision for the baseline only. The evaluated hybrid routes are in the test summary under test_vlm_efficiency. The screenshots and imagery come from the repository workspace and LEVIR-MCI test examples 123, 32 and 789.

## Slide 01 / 20   00:00 to 01:10   Shoaib   /   TerraWatch


Good evening. Imagine you are reviewing a permit area after a new satellite pass. Someone has handed you a sentence saying that buildings appeared in woodland. Would you put that sentence into an inspection report? We built TerraWatch so that you can check each part against the two dates, see what the model relied on and leave a record of your decision. We will follow one case through the system and then challenge it with cases where the evidence is weaker.

**On screen**  Introduce Group 7, IIT Madras BSDA4001. Point to the neighbourhood. This is an example tile, not a claim about land ownership.

**Evidence**  Analysis workflow. Open src/models/claims.py at line 144.

## Slide 02 / 20   01:10 to 02:20   Shoaib   /   What changed in the clearing?

Drag right to reveal the earlier image, then left to expose the roof. The predicted region appears on slide 13.


Look at the upper left. A roof now occupies part of the clearing. The third view marks the area the detector assigned to buildings. Now listen to the caption again. It says something about the structures and something about the setting. Our detector knows roads and buildings. It cannot establish the setting. That distinction explains how one finding can be accepted while the case remains open. We will return to this pair in the live system.

**On screen**  Trace the upper-left roof across both dates. Let the images appear before reading the caption.

**Evidence**  Woodland example. Open src/models/claims.py at line 194.

## Slide 03 / 20   02:20 to 03:30   Shoaib   /   What does a caption score leave out?


Previous systems already combine visual evidence with language. We draw on that work. Our experimental question is narrower. Given a fixed caption, does checking its claims improve the reliability of what an analyst receives? A system can look precise by declining almost everything. We therefore track the share it accepts alongside the fraction of those decisions that hold up. Priyanshu will show how we built a dataset that lets us test both the visual and language outputs.

**On screen**  Point to precision and coverage. Distinguish the research question from a claim of priority over other systems.

**Evidence**  Evaluation method. Open scripts/run_verification_audit.py at line 177.

## Slide 04 / 20   03:30 to 05:50   Priyanshu   /   From 10,077 image pairs to 9,544


The left chart counts pixels across the release. A road or a roof is a minority event, so pixel accuracy would reward a model that misses every change. We decode the categorical and colour labels and check that they agree. The grayscale values for road and building map to separate class indices. We keep all references attached to the same pair. That lets us measure overlap for the visual model and agreement with multiple descriptions for the language model.

**On screen**  Press E to show the release audit, then E again. Point out the difference between a file and a pair.




We first check joins, dimensions and caption keys. We then compare image content because different names can hide the same pair. Exclusion reasons can overlap. The subtraction from the original release counts each removed pair once. The receipt on screen records the exact manifest and pair identifiers through hashes. We use validation to choose checkpoints. The held-out set has nearly equal numbers of changed and unchanged scenes, which lets us inspect false alarms separately from misses.

**On screen**  Press E. Show the training count and hash, point to validation, then close. Avoid calling this a geographic holdout.

**Evidence**  Dataset results. Open src/data/audit.py at line 20.

## Slide 05 / 20   05:50 to 07:00   Priyanshu   /   How TerraWatch checks a description


Here is a road example. Both branches see the same dates in the same order. BIT receives RGB values scaled to minus one through one. The captioner receives its own CLIP normalization. The captioner does not receive a reference mask. We parse the sentence and bring predicted regions into the comparison afterwards. This matters for an ablation. If we changed the sentence between policies we could no longer isolate the effect of the check. Sarthak will take us through the detector.

**On screen**  Follow the two branches. Use E for model inputs and outputs.

**Evidence**  Model inputs and outputs. Open src/inference/verification_pipeline.py at line 90.

## Slide 06 / 20   07:00 to 08:10   Sarthak   /   BIT maps road and building changes

Move the slider across the road and compare it with the highlighted prediction on the right.


Start with corresponding regions in each frame. Shared weights give us comparable feature maps. BIT pools spatial features into a compact set of semantic tokens. Attention lets features from one date interact with the other before the decoder maps that context back to pixels. The last view shows the winning class over the later image. A road is narrow, so a modest displacement can remove much of its overlap even if a human still recognises the road.

**On screen**  Follow the road across the frame. Explain that the output describes change, not the full road network.

**Evidence**  Detector results. Open scripts/train_detector_full.py at line 276.

## Slide 07 / 20   08:10 to 10:30   Sarthak   /   How we selected the BIT checkpoint


Use D01 as the control. Its head and backbone rates were one third of D03. Increasing both keeps the ratio between the new head and the pretrained backbone constant. Focal loss reduces the contribution of easy pixels. Dice rewards overlap directly. The combination works well here, while keeping the backbone frozen throughout costs substantial overlap. The bars show the best validation epoch in each run. We kept the test split outside this search.

**On screen**  Press E and read the batch, accumulation and learning-rate arguments. Close before advancing.




The horizontal axis follows the training log, starting at zero. We save the best validation checkpoint because continuing to optimise training loss does not guarantee better spatial agreement. Each epoch is evaluated over the validation partition. Look at the spread on the right. Repeating the run helps us see how much the optimiser seed moves the result. The CNN is a serious challenger. To understand our choice, we need to look at how the models behave when image quality changes.

**On screen**  Open E on the peak epoch. Point at val_change_miou and the class IoUs. Close the excerpt.

**Evidence**  Detector training log. Open scripts/train_detector_full.py at line 594.

## Slide 08 / 20   10:30 to 11:40   Sarthak   /   BIT won 12 of 17 stress tests


For each change class we divide intersection by union, then average roads and buildings equally. Binary F1 merges those classes and asks whether we located any change. Read both clean scores before looking at blur. Under blur both models deteriorate, but the CNN loses almost all spatial overlap. Haze reverses the comparison. We chose BIT for its behaviour across these conditions. The clean result alone would favour the CNN.

**On screen**  Trace blue and teal together. Use E to show the degradation table.

**Evidence**  Stress test results. Open scripts/eval_robustness_transfer.py at line 43.

## Slide 09 / 20   11:40 to 12:50   Sarthak   /   Small changes are easy to miss


The smallest group is especially sensitive to alignment and boundary errors. A few misplaced pixels can dominate a tiny footprint. The right side asks a different question. What if we keep the weights fixed and change the imagery and label distribution? Building recall falls sharply. A low response in unfamiliar imagery should trigger inspection. We cannot generalise the clean benchmark to a new city without local evaluation. Sujal will now show what the captioner contributes.

**On screen**  Show the sample count in E. Separate the within-dataset size comparison from the cross-dataset recall.

**Evidence**  Size and transfer results. Open scripts/eval_robustness_transfer.py at line 218.

## Slide 10 / 20   12:50 to 14:00   Sujal   /   How RSCaMa describes a change


CLIP gives us a visual representation for each date. We hold those features fixed while training the temporal comparison and decoder. Mamba processes differences across the visual sequence. During training, cross-entropy scores the next word against the reference. During inference, the decoder feeds back the word it selected. That distinction matters because an early wrong word can affect the rest of the sentence. BLEU checks matching word sequences, so we also evaluate the decision to describe change.

**On screen**  Use E for the epoch record. Show the changed and unchanged fields below the aggregate score.

**Evidence**  Caption training log. Open scripts/train_captioner_full.py at line 870.

## Slide 11 / 20   14:00 to 15:10   Sujal   /   Why the lowest alarm rate was misleading


Start at the right. If we optimised only the false alarm column we would choose C03. Its score on changed scenes shows why that would be a poor choice. C02 became numerically unstable, so its early checkpoint tells us very little about convergence. C04 has the strongest changed-caption score. C06 offers the highest aggregate validation score while keeping false alarms lower than C04. These are recipe comparisons. Several settings differ from the upstream reference.

**On screen**  Highlight C03, C04 and C06 in that order. Open E for the key comparisons.

**Evidence**  Caption validation results. Open scripts/train_captioner_full.py at line 753.

## Slide 12 / 20   15:10 to 16:20   Sujal   /   Fewer false alarms came at a cost


The blue bars show a false description of change on an unchanged pair. Teal shows the converse. The frozen recipe reduces unnecessary alerts, but misses more real changes. We make that cost visible because an inspection team may value recall differently. Semantic similarity is high even when the decision is wrong. That motivates our next step. We split a sentence into claims and check what the two images actually support.

**On screen**  Compare both colours before pointing to BERTScore. Pass to Priyanshu for evidence extraction.

**Evidence**  Caption test results. Open scripts/train_captioner_full.py at line 469.

## Slide 13 / 20   16:20 to 17:30   Priyanshu   /   What supports the building claim?


Return to the clearing. The parser identifies the object and the change verb. It preserves a quantity or location when the wording supplies one. We inspect corresponding crops at both dates. The visual inspector checks visibility, intensity shifts, edges and structural similarity. Those signals can flag poor evidence. Neither a strong edge nor a connected region is a building count. Adjacent roofs can merge and a single roof can split. That is why the count follows a different review path.

**On screen**  Show E. In the editor, the preceding step is src/models/claims.py, extract_claims at line 144. Explain what each crop adds.

**Evidence**  Visual evidence. Open src/evidence/visual_inspector.py at line 219.

## Slide 14 / 20   17:30 to 18:40   Priyanshu   /   When does a claim need a second look?


A claim that says nothing changed deserves special care when the mask shows a residual region. Escalation gives the visual model the two dates so it can inspect the conflict. An exact count takes a different path because the detector has no instance labels. We set the thresholds on validation and then froze them. The number on the right counts calls, so local decisions include deferrals. It would be wrong to describe that fraction as accuracy.

**On screen**  Press E to show locked_params. Point to the two thresholds, then close. This is the measured evaluation policy.

**Evidence**  Validation settings. Open src/inference/verification_pipeline.py at line 179.

## Slide 15 / 20   18:40 to 19:50   Priyanshu   /   Most of the precision gain came from the mask


Read across the first row. Accepting every statement retains all supported claims but also passes through all errors. The mask accounts for most of the improvement. The hybrid gains only a fraction of a point over the mask while accepting fewer claims. Its stronger case is selective use of the language model and a clear path for uncertain cases. The automatic labels rely on benchmark evidence, which can favour mask-based decisions. That is why we ran a separate blinded audit.

**On screen**  Use E to show the accepted, rejected and deferred totals. Explain the denominator before comparing precision.

**Evidence**  Verification results. Open scripts/run_verification_audit.py at line 177.

## Slide 16 / 20   19:50 to 22:10   Shoaib   /   Reviewers supported 65 of 67 hybrid accepts


Read the diagonal. Both reviewers supported the claim in the first cell and both contradicted it in the last. The off-diagonal cells identify the disagreements. Neither reviewer used the unverifiable category in the pooled matrix. Kappa adjusts for the agreement we would expect given how often each label occurs. That explains why it looks modest alongside the raw agreement. We retained those disagreements and used an independent adjudication to complete the reference set.

**On screen**  Use E to show the confusion matrix. The rows and columns represent rating positions across reviewer pairs.




Here is the strongest challenge to our selection. The mask alone is an excellent baseline. It even accepts more supported claims on this audit with the same absolute error count. We cannot claim that adding Qwen improved human precision. We can show exactly where we invoked it, how the system handles abstention and how much exposure to unsupported text fell relative to the original captions. The sample deliberately includes hard cases. This estimate belongs to accepted claims in this packet.

**On screen**  Press E and point to n_accepted, n_supported and the interval. Hand to Sujal for hardware measurements.

**Evidence**  Independent review results. Open scripts/run_verification_audit.py at line 177.

## Slide 17 / 20   22:10 to 23:20   Sujal   /   Where inference time goes


The chart isolates detector time. The larger number on the right is a speed ratio for captioning. A reference scan issues repeated operations. Fusing them cuts intermediate work and kernel launches. We keep a reference implementation for platforms without Triton. The Qwen measurement comes from another device and only applies to escalated cases. Adding times across machines would give a misleading service estimate. For that we time an actual request.

**On screen**  Show E for hardware results. Keep model timing separate from network time.

**Evidence**  Hardware results. Open scripts/train_captioner_full.py at line 81.

## Slide 18 / 20   23:20 to 24:30   Sujal   /   A warm Cloud Run request took 1.09 seconds


Follow the request from the browser to FastAPI. We decode both images and return the caption alongside the visual evidence. The measured service uses a CPU, so we distinguish its decision path from the GPU evaluation with Qwen. The browser also supports replay, where the inputs and predictions come from stored records. That is useful for an exact demonstration of a particular failure. It does not measure fresh inference. Shoaib will show how to tell which path you are seeing.

**On screen**  Show the Cloud Run timings, then return to the browser deck. Keep the app and its health endpoint ready.

**Evidence**  Cloud Run results. Open api/main.py at line 1760.

## Slide 19 / 20   24:30 to 34:30   Shoaib   /   A disputed claim in the workspace


Let us go back to the opening example. I will operate the workspace while Sujal explains the evidence. We will start by checking the runtime, then follow a claim through to its saved record.

**On screen**  Run the timed demonstration below. Return here and press E for the API handler before advancing.

**Evidence**  Review record. Open api/main.py at line 1778.
### 24:30 to 26:30   Shoaib opens the case

Share the browser window. Open /health and read mode and selected_backend. In replay say “These are saved predictions for an exact comparison.” In neural mode say “We will also submit a fresh pair.” Open House in woodland. Hide the overlay, drag Swipe and restore the mask. Say “Watch the roof at the top left. We can check its location before we read the model’s explanation. The building passes. Woodland is outside our trained classes. The case stays open because the second finding still needs a person.” Expand the finding and focus the region.

### 26:30 to 28:30   Shoaib records the review

Use Review finding on the woodland statement. Select further review, enter your name and record “Demonstration. Roof visible. Woodland change needs a land-cover source.” Save once. Open Review history, refresh and locate the same case and comment. Say “My action has its own author and time. The original model decision remains visible. That separation matters when a later reviewer asks what the system actually said.” Show /api/export only on a demo database. Point to the claim ID and both decisions.

### 28:30 to 30:30   Sujal narrates while Shoaib drives

Switch to House count and zoom into adjacent roofs. “Can we simply count the coloured islands? Adjacent buildings can touch. Shadows can split one building into several regions. Our model predicts semantic classes. An exact count requires instance evidence. The correct operational response here is to defer the count.” Open Small corner structure, toggle the mask and inspect the corner. “A blank mask can be a miss. This is where our size analysis affects the review procedure.”

### 30:30 to 33:30   Shoaib submits the road example

On a neural runtime choose Upload pair and select Demo/789/T1.png followed by T2.png. Check the ordering before submitting. Read the returned caption as displayed. Compare the overlay with the road. Have Sujal explain “Look at the location first. Now compare the action word. A change region tells us where to inspect. The dates tell us what happened.” On replay use Road construction from the selector and explicitly identify the saved output. If the service fails use the bundled road images and slide 6, then the workspace screenshot. Do not describe a replay time as neural latency.

### 33:30 to 34:30   Shoaib connects the UI to code

Return to slide 19, press E and point at create_review. “The endpoint records the reviewer and model verdict separately. We can follow the same claim from the input through the evidence record to the human response.” Close E. If time is short skip the corner example and go directly to the final comparison.

## Slide 20 / 20   34:30 to 35:50   Shoaib   /   What can an analyst rely on?


We started with a sentence about buildings in woodland. We can now say which part the images support, which part needs a different kind of evidence and where the reviewer’s decision lives. The strongest empirical lesson is how much a simple mask check contributes. The remaining challenge is coverage, especially for small changes that a caption may omit entirely. For an analyst, TerraWatch provides a way to inspect a claim before acting on it. Thank you. We welcome your questions.

**On screen**  Stop on this slide. The training register is in the notes for questions.

**Evidence**  Results across evaluation sets. Open src/models/claims.py at line 144.

## Questions and supporting records



**Sarthak — Why keep BIT when U-Net scored higher?** We selected the checkpoint on validation. The clean test favoured A01 and A03. BIT retained more overlap under several degradations. We report both results and would test a haze-aware alternative separately.

**Sarthak — What is IoU?** Count the pixels shared by the prediction and label and divide by all pixels in either. Average road and building IoU equally. Binary F1 merges both classes, so it can overlook road versus building confusion.

**Sarthak — Can you deploy this in India?** Run a local labelled study first. The Texas imagery and the weak cross-domain building recall give no basis for assuming identical results elsewhere.

**Priyanshu — Did you prevent leakage?** We preserved source splits, quarantined conflicts and removed repeated training copies. Exact image checks do not prove geographic independence without scene coordinates.

**Priyanshu — What counts as human evidence?** Two independent ratings per claim, then third-party adjudication for 18 disagreements. The 97.01% estimate is conditional on acceptance and on a deliberately difficult sample. It measures neither recall nor citywide accuracy.

**Priyanshu — Why can’t you count components?** A merged footprint can contain neighbours. A single object can fragment. We need instance annotations and a count-specific evaluation.

**Sujal — Why freeze CLIP?** It preserved pretrained image features while training the temporal fusion and decoder. We chose the recipe using validation and measured false alarms alongside text similarity. The full recipe comparison cannot isolate every effect of freezing.

**Sujal — Does a high BERTScore mean the description is true?** It measures similarity to reference wording. A wrong number can leave that score high. We separately test support, false alarms and missed changes.

**Sujal — Can someone else run it?** The macOS teammate check covers a fresh clone and the offline harness. Distinguish this from an external usability trial. Use the signed records in REPRODUCIBILITY.md for any external installation claim.

**Shoaib — What is the contribution?** We test separating the caption into claims, checking each against spatial evidence and escalating selectively. The mask baseline is already strong. The measured argument for the hybrid combines selective use of the larger model with traceable decisions.

**Shoaib — Does deferring everything win?** No. Report coverage beside precision. The system accepted 67 of 120 human-audit claims. The other 53 include rejections and deferrals. The 9.73% escalation rate belongs to a separate 185-claim experiment.

**Shoaib — Why prune the checkpoint?** Removing unused embedding tables reduced the saved file by 55.84%. The fused kernel is a separate optimisation that speeds up execution. The pruned file size does not establish a latency gain.

**Shoaib — Can the system determine encroachment?** It can flag visible physical changes. A legal determination requires independent boundaries, permits and a qualified reviewer.


## Training register

Experiment   Epoch records   Peak epoch   Peak score   

A01_ef_unet   25   23   0.7360   

A02_fc_siam_diff   24   17   0.7160   

A03_siam_r18_unet   25   22   0.7502   

A03_siam_r18_unet_s0   25   24   0.7449   

A03_siam_r18_unet_s2026   22   15   0.7468   

A04_changeformer   25   22   0.7046   

D01_bit_ref   35   27   0.7182   

D02_bit_lr3e5   25   20   0.6455   


Experiment   Epoch records   Peak epoch   Peak score   

D03_bit_lr3e4   32   24   0.7454   

D03_bit_lr3e4_s0   30   29   0.7400   

D03_bit_lr3e4_s2026   30   23   0.7415   

D04_bit_wd1e3   25   20   0.6994   

D05_bit_wd5e2   25   20   0.6994   

D06_bit_eb16   25   20   0.7166   

D07_bit_eb64   25   20   0.6794   

D08_bit_const   25   24   0.7292   


Experiment   Epoch records   Peak epoch   Peak score   

D09_bit_step   25   24   0.7294   

D10_bit_cedice   25   22   0.6844   

D11_bit_wce   25   22   0.6387   

D12_bit_unfreeze0   25   20   0.7170   

D13_bit_frozen   25   23   0.6245   

D14_bit_noaug   25   20   0.6968   

D15_bit_photo   25   22   0.6834   

D16_bit_photoscale   25   22   0.6855   


Experiment   Epoch records   Peak epoch   Peak score   

C01_rscama_ref   8   5   0.6296   

C02_rscama_lr3e4   2   0   0.4956   

C03_rscama_lr3e5   6   0   0.6214   

C04_rscama_adamw_cos   8   6   0.6264   

C05_rscama_ls01   7   3   0.5963   


Experiment   Epoch records   Peak epoch   Peak score   

C06_rscama_frozen_clip   8   6   0.6358   

C06_rscama_frozen_clip_s0   6   1   0.6092   

C06_rscama_frozen_clip_s2026   6   1   0.6442   

C07_rscama_eb24   7   3   0.6281   


## Early experiments

Experiment   Scope   Purpose   

Caption screening   Six configurations on 100 pairs   Compare descriptions on identical inputs   

Negative control   40 unchanged pairs in the screen   Measure false descriptions of change   

Transfer   Two sets of 100 pairs   Check behaviour outside the source data   

Decision exports   Six archives covering 40 distinct pairs   Check model responses and preserve failures   

Pipeline tests   CPU test doubles   Check routing and reference isolation   

