from pathlib import Path
from base64 import b64encode
from playwright.sync_api import sync_playwright
import pymupdf as pdf
from PIL import Image
import re
root=Path('presentation')
out=root/'Keynote'
out.mkdir(exist_ok=True)
def img(n,k):
 p=next(Path('data/samples').glob('*%06d'%n))/(k+'.png')
 return '<img src="data:image/png;base64,'+b64encode(p.read_bytes()).decode()+'">'
def photos(n,keys='T1,T2,mask_overlay',labels='Earlier image,Later image,Predicted change'):
 return '<div class="photos">'+''.join('<figure>'+img(n,k)+'<figcaption>'+l+'</figcaption></figure>' for k,l in zip(keys.split(','),labels.split(',')))+'</div>'
def bars(rows):
 return '<div class="bars">'+''.join(f'<div><span>{k}</span><i style="width:{v}%"></i><b>{v:.2f}%</b></div>' for k,v in rows)+'</div>'
def cols(a,b):return '<div class="cols"><div>'+a+'</div><div>'+b+'</div></div>'
def metric(n,t):return f'<strong>{n}</strong><p>{t}</p>'
def table(rows):return '<table>'+''.join('<tr>'+''.join('<td>'+v+'</td>' for v in row.split('|'))+'</tr>' for row in rows)+'</table>'
pages=[];notes=[]
def slide(who,sec,title,body,point,script,source,dark=False):
 n=len(pages)+1
 sec=re.sub(r'^0[1-6] +/ +','',sec)
 pages.append(f'<section class="{"dark" if dark else ""}"><header>{sec}</header><h1>{title}</h1><main>{body}</main><footer>{point}</footer><small>{source}</small><em>{n:02}</em></section>')
 notes.append(f'## {n:02}  {who} / {title}\n\n{script}\n\n*Evidence — {source}*\n')
P="Priyanshu";A="Sarthak";B="Sujal";D="Shoaib"
slide(D,"IIT Madras   /   BSDA4001   /   Group 7","TerraWatch",'<div class="cover">'+img(123,'T2')+'</div><p class="intro">Checking descriptions of urban change against satellite images</p>',"Priyanshu Agarwal &nbsp; / &nbsp; Sarthak Saini<br>Sujal Raj Pradhan &nbsp; / &nbsp; Shoaib Sadiq Salehmohamed","Good evening. We’re Group 7. Imagine you’re the analyst responsible for reviewing new construction across a district. Each time fresh imagery arrives, you have two views of every site. You could ask a model to describe the difference. But if its sentence contains three facts, how do you know which ones you can use? We built TerraWatch around that question. Let’s start with one of the actual cases we’ll open again in the live application.","LEVIR-MCI  /  test_000123",True)
slide(D,"01   /   The problem","What changed in this clearing?",photos(32,'T1,T2','Before,After')+'<blockquote>“some buildings appear in the woods”</blockquote>',"Which parts of this sentence can an analyst verify?","[Pause for five seconds. Point at the upper left.] Compare the clearing beside the tree line. You can see a roof in the later image. Now read the caption. A building appeared, there may be several buildings, and the model describes their surroundings as woods. Those are different propositions. A detector trained to recognise buildings can give us evidence for the first. It has no woodland class. And one connected roof shape doesn’t tell us how many independent buildings are present. A reviewer needs to know exactly where the evidence ends. Our scope is visible changes to buildings and roads. We cannot determine ownership, permission or legality from these pixels. Priyanshu will show how we made that distinction measurable.","LEVIR-MCI  /  test_000032  /  TerraWatch sample caption")
slide(P,"02   /   Data preparation","How we kept repeated scenes out of training",cols(metric("10,077","original image pairs from LEVIR-MCI")+metric("9,544","pairs retained after quality checks"),table(["Partition|Pairs","Training|6,444","Validation|1,242","Test|1,858"])),"Five duplicate groups crossed the original training and test split.","We chose LEVIR-MCI because a single key links the earlier and later images, a pixel map of road and building changes, and five written descriptions. Each tile is 256 pixels square. At half a metre per pixel, it spans about 128 metres on each side. That gives us enough detail to study individual roofs. [Indicate the totals.] We decoded all four image and label files per pair. The bigger problem was conflicting supervision. In 511 cases, the caption and mask disagreed about whether anything changed. We also found repeated pairs, including five groups crossing from training to test. We kept the test copy where labels agreed and set conflicting records aside. Those rules overlap. Together they excluded 533 pairs. All five captions stayed with their parent pair. The team used validation to select settings before running the final test.","M2 §§5–10  /  LEVIR-MCI and LEVIR-CC")
slide(P,"03   /   Architecture","How an image pair becomes a reviewed finding",'''<div class="flow"><div>Earlier and<br>later images</div><b>→</b><div><p>A &nbsp; BIT detects changes</p><p>B &nbsp; RSCaMa writes a caption</p></div><b>→</b><div>C &nbsp; Match claims<br>to image regions</div><b>→</b><div>D &nbsp; Check<br>each claim</div></div><p class="center">Accepted findings enter the summary. Uncertain findings go to an analyst.</p>''',"The detector and captioner see the same two images independently.","Follow the diagram from the left. We preserve time order because the same two images read backwards could turn an addition into a removal. In the middle we have two separate paths. BIT answers where the labelled change is. RSCaMa drafts a sentence from the original images. The mask does not tell the captioner what to say. That separation lets us spot disagreement. At C we break the sentence into claims and locate the corresponding earlier and later crops. D decides what the evidence supports. The application keeps the original wording so the analyst can inspect even a rejected statement. During evaluation we compare against source annotations in a separate step. Giving those annotations to the verifier during inference would defeat the purpose. Sarthak will take us through the spatial path first.","M3 §§2–4  /  M6 §2",True)
slide(A,"04   /   Model training","How BIT locates road and building changes",photos(789),"BIT uses a shared ResNet18 encoder to compare the two dates.","[Trace the road from the earlier view to the later one.] The last image shows the detector prediction over the later view. We give both dates to the same visual encoder. Sharing the weights makes features at corresponding locations comparable. BIT then summarises each image with a small number of learned tokens. Attention across dates brings information from the rest of the scene back to each pixel. The final layer predicts background, road change or building change. This is a hard imbalance problem. About 91 percent of the prepared pixels are background. Predicting background everywhere would look convincing under ordinary pixel accuracy while missing every change. We combined weighted focal loss, which emphasises difficult pixels, with Dice loss, which rewards region overlap. We measured the overlap for roads and buildings separately and gave them equal weight.","M3 §4  /  M4 training design  /  LEVIR-MCI test_000789")
slide(A,"04   /   Model training","We compared 33 full-data training runs",cols(table(["BIT head learning rate|Validation overlap","0.0003, seed 42|74.54%","0.0003, seed 2026|74.15%","0.0003, seed 0|74.00%"]),metric("681","epochs across detection and captioning experiments")),"We selected the D03 detector using validation results.","Each training run had access to all 6,444 fitting pairs. Across both tasks we logged 681 epochs. The detector experiments varied learning rate, batch size, loss, schedule and when to unfreeze the backbone. We also trained alternative convolutional and transformer architectures. [Point to the table.] These three rows answer a narrower question. If we change the random seed but keep the D03 recipe, does the result collapse? The spread is just over half a percentage point. The head learned at three times ten to the minus four, with a tenfold lower rate for the pretrained backbone. The selected seed reached 74.54 percent validation overlap. We kept the checkpoint identity fixed when we moved to the test set. The next comparison explains why the decision was more complicated than taking the largest number.","M4 detector sweep and seed repeats  /  M6 executive summary")
slide(A,"05   /   Evaluation","BIT held up better under image degradation",table(["Change-class mean IoU|BIT  D03|Siamese U-Net  A03","Clean test images|75.93%|76.73%","Half resolution|71.98%|59.94%","Severe blur|40.54%|6.91%","Cloud haze, 15%|62.66%|69.13%"]),"BIT beat A03 in 12 of 17 stress conditions. Haze favoured A03.","Read each cell as overlap between predicted and labelled change, averaged over road and building. On clean test images the Siamese network is ahead by eight tenths of a point. Another baseline, A01, reached 77.36 percent. So we cannot claim BIT won on clean overlap. Look instead at the half-resolution row, where we lose detail that a real analyst might also lose. BIT retained about 72 percent overlap against 60 for A03. Severe blur hurt both, though BIT lost much less. The last row is a useful counterexample. Haze favoured the CNN. These are controlled stress tests conducted after selection. They tell us when to trust the choice and when to show a warning. Sujal will now cover how the system turns a pair into a sentence.","M5  /  1,858 test pairs and selected stress conditions")
slide(B,"04   /   Caption training","The frozen-encoder recipe reduced false alarms",cols(metric("3.57%","of unchanged test scenes triggered a false change description"),'<h2>RSCaMa</h2><p>Frozen CLIP image features</p><p>↓ Temporal comparison with Mamba</p><p>↓ Transformer text decoder</p>'),"The selected captioner raised false alarms at 38% of the reference rate.","A captioner can produce a persuasive sentence even when the two images show practically the same scene. That makes unchanged examples particularly informative. We compared nine full-data captioning runs. In C06, CLIP converts each date into visual features and its weights stay fixed. The temporal layers learn how those features differ. A decoder then generates the description word by word. We trained with the five captions for each fitting pair and built a 388-token vocabulary using the training text. We compared the frozen encoder with partial fine-tuning, and tested different optimisation settings. C06 used AdamW and cosine decay. The important outcome is how rarely it invented change on unchanged scenes. The test rate was 3.57 percent. That is still a real source of false alerts, which is why we also measured missed changes.","M4 caption experiments  /  M5 unchanged-scene analysis")
slide(B,"05   /   Caption evaluation","A fluent sentence can still miss a change",cols(metric("0.6126","BLEU-4 on 9,290 reference captions")+metric("0.9490","BERTScore F1 for semantic similarity"),metric("11.78%","missed-change rate on changed scenes")),"We check the claims in each sentence separately.","The two scores on the left describe agreement with human wording. BLEU looks for matching sequences of words. BERTScore compares contextual meaning, so it can reward a paraphrase. Neither metric tells us whether a particular number of houses is visible. Imagine replacing two houses with three in an otherwise identical sentence. Most words still match. There is a second risk. A conservative model could look excellent on unchanged images by saying nothing happened every time. On the right is the counterweight. C06 missed almost twelve percent of actual changes. We therefore preserve the detector output alongside the text even when the caption says nothing changed. Priyanshu will show how we use those two sources to inspect individual statements.","M5 caption evaluation  /  1,858 image pairs",True)


slide(P,"03   /   Visual evidence","What can the image region actually prove?",photos(32,'crops/claim_0_crop_T1,crops/claim_0_crop_T2,mask_overlay','Earlier crop,Later crop,Building change'),"The roof supports a building claim. The mask cannot verify woodland or count buildings.","[Point to the same location in the two crops.] Here’s our opening case again. The roof occupies part of what used to be a clearing. We split the caption into an object, action, location and quantity wherever the wording supplies them. We use the predicted class and location to find a candidate region. A little surrounding context matters because a tiny crop may show a single bright edge without showing the roof. Our OpenCV checks compare brightness and structural edges, and flag visibility or alignment problems. Think of these as reasons to look closer. They cannot tell you how many houses share a roof. The words ‘in the woods’ describe the setting. They don’t establish that trees appeared between the dates. We show that part separately for human review. Shoaib will explain the decision rule.","M6 visual evidence  /  LEVIR-MCI test_000032")
slide(D,"05   /   Verification","When does a claim need another look?",table(["Evidence available|System response","Clear road or building evidence|Accept the supported claim","The images contradict the caption|Reject the claim","The evidence is ambiguous|Ask Qwen3-VL to inspect the pair","Exact count or unsupported land cover|Defer to an analyst"]),"The visual model handled 9.73% of claims in the 185-claim audit.","The system starts with a cheaper question. Does the claimed object agree with the changed region, and is the evidence usable? Clear cases can be settled locally. For selected ambiguities we ask a frozen visual language model to inspect both dates. We locked the decision thresholds on validation. Some questions exceed the available supervision. Passing them to a larger language model would still leave us without instance labels or vegetation ground truth. We defer those questions directly. A case can therefore stay open even when one of its claims has been accepted. On 185 claims from 150 test pairs, just under one in ten required the visual model. That gives us a practical reason for this design. The next question is whether the statements we let through were actually supported.","M5 verification audit  /  150 test pairs")
slide(D,"05   /   Verification","How often did accepted claims match the labels?",bars([("Original captions",73.51),("Direct Qwen3-VL",78.82),("Mask alone",93.66),("Hybrid verifier",93.94)]),"The hybrid led the mask alone by 0.28 percentage points.","These percentages are accepted precision against automatic reference checks. The first row keeps the original caption claims. The second asks Qwen directly. The last two use the predicted mask. Notice where the largest improvement occurs. Most of the gain comes from introducing the mask. The hybrid’s lead over that baseline is only 0.28 percentage points. This sample doesn’t establish a decisive advantage over mask checking alone. Also, each policy can accept a different subset, so a high percentage can hide excessive deferral. The operational reason to keep the hybrid is that it handles ambiguous cases explicitly and records a reason for review. To check what the automatic labels might miss, we also asked people to judge the evidence independently.","M5  /  Automatic reference checks on 185 claims  /  Accepted precision")
slide(P,"05   /   Human evaluation","Reviewers supported 65 of 67 accepted claims",cols(metric("97.01%","human support among accepted claims"),table(["Blind audit|Claims","Reviewed independently|120","Needed a third reviewer|18","Accepted by TerraWatch|67","Accepted in error|2"])),"The audit deliberately included difficult cases. The 95% interval was 89.75% to 99.18%.","There are three denominators worth remembering here. We selected 120 claims with extra representation of difficult cases. Two people independently rated each claim, so there were 240 initial ratings. Our four team members contributed sixty each. Eighteen disagreements went to a third adjudicator. The system accepted 67 of the original 120, just under 56 percent. Of those, the reviewers supported 65. Two incorrect claims still made it through. The other 53 were rejected or deferred, so it would be wrong to present 97 percent as accuracy across every case. The interval is wide because the accepted set is small. This is stronger evidence about factual support than a caption score, but it also shows why analysts need access to the original imagery. Sarthak will show where that matters most.","M6 final adjudication  /  120 claims  /  Wilson 95% interval",True)
slide(A,"05   /   Operating limits","Small changes are easiest to miss",bars([("1–250 pixels",12.99),("251–1,000 pixels",62.92),("1,001–4,000 pixels",73.80),("Over 4,000 pixels",87.68)]),"Binary F1 fell to 48.88% for changes covering less than 1% of a tile.","This chart groups scenes by the area of labelled change. Binary F1 balances the fraction of highlighted pixels that were correct with the fraction of actual change that we found. On the smallest edits it fell to thirteen percent. If a tiny extension matters, an empty mask should never end the investigation. There is another boundary when we move to a new region. On SECOND-CC, about seventy percent of labelled changed pixels belonged to categories outside our two classes. Building recall without adaptation was just 22.8 percent. We warn users about unfamiliar imagery, haze and small changes. Our next controlled experiments would use overlapping high-resolution tiles for small structures, train across more regions and add separately labelled land-cover categories. We would also test routing hazy images to a second detector. Sujal will explain the deployment trade-off.","M5  /  Binary F1 by changed area  /  The under-1% group overlaps the size bands")
slide(B,"06   /   Deployment","How quickly can an analyst get a result?",cols(table(["Detector only|Median time","RTX 4060 GPU|7.64 ms","Colab T4 GPU|16.93 ms","Apple M4 GPU|20.52 ms","Apple M4 CPU|43.87 ms"]),metric("1.09 s","for a complete warm upload on Cloud Run CPU")),"A fused Triton kernel cut caption inference time from 89.35 to 23.30 ms on the RTX 4060.","The table times one component. The large figure times a full request. They answer different questions. On the same Apple machine, moving detection from CPU to GPU roughly halved latency. The captioner had its own bottleneck. Shoaib fused the selective scan operations in Triton. On the 4060, the measured caption inference speedup was 3.83 times. We also removed thirteen unused embedding tables, taking the caption checkpoint from 1,715 to 757 MiB without changing the active weights. The service still has to decode uploads, generate captions and assemble evidence. A warm CPU request on Cloud Run took about a second. That measurement belongs to the CPU deployment. It gives us a useful fallback and makes clear why we separately report the cost of escalation.","M5 compute profile  /  M6 serving and checkpoint measurements")
slide(D,"06   /   Deployment","What the analyst sees",cols('<h2>TerraWatch workspace</h2><p>FastAPI serves the image comparison and records each review in SQLite.</p>','<h2>GPU inference</h2><p>Google Cloud runs the visual language model. A Gradio interface on Hugging Face uses ZeroGPU.</p>'),"The review history keeps the original AI decision alongside the analyst’s reason.","We’ll finish in the application. Our main interface connects to FastAPI. The Google Cloud GPU handles the language-model workload, and the Gradio version on Hugging Face uses ZeroGPU. In both cases, we want the analyst to be able to go back to the evidence behind a sentence. A separate replay path lets us inspect saved examples consistently. I’ll tell you which path we’re using as we go. Sujal and I will start with the same clearing you saw at the beginning, then try a case where the description conflicts with the image and record a review. [Switch to the workspace.]","M6 application architecture  /  Presentation deployment",True)


html="""<!doctype html><meta charset=utf-8><title>TerraWatch | Group 7</title><style>
*{box-sizing:border-box}body{margin:0;background:#091e25;font-family:Arial;overflow:hidden}section{width:1280px;height:720px;background:#f6f8f4;color:#102e36;position:absolute;top:50%;left:50%;transform:translate(-50%,-50%) scale(var(--scale,1));padding:48px 64px;display:none;--accent:#00705d}section.on{display:block}.dark{background:#0e3038;color:white;--accent:#7ee8bb}header,small,em{font-size:17px;letter-spacing:.4px;color:var(--accent)}header{font-weight:bold;text-transform:uppercase;letter-spacing:2px}h1{font-size:46px;letter-spacing:-1.6px;margin:20px 0 0;white-space:nowrap}main{position:absolute;top:158px;bottom:141px;left:64px;right:64px;display:flex;flex-direction:column;justify-content:center;animation:enter .32s ease-out}footer,small,em{position:absolute;bottom:42px;left:64px;right:64px}footer{bottom:85px;font-size:24px;font-weight:bold;line-height:1.24}em{left:auto}strong{display:block;font-size:76px;color:var(--accent);letter-spacing:-4px}p,h2{font-size:28px;line-height:1.33;margin:5px 0 22px}h2{font-size:36px;color:var(--accent)}.photos,.cols,.flow{display:flex;align-items:center;justify-content:space-between;gap:30px}.photos{justify-content:center;gap:50px}figure{margin:0}img{display:block;height:350px}figcaption{margin-top:10px;font-size:20px}.cols>div{flex:1}table{border-collapse:collapse;width:100%;font-size:25px}td{padding:17px 8px;border-bottom:1px solid #899f9b77;text-align:right}td:first-child{text-align:left}tr:first-child{color:var(--accent);font-weight:bold}.bars>div{display:grid;grid-template-columns:305px 1fr 126px;align-items:center;font-size:26px;margin:34px 0}.bars i{height:30px;background:var(--accent);transform-origin:left;animation:grow .5s ease-out}.bars b{text-align:right}.flow{font-size:26px;line-height:1.4;gap:14px}.flow p{font-size:25px;margin:40px 0;color:var(--accent)}.flow b{font-size:50px;color:var(--accent)}.center{margin-top:58px;text-align:center;font-size:23px}section:first-of-type main{position:static;animation:none}.cover{position:absolute;right:0;top:0}.cover img{height:720px;width:560px;object-fit:cover}section:first-of-type h1{margin-top:135px;font-size:96px;letter-spacing:-5px}.intro{width:580px;font-size:34px;color:var(--accent)}section:first-of-type footer{font-size:21px;line-height:1.55}section:nth-of-type(2) main{flex-direction:row;align-items:center}section:nth-of-type(2) img{height:330px}blockquote{font-size:39px;color:var(--accent);line-height:1.2;margin:0 0 0 46px}#ui{position:fixed;bottom:0;right:0;opacity:0;padding:16px;transition:.2s}#ui:hover,#ui:focus-within{opacity:1}button{font:20px Arial;padding:8px 16px;cursor:pointer}@keyframes enter{from{opacity:0;translate:0 8px}}@keyframes grow{from{transform:scaleX(0)}}@page{size:1280px 720px;margin:0}@media print{body{overflow:visible;print-color-adjust:exact}section,section.on{display:block;position:relative;left:0;top:0;transform:none;break-after:page}*{animation:none!important}#ui{display:none}}</style>"""+''.join(pages)+"""<div id=ui><button onclick="go(n-1)">←</button><button onclick="full()">Full screen</button><button onclick="go(n+1)">→</button></div><script>let slides=[...document.querySelectorAll('section')],n=0;function go(i){n=Math.max(0,Math.min(slides.length-1,i));slides.forEach((s,j)=>s.classList.toggle('on',j===n));history.replaceState(null,'','#'+(n+1))}function full(){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}onresize=()=>document.body.style.setProperty('--scale',Math.min(innerWidth/1280,innerHeight/720));onresize();go((parseInt(location.hash.slice(1))||1)-1);onkeydown=e=>{if(e.target.tagName==='BUTTON')return;let k=e.key;if(['ArrowRight','PageDown',' '].includes(k))go(n+1);if(['ArrowLeft','PageUp'].includes(k))go(n-1);if(k==='Home')go(0);if(k==='End')go(99);if(k==='f')full()}</script>"""
exec((root/'keynote.py').read_text(encoding='utf-8-sig'))
path=out/'TerraWatch.html'
path.write_text(html,encoding='utf8')


guide="""# TerraWatch | Group 7 speaker copy

## Running order for Google Meet

On slide 2, drag the divider to the right for the earlier image and to the left for the new roof. The PDF shows both dates together. Earth background credit — NASA via Unsplash, photo-1451187580459-43490279c0fa.

Reserve 40 minutes before questions. Aim for 18 minutes of explanation including pointing and handoffs, 16 minutes of demonstration, then a one-minute close. Keep five minutes for loading and interruptions. Give the panel the remaining 20 minutes. Rehearse once with a timer. A faster reading is fine.

Shoaib shares one browser window throughout. Open TerraWatch.html locally, press F for full screen, use arrows or Space, Home and End. Press F again and switch tabs for the demo. Keep this script on a second device. Use the PDF if the browser blocks local files. Each speaker advances by saying the next person's name at handoff. Shoaib advances at each new heading.

| Elapsed | Slides | Voice |
|---|---|---|
| 0–2 | 1–2 | Shoaib opens the case |
| 2–4 | 3–4 | Priyanshu explains data and system flow |
| 4–7 | 5–7 | Sarthak explains detection and robustness |
| 7–9 | 8–9 | Sujal explains captioning |
| 9–10 | 10 | Priyanshu inspects the crops |
| 10–12 | 11–12 | Shoaib explains verification |
| 12–13:30 | 13 | Priyanshu explains adjudication |
| 13:30–15 | 14 | Sarthak explains failure cases |
| 15–16:30 | 15 | Sujal explains performance |
| 16:30–18 | 16 | Shoaib opens the application |

**Private rehearsal check.** The supplied instructor message reserves 23 December, 7–8 PM. Shoaib mentioned the 24th. Check the current Meet invite. Slide 16 uses the team’s expected presentation setup. Before using that wording run an actual GPU escalation, check the service log for device and model, and submit a Gradio pair with a ZeroGPU allocation. If either fails, skip slide 16 and switch straight from slide 15 with “Let’s open the workspace and inspect the evidence behind that first caption.” The CPU timing stands independently.

## Spoken script

"""
demo="""
## Live demonstration | Shoaib drives, Sujal narrates alongside him

### 18–21 minutes / Shoaib / Reopen the clearing

[Exit full screen. Open Workspace, choose House in woodland, test_000032. Leave Original selected. State the mode shown. In replay say “This is a saved test prediction. The application is loading known evidence so we can inspect exactly what happened.”]

“Here is the clearing from our opening question. I’ll hide the overlay first. Watch the upper left as I move the swipe control. The new roof is easier to spot when the surrounding trees stay fixed. Now I’ll bring the overlay back halfway. Coral is the predicted building footprint. Blue marks road changes. If I switch to Mask, you see only what the detector labelled. Notice how much of the scene it leaves out.”

[Switch back to Side by side. Expand the building finding, focus the crop, zoom and reset. Point to the actual decision score.]

“This score belongs to the individual decision. It does not give the probability that every word in the caption is true. The building has support. The setting still needs a person to check it. That’s why the overall case says Needs review.”

### 21–24 minutes / Shoaib / Save an accountable decision

[Open the woodland finding. Read the explanation. Click Review finding. Select Request further review, enter your actual name and type “Building footprint visible. Please check woodland context against a land-cover source.” Save once. Open Review history, search for your surname, reload and reopen. Show the latest entry and export only in a clean demonstration account.]

“I can agree about the building without treating the whole caption as verified. I’m requesting a second look because this model has no woodland label. Here is the original AI decision, and here is my separate action and reason. If another analyst disagrees, we can add a new review and retain the earlier one. Sujal, let’s try the opposite error.”

### 24–27 minutes / Sujal / Challenge the caption

[Shoaib chooses Possible missed change, test_000175. Show the raw caption before revealing the mask. Then choose House count, test_000389.]

“The caption says the scene is the same. Take a moment to look at both images. Now compare that sentence with the highlighted region. The detector sees structural change, so the system challenges the no-change statement. Rejection tells us there’s a conflict. We still have to inspect what actually happened.”

“In this next example the model says two houses. A single roof can have several sections and adjacent houses can touch in a mask. I would need separate building outlines or independent visual confirmation to defend that number. That is why we can defer a plausible sentence.”

### 27–30 minutes / Sujal / Find a small change

[Choose Small corner structure, test_000050. Reset zoom. Ask the audience to locate the roof, pause, then focus the region. Show the size warning. Apply blur or haze if available, then restore Original.]

“This is the kind of case where showing the entire tile can hide the change. The crop makes the corner easier to inspect. It cannot restore detail missing from the original. The warning is important because the model struggled on this size range.”

[In replay, avoid attributing a changed overlay to a fresh neural run. For an unchanged control, open test_000013. Only now expand the reference annotations.]

“These labels are available for our benchmark images. They let us compare after prediction. A new upload has no such answer key.”

### 30–34 minutes / Shoaib / Live upload and deployment

[Check System first. Use the live endpoint. Upload T1.png then T2.png from data/samples/test_accepted_road__levir_mci_test_test_000789. Name it Road demonstration. Leave the optional statement empty. It is a known test example submitted through the upload path. Read the actual output. If the mode says replay or OpenCV, explicitly identify that fallback.]

“We’re sending the image files themselves through the upload form. I’ve left the statement blank so you can see what the active service produces. Here is the caption we received. I’ll compare it to the road footprint and inspect the reason for the decision. The processing panel shows the time for this request. It may differ from a benchmark because of startup and hardware.”

[If verified, show the same pair in Gradio. Show a prechecked GPU request log with identifiers and secrets hidden. Never infer Qwen execution from the presence of a GPU.]

“The main application keeps the review history. The second interface gives us a way to run a pair on demand. The decision path determines whether this particular request needs the larger model.”

### 34–35 minutes / Shoaib / Close

“Think back to the clearing. We had good evidence for a building and weaker evidence for its surroundings. TerraWatch makes that difference visible, lets a reviewer inspect it and records what they decide. In our difficult-case audit, people supported 65 of 67 accepted claims. The two errors and the 53 other decisions are why the review workflow matters. Thank you. We’re happy to take questions.”

## Recovery and rehearsal

- Before Meet, disable notifications, share computer audio only if needed, set browser zoom to 100%, and open the slides, live workspace, local fallback and verified Gradio page in one window. Keep credentials, logs with tokens and personal reviews off screen.
- From the repository root in the configured environment run `python scripts/reproduce_all.py --offline-sample` and `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`. Open http://127.0.0.1:8000/. Check the actual mode. Use an isolated review database for rehearsal.
- If live inference stalls for 20 seconds, switch to local replay and explicitly announce the switch. If the API fails, use slides 2, 5 and 10 and the saved T1, T2, mask_overlay and report.json under data/samples. Never call these a live run.
- If running late, remove the second interface and stress toggle first. Keep the mixed decision, saved record, contradicted claim and live upload. End the demo by minute 39.
- For code questions follow api/main.py → src/models/claims.py → src/evidence/visual_inspector.py → src/inference/verification_pipeline.py and the audit write in api/main.py. Open REPRODUCIBILITY.md and configs/model_registry.json beforehand.

## Panel questions and first responders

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

## Evidence index

The repository snapshot is 979de8b. Use reports/Milestone1_Report.md for scope, Milestone2_Report.md for exclusions, Milestone3_Report.md for interfaces, Milestone4_Report.md for training and seeds, Milestone5_Report.md for held-out metrics and Milestone6_Final_Report.md for the adjudicated audit and deployment. The final audit supersedes the earlier consensus-only score. The additional GPU and ZeroGPU arrangements come from Shoaib’s presentation brief.
"""
(out/'Presenter_Guide.md').write_text(guide+'\n'.join(notes)+demo,encoding='utf8')
with sync_playwright() as w:
 b=w.chromium.launch(channel='msedge')
 p=b.new_page(viewport=dict(width=1280,height=720))
 p.goto(path.resolve().as_uri())
 p.emulate_media(media='print')
 print(p.evaluate("""[...document.querySelectorAll('section')].map(s=>{let t=s.querySelector('h1'),m=s.querySelector('main');return [t.scrollWidth-t.clientWidth,m.scrollHeight-m.clientHeight]})"""))
 p.pdf(path=str(out/'TerraWatch.pdf'),prefer_css_page_size=True,print_background=True)
 b.close()
doc=pdf.open(out/'TerraWatch.pdf')
sheet=Image.new('RGB',(1120,158*4))
for j,page in enumerate(doc):
 pm=page.get_pixmap(matrix=pdf.Matrix(.29,.29))
 sheet.paste(Image.frombytes('RGB',(pm.width,pm.height),pm.samples),(j%4*280,j//4*158))
print(len(doc),len(' '.join(notes).split()))
sheet.save('presentation/keynote-preview.png')
doc.close()


import html, zipfile
copy=(out/"Presenter_Guide.md").read_text(encoding="utf8")
body="<style>@page{size:A4;margin:18mm}body{font:12pt/1.5 Arial;color:#10303a}h1,h2,h3{color:#00695b;line-height:1.2;break-after:avoid}p{break-inside:avoid;margin:10px 0}h2{border-top:1px solid #aaa;padding-top:12px}b{color:#00695b}aside{font-size:10pt;color:#516976}table{width:100%;border-collapse:collapse}td{padding:4px;border-bottom:1px solid #ddd}</style>"
for line in copy.splitlines():
 if not line or line.startswith('|---'):continue
 if line.startswith('|'):
  body+='<table><tr>'+''.join('<td style="width:33%">'+html.escape(v)+'</td>' for v in line.strip('|').split('|'))+'</tr></table>'
  continue
 t='h'+str(len(line.split()[0])) if line.startswith('#') else 'aside' if line.startswith('*Evidence') else 'p'
 v=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',html.escape(line.lstrip('# '))).strip('*').replace(chr(96),'')
 body+=f'<{t}>{v}</{t}>'
with sync_playwright() as w:
 b=w.chromium.launch(channel='msedge')
 p=b.new_page()
 p.set_content(body)
 p.pdf(path=str(out/'Presenter_Guide.pdf'),prefer_css_page_size=True)
 p.goto(path.resolve().as_uri())
 p.keyboard.press('ArrowRight')
 assert p.locator('.on h1').inner_text().startswith("What changed")
 p.keyboard.press('End')
 assert p.locator('.on h1').inner_text()=="What the analyst sees"
 b.close()
with zipfile.ZipFile(root/'TerraWatch_Keynote.zip','w',zipfile.ZIP_DEFLATED) as z:
 for file in out.glob('*'):
  if file.suffix in ['.html','.md','.pdf']:z.write(file,file.name)
 for n in [789,32]:
  for file in next(Path('data/samples').glob('*%06d'%n)).glob('T?.png'):z.write(file,'Demo/'+str(n)+'/'+file.name)



