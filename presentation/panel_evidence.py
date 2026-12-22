from textwrap import dedent
repo='https://github.com/shoaib2000857/Group-7-DS-and-AI-Lab-Project/blob/main/'
det='scripts/train_detector_full.py'
cap='scripts/train_captioner_full.py'
claims='src/models/claims.py'
vis='src/evidence/visual_inspector.py'
audit='scripts/run_verification_audit.py'
rob='scripts/eval_robustness_transfer.py'
api='api/main.py'
verification='src/inference/verification_pipeline.py'
sources=[(claims,144),(claims,194),(audit,177),('src/data/audit.py',20),(verification,90),(det,276),(det,594),(rob,43),(rob,218),(cap,870),(cap,753),(cap,469),(vis,219),(verification,179),(audit,177),(audit,177),(cap,81),(api,1760),(api,1778),(claims,144)]
def logrow(path,idx):
 return json.loads(read(path).splitlines()[idx])
d=logrow(d03,24)
c=logrow(c06,6)
v=js(V)
h=js(H)
def fields(obj,keys):
 return '\n'.join(f'{key}    {obj[key]:.5g}' for key in keys.split())
result=[
('Analysis workflow','Two dates for the same location. The detector identifies changed regions and the captioner describes the pair. Each finding retains a link to the original imagery.'),
('Woodland example','Test pair 000032. The building has pixel evidence. The woodland description falls outside the detector’s classes, so the case still needs review.'),
('Evaluation method','Accepted precision divides supported accepts by all accepts. Coverage divides all accepts by the number of claims evaluated.'),
('Dataset results','40,308 files checked across 10,077 pairs. 533 exclusions.\n'+'    '.join(f'{k}   {z["count"]:,}' for k,z in js(M/'portable_data_receipt.json')['levir_mci'].items())+'\nTraining manifest SHA-256   '+js(M/'portable_data_receipt.json')['levir_mci']['train']['manifest_sha256']),
('Model inputs and outputs','BIT takes paired 256 × 256 frames and returns three scores per pixel. RSCaMa takes two 224 × 224 frames and generates text. Region extraction connects the outputs.'),
('Detector results','BIT D03 on 1,858 pairs. Road IoU 74.53%, building IoU 77.33%, mean change IoU 75.93% and binary F1 86.83%.'),
('Detector training log','D03     Batch 16 × 2     Head 0.0003     Backbone 0.00003\n'+fields(d,'epoch val_change_miou val_road_iou val_building_iou')),
('Stress test results','Change mIoU (%)                         BIT       Siamese U-Net\nClean images                           75.93          76.73\nHalf resolution                        71.98          59.94\nSevere blur                            40.54           6.91\n15% haze                               62.66          69.13'),
('Size and transfer results','1–250 changed pixels, 20 pairs. Five predictions contained no change pixels. Binary F1 was 12.99%.\nSECOND-CC, 1,142 pairs. Building recall was 22.80%.'),
('Caption training log','C06     Frozen CLIP     AdamW with cosine decay\n'+fields(c,'epoch val_bleu4 val_changed_bleu4 val_unchanged_fa_rate')),
('Caption validation results','C03 had the lowest unchanged alarm rate (0.47%). C04 led on changed scenes (0.4380 BLEU-4). C06 led overall (0.6358 BLEU-4).'),
('Caption test results','C06 on 1,858 pairs and 9,290 references. BLEU-4 0.6126 and BERTScore F1 0.9490.\nUnchanged false alarms 3.57%. Changed scenes missed 11.78%.'),
('Visual evidence','The inspector compares crops from matching coordinates. Visibility and structural changes inform the check. A connected region can contain multiple roofs.'),
('Validation settings',fields(v['validation_calibration_locked']['locked_params'],'tau_accept tau_reject mask_alarm_px')+'\n18 of 185 test claims reached Qwen3-VL.'),
('Verification results',fields(v['test_settings_comparison']['7_m5_calibrated_mask_first_hybrid'],'total_claims accepted rejected deferred proxy_supported_precision_strict')),
('Independent review results','Initial ratings    '+str(h['pooled']['confusion_matrix'])+'\n'+fields(h['policies']['hybrid'],'n_accepted n_supported groundedness')+'\n95% Wilson interval    89.75% to 99.18%'),
('Hardware results','Detector latency (ms)    RTX 4060  7.64    T4  16.93    M4 GPU  20.52    M4 CPU  43.87\nRTX 4060 caption inference    Reference 89.35 ms    Triton 23.30 ms'),
('Cloud Run results','4 virtual CPUs and 8 GiB memory. Warm upload 1.09 s, including 209.7 ms for detection and 787.6 ms for captioning. Qwen was disabled.'),
('Review record','The API records the claim, reviewer, original verdict, human action and comment. Open review history to find the saved decision.'),
('Results across evaluation sets','Automatic reference check    124 supported of 132 accepted\nHuman review    65 supported of 67 accepted\nThe denominators reflect different evaluation samples.')]
def link(p,l,label):
 return f'<a target="_blank" rel="noopener noreferrer" href="{repo}{p}#L{l}">{label} ↗</a>'
for i,((p,l),(title,value)) in enumerate(zip(sources,result)):
 n=i+1
 snippet=dedent('\n'.join(read(p).splitlines()[l-1:l+6])).strip()
 panel=f'<dialog aria-label="Evidence"><button onclick="this.parentElement.close()" aria-label="Close">×</button><h3>{title}</h3><pre>{html.escape(value)}</pre><div>{link(p,l,p+"  ·  L"+str(l))}</div><pre class="source">{html.escape(snippet)}</pre><nav>{link(det,1,"Detector training")}{link(cap,1,"Caption training")}{link(audit,177,"Evaluation")}</nav></dialog>'
 S[i]=S[i].split('<dialog>')[0]+f'<span class="folio">{n:02} / 20</span>'+panel+'</section>'
 N[i]=re.sub(r'^\*\*Evidence\*\*.*$', '',N[i],flags=re.M).rstrip()+f'\n\n**Evidence**  {title}. Open {p} at line {l}.\n'
 N[i]=N[i].replace(f'## {n:02}   ',f'## Slide {n:02} / 20   ')
css+=""".folio{position:absolute;right:44px;bottom:20px;font-size:17px;font-weight:600;font-variant-numeric:tabular-nums;color:#526680;letter-spacing:1.4px}.hero .folio{color:white;text-shadow:0 1px 5px #000}.on dialog{background:white;color:#112640;border-radius:18px;width:min(1060px,92vw);padding:34px 42px;box-shadow:0 22px 95px #071f4440}dialog button{float:right;border:0;background:transparent;font:30px Arial;color:#354c69;cursor:pointer}dialog a{color:#0056ba;text-decoration:none;font:600 18px 'Segoe UI'}dialog a:hover{text-decoration:underline}dialog nav{display:flex;gap:32px;flex-wrap:wrap}dialog pre{font-size:18px;line-height:1.4}dialog .source{background:#101f33;color:#e5f2ff;border-radius:10px;padding:20px;tab-size:4}"""
tail=tail.replace("guide=re.sub('<[^>]+>','',guide)","guide=re.sub('<[^>]+>','',guide).replace('Additional run tables follow only for questions.','The training register is in the notes for questions.').replace('Trace the upper-left roof across the three frames.','Trace the upper-left roof across both dates.').replace('Keep the matrix visible.','Point to precision and coverage.').replace('Follow both inputs across the table. Use E for the final tensor contracts.','Follow the two branches. Use E for model inputs and outputs.').replace('scroll to validation','point to validation').replace('Open E for the complete experiment rows.','Open E for the key comparisons.').replace('Show the Cloud Run column','Show the Cloud Run timings').replace('Show E for the hardware matrix','Show E for hardware results').replace('Show the changed and unchanged fields','Show the changed and unchanged fields').replace('E opens and closes the embedded evidence.', 'E opens and closes the embedded evidence. Source links open GitHub in a new tab. The results and code excerpts work offline.')")


