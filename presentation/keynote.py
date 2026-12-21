def inline(file):
 return 'data:image/'+file.suffix[1:]+';base64,'+b64encode(file.read_bytes()).decode()
orbit=inline(Path('frontend/public/orbit.jpg'))
screen=inline(root/'workspace.png')
def content(n,s):
 pages[n-1]=re.sub('<main>.*?</main>',lambda m:'<main>'+s+'</main>',pages[n-1],flags=re.S)
def title(n,t):
 pages[n-1]=re.sub('<h1>.*?</h1>','<h1>'+t+'</h1>',pages[n-1])
content(1,'<p>Which changes can we verify<br>from satellite images?</p>')
content(2,'<div class="wipe">'+img(32,'T1')+img(32,'T2')+'''<i></i><input aria-label="Compare dates" type="range" value="48" oninput="this.parentNode.style.setProperty('--x',this.value+'%')"><u>Before</u><u>After</u></div><blockquote>“some <b>buildings</b> appear in the <b>woods</b>”</blockquote>''')
title(3,'How we separated training and test scenes')
content(3,'<div class="split"><span>10,077 original pairs from LEVIR-MCI</span>'+metric('9,544','image pairs after quality checks')+'<div class="track"><i></i><i></i><i></i></div><div class="labels">6,444 training　　 1,242 validation　　 1,858 test</div></div><div class="stack">'+''.join(img(q,'T2') for q in [32,789,123])+'</div>')
title(4,'Two models examine the same scene')
content(4,'<div class="arch"><div>'+img(789,'T1')+img(789,'T2')+'Two dates</div>→<div><b>BIT</b>Change mask<hr><b>RSCaMa</b>Caption</div>→<div>'+img(789,'mask_overlay')+'Match claims<br>to regions</div>→<div><b>Verifier</b>Accept, reject<br>or defer</div></div>')
title(5,'BIT maps changes to roads and buildings')
title(6,'33 full-data training runs')
title(7,'BIT won 12 of 17 stress tests')
content(7,'<div class="stress">'+''.join(f'<div><label>{k}</label><div><i style="width:{v}%"><span>{v}%</span></i><i style="width:{w}%"><span>{w}%</span></i></div></div>' for k,v,w in [('Clean images','75.93','76.73'),('Half resolution','71.98','59.94'),('Severe blur','40.54','6.91'),('15% haze','62.66','69.13')])+'</div>')
pages[6]=re.sub('<footer>.*?</footer>','<footer>Change-class mean IoU　　 <b>BIT · D03</b>　　 <span style="color:#a8b6ff">Siamese U-Net · A03</span></footer>',pages[6])
title(8,'False alarms on unchanged scenes')
title(9,'A fluent caption can still miss a change')
title(10,'The roof is visible. What about the woods?')
title(11,'How the verifier handles each claim')
title(12,'Which claims matched the reference labels?')
title(13,'Reviewers supported 65 of 67 accepted claims')
content(13,'<div class="cols"><div>'+metric("97.01%","of accepted claims had human support")+'</div><div><div class="dots">'+'<i></i>'*67+'</div><p>65 supported · 2 errors</p><span>120 claims reviewed independently<br>18 required a third reviewer</span></div></div>')
title(14,'Small changes are easiest to miss')
title(15,'Processing time on CPU and GPU')
content(16,'<img class="product" src="'+screen+'"><p><b>TerraWatch</b>Image comparison<br>Claim review<br>Decision history</p><p><b>Deployment</b>Google Cloud GPU<br>Hugging Face ZeroGPU</p>')
theme="""
section,section.dark{--accent:#77f4d9;background:radial-gradient(ellipse at 90% 110%,#12465e 0,transparent 47%),linear-gradient(122deg,#050810 44%,#101932);color:white;overflow:hidden;font-family:'Segoe UI',sans-serif}
section:nth-child(3n){background:radial-gradient(ellipse at 10% 105%,#11394f,transparent 60%),#060b15}
section:nth-child(4n+1),section:nth-child(16){background:linear-gradient(110deg,#020511 20%,#040914d9 80%),url(ORBIT) center/cover}
section:first-child{background:linear-gradient(90deg,#01040de8 2%,#03061255 70%),url(ORBIT) center/cover}
section:first-child h1{font-size:135px;letter-spacing:-9px;margin:114px 0 12px;line-height:1.2;background:linear-gradient(120deg,#fff 20%,#8aefff 70%);background-clip:text;color:transparent}
section:first-child p{font-size:38px;letter-spacing:-1px;color:#ddf0ff}
section:first-child footer{font-weight:400;line-height:1.65;color:#e0ebf9}
header{font:600 16px 'Segoe UI';letter-spacing:3px}
header:before{content:'';display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--accent);box-shadow:0 0 18px #59ffe9;margin-right:14px}
h1{font-size:51px;letter-spacing:-2px;line-height:1.12;margin-top:15px}
footer{font:500 23px 'Segoe UI';bottom:79px;color:#eaf4ff}
small,em{font:15px 'Segoe UI';color:#a2b3cd;bottom:32px}
em{color:var(--accent);font-weight:600}
main{top:155px;bottom:130px}
strong{font:650 118px/1.14 'Segoe UI';letter-spacing:-7px;background:linear-gradient(115deg,#e1fff9,#4cf7d8 45%,#7c99ff);background-clip:text;color:transparent}
p,main span{color:#bfd0e5}
.cols{gap:70px}
.cols p{font-size:26px;max-width:485px}
.cols>div:has(>strong:only-of-type){flex:.85}
section:nth-child(9) .cols>div:first-child strong{font-size:72px;letter-spacing:-3px;color:white}
table{font-size:24px;font-variant-numeric:tabular-nums}
td{padding:18px 0;border-color:#ffffff30}
tr:first-child{font-size:20px}
section:nth-child(11) td:last-child{color:var(--accent)}
img{border-radius:14px;box-shadow:0 20px 40px #0005}
.photos{gap:24px}
figure img{width:365px;height:365px;object-fit:contain;background:#040814}
figcaption{color:#bbd3ed;font-weight:500}
.wipe{position:absolute;right:0;top:-60px;width:482px;height:482px;--x:48%;border-radius:18px;overflow:hidden}
.wipe img,.wipe input{position:absolute;inset:0;width:100%;height:100%}
.wipe img+img{clip-path:inset(0 0 0 var(--x))}
.wipe i{position:absolute;left:var(--x);height:100%;width:3px;background:white}
.wipe i:after{content:"↔";position:absolute;top:46%;left:-20px;background:white;color:black;border-radius:50%;width:44px;line-height:44px;text-align:center;font-size:27px}
.wipe input{opacity:0;cursor:ew-resize;z-index:5}
u{position:absolute;left:16px;bottom:16px;background:#030713db;padding:8px 15px;border-radius:7px;text-decoration:none}
u+u{left:auto;right:16px}
blockquote{font-size:68px;line-height:1.1;width:580px;letter-spacing:-2px;margin:0}
b{color:var(--accent)}
.stack{position:absolute;right:0;width:435px;height:390px;perspective:950px}
.stack img{position:absolute;right:0;width:310px;height:310px;transform:rotateY(-34deg) rotateX(12deg);border:1px solid #b9ffff7a}
.stack img:nth-child(2){right:70px;top:35px}
.stack img:last-child{right:145px;top:70px}
.split{width:640px;font-size:25px}
.track{display:flex;gap:5px;margin:42px 0 15px}
.track i{height:13px;background:#76f6d6;width:67.5%}
.track i+i{width:13%;background:#82baff}
.track i:last-child{width:19.5%;background:#ad96ff}
.labels{font-size:22px}
.arch{display:flex;align-items:center;justify-content:space-between;font-size:49px;color:#77f4d9}
.arch div{color:white;font-size:29px;line-height:1.32}
.arch b,main>p b{display:block}
.arch img{height:138px;margin-bottom:12px}
hr{border:0;border-top:1px solid #ffffff33;margin:32px 0}
.stress>div{display:grid;grid-template-columns:290px auto;align-items:center;font-size:25px;margin:19px 0}
.stress i,.bars i{display:block;background:linear-gradient(90deg,#2fcaba,#91ffdc);border-radius:0 5px 5px 0;transform-origin:left;animation:grow .75s both}
.stress i{height:27px;white-space:nowrap;position:relative;font:600 21px/27px 'Segoe UI';margin:5px 0}
.stress i+i{background:#96a9ff}
.bars>div:not(:last-child) i{background:linear-gradient(90deg,#445692,#a3baff)}
.bars>div:not(:last-child) b{color:#fff}
.dots{display:grid;grid-template-columns:repeat(10,1fr);gap:10px;margin-bottom:24px}
.dots i{width:24px;height:24px;border-radius:50%;background:#78efd3;box-shadow:0 0 14px #54efd533}
.dots i:nth-last-child(-n+2){background:#ff926a}
.product{position:absolute;right:0;height:440px;top:-17px;border:1px solid #ffffff30;box-shadow:0 16px 65px #10629355}
.on h1,.on figure,.on .arch div,.on .cols>div,.on .product,.on .stack img{animation:lift .65s cubic-bezier(.2,.7,.2,1) backwards}
.on figure:nth-child(2),.on .arch div:nth-child(2),.on .cols>div+div{animation-delay:.15s}
.on figure:last-child,.on .arch div:nth-child(3){animation-delay:.3s}
.on .arch div:last-child{animation-delay:.45s}
@keyframes lift{from{opacity:0;translate:0 22px;filter:blur(6px)}}
@media print,(prefers-reduced-motion:reduce){*{animation:none!important}}
section:nth-of-type(2) main{justify-content:flex-start}section:nth-of-type(2) .wipe img{height:100%}blockquote{color:white}.stress i span{position:absolute;left:calc(100% + 14px);color:#fff}@media print{section:first-child h1,strong{background:none;color:#85f7df}section:first-child h1{color:white}section:nth-of-type(2) .wipe img{height:299px}.wipe{display:flex;gap:12px;width:610px;align-items:center}.wipe img,.wipe img+img{position:static;width:299px;height:299px;clip-path:none}.wipe i,.wipe input{display:none}u{bottom:100px}blockquote{width:515px;font-size:58px}}
"""
html=html.split('</style>')[0]+theme.replace('ORBIT',orbit)+'</style>'+''.join(pages)+html[html.index('<div id=ui>'):]




