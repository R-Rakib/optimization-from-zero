import json, re, shutil, random, math
from build import *
FM={'SS':'source-serif-4','SC':'source-code-pro'}
def art(w=720,h=250,seed=11):
    r=random.Random(seed); cols=['#6fb1ff','#4fd6bd','#c99bff','#ff9b63','#ff7fb3','#b4e06a']; s=''
    dep=[(w*.2,h*.5),(w*.5,h*.42),(w*.8,h*.55)]; k=0
    for (dx,dy) in dep:
        for q in range(4):
            a0=q*math.pi/2+r.random()*.5; pts=[(dx+math.cos(a0+t*.32)*(40+30*math.sin(math.pi*(t+1)/6)+r.random()*22)*1.45,dy+math.sin(a0+t*.32)*(38+34*math.sin(math.pi*(t+1)/6)+r.random()*16)) for t in range(5)]
            P=[(dx,dy)]+pts+[(dx,dy)]; c=cols[k%6]; k+=1
            s+='<path d="M'+'L'.join(f'{x:.0f},{y:.0f}' for x,y in P)+f'" fill="{c}" fill-opacity=".1" stroke="{c}" stroke-width="2.4" stroke-linejoin="round"/>'
            s+=''.join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="{c}"/>' for x,y in pts)
    for (dx,dy) in dep: s+=f'<rect x="{dx-11:.0f}" y="{dy-11:.0f}" width="22" height="22" rx="3" fill="#ffd58a"/>'
    return f'<svg viewBox="0 0 {w} {h}" aria-hidden="true">{s}</svg>'
def side(chs,cur=None):
    h='<input id="q" type="search" placeholder="Search the book" aria-label="Search the book"><div id="hits"></div><a href="index.html">Contents</a>'; p=0
    for c in chs:
        if c.part!=p: p=c.part; h+=f'<h5 class="p{p}">Part {p}. {PARTS[p]}</h5>'
        on=c is cur; h+=f'<a class="p{p}{" on" if on else ""}" data-c="{c.id}" href="{c.id}.html">{c.n}. {c.title}</a>'
        if on: h+=''.join(f'<a class="sub" href="#{a}">{t}</a>' for _,t,a in c.heads)
    return h+f'<h5>More</h5><a href="glossary.html">Glossary</a><a href="about.html">About and sources</a>'
def page(title,main,chs,cur=None,desc=''):
    return f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title><meta name="description" content="{esc(desc)}"><link rel="stylesheet" href="katex/katex.min.css"><link rel="stylesheet" href="style.css"><script>try{{for(const k of['theme','colour']){{const v=JSON.parse(localStorage.getItem('ofz-'+k));if(v)document.documentElement.dataset[k]=v}}}}catch{{}}</script></head><body class="p{cur.part if cur else 1}"{f' data-ch="{cur.id}"' if cur else ''}><div class="top"><button id="menu">Contents</button><b><a href="index.html">Optimization from Zero</a></b><i></i><button id="col">Colours: rich</button><button id="dark">Dark / light</button><a class="b hm" href="{GH}">GitHub</a></div><div class="wrap"><nav class="side" aria-label="Contents">{side(chs,cur)}</nav><main>{main}</main></div><script src="widgets.js"></script><script src="app.js"></script></body></html>'''
def write(chs):
    S=ROOT/'site'; T=ROOT/'tools/node_modules'; f=DOCS/'fonts'; f.mkdir()
    for a,b in [('s4','source-serif-4-latin-400-normal'),('s4i','source-serif-4-latin-400-italic'),('s6','source-serif-4-latin-600-normal'),('s7','source-serif-4-latin-700-normal')]: shutil.copy(T/f'@fontsource/source-serif-4/files/{b}.woff2',f/f'{a}.woff2')
    for a,b in [('c4','400'),('c6','600')]: shutil.copy(T/f'@fontsource/source-code-pro/files/source-code-pro-latin-{b}-normal.woff2',f/f'{a}.woff2')
    (DOCS/'katex').mkdir(); shutil.copy(T/'katex/dist/katex.min.css',DOCS/'katex'); shutil.copytree(T/'katex/dist/fonts',DOCS/'katex/fonts',ignore=shutil.ignore_patterns('*.ttf','*.woff'))
    for x in('style.css','app.js','widgets.js'): shutil.copy(S/x,DOCS/x)
    (DOCS/'.nojekyll').write_text('')
    NB=ROOT/'notebooks'; SC=ROOT/'scripts'
    for d in(NB,SC): shutil.rmtree(d,ignore_errors=True); d.mkdir()
    (DOCS/'notebooks').mkdir(); idx=[]
    for i,c in enumerate(chs):
        nb=c.notebook(); nbformat.write(nb,NB/f'{c.id}.ipynb'); shutil.copy(NB/f'{c.id}.ipynb',DOCS/'notebooks')
        (SC/f'{c.id}.py').write_text(f'# Chapter {c.n}: {c.title}\n# Practice code for Optimization from Zero ({SITE})\n\n'+'\n\n'.join((f'# --- optional: {o["norun"]}\n'+re.sub('^','# ',b,flags=re.M)) if 'norun' in o else b for o,b in c.cells)+'\n')
        acts=f'<div class="acts"><a class="btn pr" download href="notebooks/{c.id}.ipynb">Download practice notebook</a><a class="btn" href="https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{c.id}.ipynb">Open in Colab</a><a class="btn" href="{GH}/blob/main/scripts/{c.id}.py">Code on GitHub</a></div>'
        if c.wasm: acts+='<p><small>Press Run on any code block to run it here in the browser. You can edit the code first.</small></p>'
        pn='<div class="pn">'+(f'<a class="btn" href="{chs[i-1].id}.html">← {chs[i-1].n}. {chs[i-1].title}</a>' if i else '<span></span>')+(f'<a class="btn pr" href="{chs[i+1].id}.html">{chs[i+1].n}. {chs[i+1].title} →</a>' if i+1<len(chs) else '<a class="btn" href="glossary.html">Glossary →</a>')+'</div>'
        (DOCS/f'{c.id}.html').write_text(fill_math(page(f'{c.n}. {c.title} · Optimization from Zero',c.top+acts+c.body+'<div class="acts"><button class="btn" id="done">Mark chapter as finished</button></div>'+pn,chs,c,c.meta['lead'])))
        bits=re.split(r'<h2 id="([^"]+)">(.*?)</h2>',c.body); cl=lambda x:html.unescape(re.sub(r'\s+',' ',re.sub(r'<[^>]+>|MATHX\d+X',' ',x))).strip()
        idx.append([f'{c.id}.html',f'{c.n}. {c.title}',cl(c.meta['lead']+' '+bits[0])[:2500]])
        for j in range(1,len(bits),3): idx.append([f'{c.id}.html#{bits[j]}',cl(bits[j+1])+' ('+c.title+')',cl(bits[j+2])[:5000]])
    (DOCS/'search.json').write_text(json.dumps(idx,ensure_ascii=False))
    p=0;toc=''
    for c in chs:
        if c.part!=p: p=c.part; toc+=f'<h2 class="p{p}">Part {p}. {PARTS[p]}</h2>'
        toc+=f'<a class="c p{p}" data-c="{c.id}" href="{c.id}.html"><b>{c.n}</b><span>{c.title}</span><small>{c.meta["time"]}</small></a>'
    front=(ROOT/'chapters/front.md').read_text(); gl=(ROOT/'chapters/glossary.md').read_text(); ab=(ROOT/'chapters/about.md').read_text()
    idxm=f'<div class="cov"><h1>Optimization from Zero</h1><p class="sub">Operations research and supply chains, from your first model to a research paper</p>{art()}</div><div class="acts"><a class="btn pr" id="cont" href="{chs[0].id}.html">Start with Chapter 1</a><a class="btn" href="optimization-from-zero.pdf">Read the PDF</a><a class="btn" href="{GH}/archive/refs/heads/main.zip">Download all practice code (zip)</a></div><p id="progt"></p><div class="bar" id="prog" data-t="{len(chs)}"><div></div></div>{md(front)}<div class="toc">{toc}</div>'
    (DOCS/'index.html').write_text(fill_math(page('Optimization from Zero: operations research and supply chains',idxm,chs,None,'A free interactive book on operations research, optimisation and supply chains, with practice code.')))
    (DOCS/'glossary.html').write_text(fill_math(page('Glossary · Optimization from Zero',md(gl),chs))); (DOCS/'about.html').write_text(fill_math(page('About · Optimization from Zero',md(ab),chs)))
    # print
    pt='';p=0;body=''
    for c in chs:
        if c.part!=p:
            p=c.part; pt+=f'<h3 class="p{p}">Part {p}. {PARTS[p]}</h3>'
            body+=f'<section class="partp p{p}"><p class="big">{p}</p><h1 id="part{p}">{PARTS[p]}</h1><p>'+' · '.join(x.title for x in chs if x.part==p)+'</p></section>'
        pt+=f'<a class="c p{p}" href="#ch{c.n}"><span>{c.n}</span><span>{c.title}</span><u></u><span data-p="ch{c.n}"></span></a>'+''.join(f'<a class="s" href="#{a}"><span>{n}</span><span>{t}</span><u></u><span data-p="{a}"></span></a>' for n,t,a in c.heads)
        b=c.body.replace('loading="lazy" ','').replace('<details ','<details open ')
        body+=f'<section class="chapter p{p}">{c.top}<p style="font-size:.88em">Practice code: <a href="{GH}/blob/main/notebooks/{c.id}.ipynb">notebooks/{c.id}.ipynb</a> · <a href="https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{c.id}.ipynb">open in Colab</a> · <a href="{SITE}/{c.id}.html">interactive version</a></p>{b}</section>'
    pt+='<a class="c" href="#glossary"><span>Glossary</span><u></u><span data-p="glossary"></span></a><a class="c" href="#about"><span>About and sources</span><u></u><span data-p="about"></span></a>'
    def ph(x,i): return re.sub('<h1>',f'<h1 id="{i}">',md(x),count=1)
    H=f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Optimization from Zero</title><link rel="stylesheet" href="katex/katex.min.css"><link rel="stylesheet" href="style.css"><style>{(S/"print.css").read_text()}</style><script>window.PRINT=1</script></head><body class="p1"><main><section class="cover"><h1>Optimization <br>from Zero</h1><p class="s">Operations research and supply chains,<br>from your first model to a research paper</p>{art()}<p class="by">Riasad Rahman Rakib<br>Edition 1 · December 2026</p></section><section>{ph("# How to use this book"+chr(10)*2+front,"front")}</section><section class="chapter ptoc"><h1 id="contents">Contents</h1>{pt}</section>{body}<section class="chapter">{ph(gl,"glossary")}</section><section class="chapter">{ph(ab,"about")}</section></main><script src="widgets.js"></script></body></html>'''
    (DOCS/'print.html').write_text(fill_math(H)); print('site written')
