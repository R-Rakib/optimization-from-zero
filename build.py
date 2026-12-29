"""Build the book: chapters/*.md -> docs/ (website), notebooks/, and print HTML for the PDF."""
import re, json, html, hashlib, subprocess, sys, base64, shutil, os, glob, tempfile
from pathlib import Path
import markdown, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from nbclient import NotebookClient
from pygments import highlight
from pygments.lexers import get_lexer_by_name
from pygments.formatters import HtmlFormatter
ROOT=Path(__file__).parent; DOCS=ROOT/'docs'; CACHE=ROOT/'build/cache'; CACHE.mkdir(parents=True,exist_ok=True)
REPO='R-Rakib/optimization-from-zero'; GH=f'https://github.com/{REPO}'; SITE='https://r-rakib.github.io/optimization-from-zero'
PARTS={1:'Foundations of Optimisation',2:'Networks, Schedules and Routes',3:'Advanced Methods',4:'Supply Chain Optimisation',5:'Optimisation Meets AI',6:'Doing Research'}
KIND={'story':'Everyday picture','key':'Key idea','warn':'Common mistake','lines':'The code, line by line','try':'Your turn','answer':'Answers','papers':'Read next','new':'What is new','tip':'Tip','challenge':'Challenge'}
WASM={'highspy','cvxpy','numpy','pandas','sklearn','matplotlib','statsmodels','scipy','bs4','xgboost','networkx'}
esc=html.escape
def slugify(s): return re.sub(r'[^a-z0-9]+','-',re.sub(r'<[^>]+>|\$','',s.lower())).strip('-')
def opts(info):
    d=dict(re.findall(r'(\w+)="([^"]*)"',info)); rest=re.sub(r'\w+="[^"]*"','',info).split()
    for r in rest[1:]: d[r]=True
    d['lang']=rest[0] if rest else 'text'; return d
MATH=[]
def protect(t):
    def f(d):
        def g(m): MATH.append((m.group(1).strip(),d)); return f'MATHX{len(MATH)-1}X'
        return g
    parts=re.split(r'(`[^`\n]+`)',t)
    for i in range(0,len(parts),2):
        p=re.sub(r'\$\$(.+?)\$\$',f(True),parts[i],flags=re.S)
        parts[i]=re.sub(r'(?<!\\)\$(?=\S)([^$\n]+?)(?<=\S)\$',f(False),p)
    return ''.join(parts)
def md(t): return markdown.markdown(protect(t),extensions=['tables','sane_lists','attr_list'])
def mdi(t): return re.sub(r'^<p>|</p>$','',md(t).strip())
def fill_math(h):
    if not MATH: return h
    r=json.loads(subprocess.run(['node',str(ROOT/'tools/katex.js')],input=json.dumps(MATH),capture_output=True,text=True,check=True).stdout)
    return re.sub(r'MATHX(\d+)X',lambda m:r[int(m.group(1))],h)
def split(src):
    """yield (type, info, body)"""
    out=[];buf=[];L=src.split('\n');i=0
    def flush():
        t='\n'.join(buf).strip(); buf.clear()
        if t: out.append(('md','',t))
    while i<len(L):
        l=L[i]
        if l.startswith('```'):
            flush(); j=i+1
            while not L[j].startswith('```'): j+=1
            out.append(('code',l[3:].strip(),'\n'.join(L[i+1:j]))); i=j+1
        elif l.startswith('::: '):
            flush(); j=i+1
            while L[j].strip()!=':::': j+=1
            out.append(('box',l[4:].strip(),'\n'.join(L[i+1:j]))); i=j+1
        else: buf.append(l); i+=1
    flush(); return out
class Chapter:
    def __init__(s,path):
        raw=path.read_text(); _,fm,s.src=raw.split('---\n',2); s.meta=dict(l.split(': ',1) for l in fm.strip().split('\n'))
        s.id=path.stem; s.n=int(s.id[:2]); s.part=int(s.meta['part']); s.title=s.meta['title']
        s.cells=[]; s.heads=[]
        def walk(bl):
            for t,i,b in bl:
                if t=='code' and opts(i)['lang']=='python': s.cells.append((opts(i),b))
                elif t=='box': walk(split(b))
        walk(split(s.src))
        mods={m.split('.')[0] for _,c in s.cells for m in re.findall(r'^\s*(?:from|import) (\w+)',c,re.M)}
        rm={m.split('.')[0] for o,c in s.cells if 'norun' not in o for m in re.findall(r'^\s*(?:from|import) (\w+)',c,re.M)}
        s.wasm=all(m in WASM or m in sys.stdlib_module_names for m in rm) and not (mods&{'subprocess','asyncio','urllib'})
        s.mods=mods-set(sys.stdlib_module_names)
    def run(s):
        run=[(o,c) for o,c in s.cells if 'norun' not in o]
        h=hashlib.sha1(('v2'+json.dumps([(c,'error' in o) for o,c in run])).encode()).hexdigest(); f=CACHE/f'{s.id}-{h}.json'
        if not f.exists():
            nb=new_notebook(cells=[new_code_cell(c,metadata={'tags':['raises-exception'] if 'error' in o else []}) for o,c in run])
            tmp=tempfile.mkdtemp(); env=dict(os.environ,MATPLOTLIBRC=str(ROOT/'tools/matplotlibrc')); os.environ.update(env)
            try: NotebookClient(nb,timeout=900,kernel_name='python3',resources={'metadata':{'path':tmp}}).execute()
            except Exception as e: print('FAIL',s.id,re.sub(r'\x1b\[[0-9;]*m','',str(e))[-900:]); raise RuntimeError('cell')
            f.write_text(json.dumps([[dict(x) for x in c.outputs] for c in nb.cells]))
        s.outs=json.loads(f.read_text()); it=iter(s.outs); s.cellout=[None if 'norun' in o else next(it) for o,c in s.cells]
    def out_html(s,k,o):
        h='';xs=[]
        for x in s.cellout[k] or []:
            if xs and x['output_type']=='stream' and xs[-1]['output_type']=='stream' and xs[-1]['name']==x['name']: xs[-1]=dict(xs[-1],text=xs[-1]['text']+x['text'])
            else: xs.append(x)
        for x in xs:
            if x['output_type']=='stream' and x['name']=='stderr': print('  stderr',s.id,k,x['text'][:200]); continue
            if x['output_type']=='error': h+=f'<pre class="out err">{esc(x["ename"]+": "+x["evalue"])}</pre>'; continue
            if x['output_type']=='stream': h+=f'<pre class="out">{esc(x["text"].rstrip())}</pre>'; continue
            d=x['data']
            if 'image/png' in d:
                s.fig+=1; nm=f'{s.id}-{s.fig}.png'; (DOCS/'img').mkdir(exist_ok=True); (DOCS/'img'/nm).write_bytes(base64.b64decode(d['image/png']))
                cap=o.get('cap',''); h+=f'<figure class="fig"><img loading="lazy" src="img/{nm}" alt="{esc(cap or "Chart from the code above")}"><figcaption><b>Figure {s.n}.{s.fig}</b> {esc(cap)}</figcaption></figure>'
            elif 'text/html' in d and '<table' in d['text/html']: h+='<div class="df">'+re.sub(r'<style.*?</style>| border="1"','',d['text/html'],flags=re.S)+'</div>'
            elif 'text/plain' in d and not d['text/plain'].startswith(('<Axes','Text(','<matplotlib','[<matplotlib')): h+=f'<pre class="out">{esc(d["text/plain"])}</pre>'
        return h
    def blocks(s,bl):
        return ''.join(getattr(s,'r_'+t)(i,b) for t,i,b in bl)
    def r_md(s,i,b):
        h=md(b)
        def h2(m):
            s.sec+=1; t=m.group(1); a=f'c{s.n}-{slugify(t)}'; s.heads.append((f'{s.n}.{s.sec}',t,a)); return f'<h2 id="{a}"><span class="no">{s.n}.{s.sec}</span> {t}</h2>'+('<p class="lvl">Intermediate to advanced. Beginners may skip this section on a first reading.</p>' if t.startswith('Going deeper') else '')
        h=re.sub(r'<h2>(.*?)</h2>',h2,h)
        h=re.sub(r'<table>','<div class="tw"><table>',h).replace('</table>','</table></div>')
        return re.sub(r'<p>\{\{w:(\w+)\}\}</p>',lambda m:f'<div class="widget" data-w="{m.group(1)}"></div>',h)
    def r_code(s,i,b):
        o=opts(i); L=o['lang']
        if L=='flow':
            rows=''
            for ln in b.strip().split('\n'):
                rows+='<div class="frow">'+''.join('<span class="fg">'+('<span class="ar">→</span>' if j else '')+'<span class="fb">'+mdi(x.strip()).replace(' | ','<small>',1)+('</small>' if ' | ' in x else '')+'</span></span>' for j,x in enumerate(ln.split('->')))+'</div>'
            s.fig+=1; return f'<figure class="fig flow">{rows}<figcaption><b>Figure {s.n}.{s.fig}</b> {esc(o.get("cap",""))}</figcaption></figure>'
        hl=highlight(b,get_lexer_by_name(L if L!='text' else 'text'),HtmlFormatter(nowrap=True))
        if L!='python': return f'<div class="cell plain"><div class="ch"><span>{esc(o.get("name",L))}</span></div><pre class="hl">{hl}</pre></div>'
        k=s.k; s.k+=1; out=s.out_html(k,o)
        if 'hide' in o: return out
        s.cn+=1; lab=f'Code {s.n}.{s.cn}'; nr=o.get('norun')
        run='' if nr or not s.wasm else '<button class="run">Run</button>'
        note=f'<div class="nr"><b>Not run for this book.</b> {esc(nr)}</div>' if nr else ''
        olab='<div class="ol">Output</div>' if '<pre class="out' in out[:20] else ''
        return f'<div class="cell" data-k="{k}"><div class="ch"><span>{lab}</span><i></i>{run}<button class="copy">Copy</button></div><pre class="hl">{hl}</pre>{note}<div class="res">{olab}{out}</div></div>'
    def r_box(s,i,b):
        k,_,t=i.partition(' ')
        if k=='quiz':
            qs=[];cur=None
            for l in b.strip().split('\n'):
                if l.startswith('Q: '): cur={'q':l[3:],'o':[]}; qs.append(cur)
                elif l[:2] in('- ','+ '): cur['o'].append((l[0]=='+',l[2:]))
                elif l.startswith('! '): cur['e']=l[2:]
            h='';key=[]
            for q in qs:
                assert sum(x for x,_ in q['o'])==1,(s.id,q); s.q+=1; a=[x for x,_ in q['o']].index(True); key.append(f'<b>{s.q}</b> {"ABCD"[a]}: {mdi(q["e"])}')
                h+=f'<div class="q" data-a="{a}"><p><b>{s.q}.</b> {mdi(q["q"])}</p>'+''.join(f'<button class="opt"><b>{"ABCD"[j]}</b> <span>{mdi(x)}</span></button>' for j,(_,x) in enumerate(q['o']))+f'<p class="ex">{mdi(q["e"])}</p></div>'
            return f'<section class="box quiz"><h4>Quick check</h4>{h}<p class="keyp"><em>Key.</em> {"  ".join(key)}</p></section>'
        if k=='lines':
            rows=''.join('<tr><td><code>'+esc(x.split(' || ')[0].strip())+'</code></td><td>'+mdi(x.split(' || ')[1])+'</td></tr>' for x in b.strip().split('\n'))
            return f'<section class="box lines"><h4>{t or KIND[k]}</h4><table>{rows}</table></section>'
        inner=s.blocks(split(b)); lab=KIND[k]
        if k=='answer': return f'<details class="box answer"><summary>{t or lab}</summary>{inner}</details>'
        return f'<section class="box {k}"><h4>{lab}{": "+mdi(t) if t else ""}</h4>{inner}</section>'
    def render(s):
        s.k=s.cn=s.fig=s.sec=s.q=0; s.heads=[]
        goals=''.join(f'<li>{mdi(g)}</li>' for g in s.meta['goals'].split('; '))
        s.top=f'<header class="chead"><p class="pt">Part {s.part} · {PARTS[s.part]}</p><h1 id="ch{s.n}"><span>{s.n}</span>{s.title}</h1><p class="lead">{mdi(s.meta["lead"])}</p><div class="goals"><b>In this chapter you will</b><ul>{goals}</ul></div></header>'
        s.body=s.blocks(split(s.src)); return s
    def notebook(s):
        c=[new_markdown_cell(f'# Chapter {s.n}: {s.title}\n\nPractice notebook for **Optimization from Zero**. Read the chapter: {SITE}/{s.id}.html\n\n{s.meta["lead"]}')]
        pk=[{'sklearn':'scikit-learn','bs4':'beautifulsoup4'}.get(m,m) for m in s.mods if m in('highspy','ortools','cvxpy','pymoo','statsmodels')]
        if s.mods&{'highspy','ortools','pymoo'}: c.append(new_code_cell('# Colab needs these extra packages. Skip if you have them.\n%pip install -q '+' '.join(sorted(pk)).replace('pulp','"pulp>=4" highspy').replace('mcp','"mcp>=2"')))
        k=0
        def walk(bl,boxed=''):
            nonlocal k
            for t,i,b in bl:
                if t=='md':
                    b=re.sub(r'\{\{w:\w+\}\}',f'*(Interactive figure: see the website.)*',b)
                    c.append(new_markdown_cell((f'**{boxed}**\n\n' if boxed else '')+b)); boxed=''
                elif t=='code':
                    o=opts(i)
                    if o['lang']=='python':
                        if 'norun' in o: c.append(new_markdown_cell(f'> **Optional cell.** {o["norun"]}'))
                        cell=new_code_cell(b); 
                        if s.cellout[k]: cell.outputs=[nbformat.from_dict(x) for x in s.cellout[k] if x.get('name')!='stderr']
                        c.append(cell); k+=1
                    elif o['lang']=='flow': c.append(new_markdown_cell('\n\n'.join(b.strip().replace('->','→').split('\n'))))
                    else: c.append(new_markdown_cell(f'```{o["lang"]}\n{b}\n```'))
                else:
                    kd,_,ti=i.partition(' ')
                    if kd in('quiz',): continue
                    if kd=='lines': c.append(new_markdown_cell('**Line by line**\n\n'+'\n'.join('- `'+x.split(' || ')[0].strip()+'`: '+x.split(' || ')[1] for x in b.strip().split('\n'))))
                    else:
                        walk(split(b),KIND[kd]+(': '+ti if ti else ''))
                        if kd=='try': c.append(new_code_cell('# Write your own solution here before opening the answers\n'))
        walk(split(s.src)); nb=new_notebook(cells=c,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'}})
        for j,x in enumerate(nb.cells): x['id']=f'c{j:03d}'
        nbformat.validate(nb); return nb
def main(only=None):
    sys.path.insert(0,str(ROOT)); 
    paths=sorted((ROOT/'chapters').glob('[0-9]*.md'))
    if only: paths=[p for p in paths if p.name[:2] in only]
    if not only and DOCS.exists(): shutil.rmtree(DOCS)
    DOCS.mkdir(exist_ok=True); chs=[]
    for p in paths:
        c=Chapter(p)
        try: c.run()
        except RuntimeError:
            if only: continue
            raise
        c.render(); chs.append(c)
        words=len(re.sub(r'<[^>]+>',' ',c.body).split()); print(c.id,'cells',len(c.cells),'figs',c.fig,'quiz',c.q,'words',words,'browser' if c.wasm else 'colab')
    if only: return
    import theme; theme.write(chs)
if __name__=='__main__':
    sys.path.insert(0,str(ROOT)); import build as B
    B.main(set(sys.argv[1:]) or None)
