import glob,re,sys; sys.path.insert(0,'.')
import build as B
S=B.SITE; R='https://github.com/'+B.REPO; slug=B.REPO.split('/')[1]
def fm(p): return dict(l.split(': ',1) for l in open(p).read().split('---')[1].strip().split('\n'))
rows={}
for p in sorted(glob.glob('chapters/[0-9]*.md')):
    i=p.split('/')[1][:-3]; f=fm(p); rows.setdefault(int(f['part']),[]).append(f"| {int(i[:2])} | [{f['title']}]({S}/{i}.html) | [notebook](notebooks/{i}.ipynb) · [Colab](https://colab.research.google.com/github/{B.REPO}/blob/main/notebooks/{i}.ipynb) · [script](scripts/{i}.py) |")
parts=B.PARTS; name=lambda k: parts[k] if isinstance(parts,dict) else parts[k-1]
name=(lambda k,n=name: n(k) if isinstance(n(k),str) else n(k)[0])
t=open('README.head.md').read()+'\n## Chapters\n'
for k in sorted(rows): t+=f"\n### Part {k}. {name(k)}\n\n| | Chapter | Practice |\n|---|---|---|\n"+'\n'.join(rows[k])+'\n'
open('README.md','w').write(t+open('README.tail.md').read())
