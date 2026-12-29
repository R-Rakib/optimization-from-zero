import asyncio, re, subprocess, sys, threading, http.server, functools, fitz
from pathlib import Path
from playwright.async_api import async_playwright
D=Path(__file__).parent.parent/'docs'
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
srv=http.server.ThreadingHTTPServer(('127.0.0.1',8767),functools.partial(H,directory=str(D))); threading.Thread(target=srv.serve_forever,daemon=True).start()
async def render(pages,out):
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox']); pg=await b.new_page()
        pg.on('console',lambda m:print('console',m.type,m.text) if m.type=='error' else None); pg.on('pageerror',lambda e:print('pageerror',e))
        await pg.goto('http://127.0.0.1:8767/print.html',wait_until='load',timeout=300000); await pg.evaluate('document.fonts.ready')
        await pg.evaluate("(P)=>document.querySelectorAll('[data-p]').forEach(e=>e.textContent=P[e.dataset.p]??'000')",pages)
        await pg.pdf(path=out,prefer_css_page_size=True,print_background=True,outline=True,tagged=True); await b.close()
def dests(f):
    d=fitz.open(f); r={}
    for n,v in d.resolve_names().items(): r[n.lstrip('/')]=v['page']+1
    return r,d.page_count,d.get_toc()
tmp='/tmp/book0.pdf'; asyncio.run(render({},tmp)); P,n,_=dests(tmp); print('pass 1',n,len(P))
out=str(D/'optimization-from-zero.pdf'); asyncio.run(render({k:str(v) for k,v in P.items()},out)); P2,n2,toc=dests(out)
print('pass 2',n2,'same pages',P==P2,'outline',len(toc),toc[:4],'MB',round(Path(out).stat().st_size/1e6,1))
