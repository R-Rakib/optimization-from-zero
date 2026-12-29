"""Put code into an easy-to-read shape (only cells that are dense)."""
import re,glob,black,sys
mode=black.Mode(line_length=78,string_normalization=False,target_versions={black.TargetVersion.PY312})
def g(m):
    head,code=m.group(1),m.group(2); L=code.split('\n')
    dense=any(len(l)>78 for l in L) or any(';' in re.sub(r'"[^"]*"|\'[^\']*\'|#.*','',l) for l in L) or any(re.match(r'\s*(for|if|while|with|elif|else|try|except|def|class)\b.*:\s+[^#\s]',l) for l in L)
    if not dense: return m.group(0)
    return '```python'+head+'\n'+re.sub(r'\n{3,}','\n\n',black.format_str(code,mode=mode)).rstrip('\n')+'\n```'
def fmt(s): return re.sub(r'```python([^\n]*)\n(.*?)\n```',g,s,flags=re.S)
