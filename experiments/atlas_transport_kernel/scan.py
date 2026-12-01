import ast, re, pathlib, importlib.util, collections

def capture(pkg):
    root=pathlib.Path(importlib.util.find_spec(pkg).origin).parent
    docs={}; refs={}; candidates=collections.defaultdict(list)
    for p in sorted(root.rglob('*.py')):
        rel=p.relative_to(root)
        if any(x in ('test','tests','__pycache__','benchmarks','_build_utils') for x in rel.parts):continue
        try: tr=ast.parse(p.read_text())
        except (OSError,SyntaxError,UnicodeError):continue
        for n in tr.body:
            if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) or n.name.startswith('_'):continue
            doc=ast.get_docstring(n) or ''
            if len(doc.split())<20:continue
            # extract author-written numpy docstring See Also, do not include in input
            lines=doc.splitlines(); start=None; end=len(lines)
            for i in range(len(lines)-1):
                if lines[i].strip().lower()=='see also' and re.fullmatch(r'-{3,}',lines[i+1].strip()):start=i;break
            if start is not None:
                for i in range(start+2,len(lines)-1):
                    if lines[i].strip() and re.fullmatch(r'-{3,}',lines[i+1].strip()):end=i;break
            ds='\n'.join(lines[:start]+lines[end:]) if start is not None else doc
            key='.'.join([pkg,*rel.with_suffix('').parts,n.name]); docs[key]=ds; candidates[n.name].append(key)
            labels=[]
            if start is not None:
                for line in lines[start+2:end]:
                    if line and not line[0].isspace():
                        first=line.split(':')[0].strip()
                        for ref in first.split(','):
                            ref=ref.strip().strip('`').strip('~'); name=ref.rsplit('.',1)[-1]
                            if re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]*',name):labels.append(name)
            refs[key]=labels
    # unambiguously resolve short names in captured corpus
    gold={k:sorted({candidates[n][0] for n in ns if len(candidates[n])==1 and candidates[n][0]!=k}) for k,ns in refs.items()}
    return docs,{k:v for k,v in gold.items() if v}
if __name__=='__main__':
 for p in ['networkx','scipy','sklearn']:
    d,g=capture(p);print(p,len(d),len(g),sum(map(len,g.values())))
