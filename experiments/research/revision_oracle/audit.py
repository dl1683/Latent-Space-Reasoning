"""Development only: run published GB9c witnesses and negative controls across pinned runtimes."""
import json, subprocess, tempfile, pathlib, regex, sys
POS=['0915 094D 0924','0915 094D 094D 0924','0915 094D 200D 0924','0915 093C 200D 094D 0924','0915 093C 094D 200D 0924','0915 094D 0924 094D 092F']
NEG=['0915 0924','0915 094D 0061','0061 094D 0924','003F 094D 0924']
# Old/new default profiles, not a claim about language tailorings. For the positive
# examples, 15.0 has a break before each subsequent consonant; 15.1 GB9c suppresses it.
old=['1011','10011','10011','100011','100011','101011','111','1011','1011','1011']
new=['1001','10001','10001','100001','100001','100001','111','1011','1011','1011']
strings=[''.join(chr(int(c,16)) for c in row.split()) for row in POS+NEG]
JAVA=r'''
import java.io.*; import java.text.*; import java.util.*; import java.util.regex.*;
class Probe {public static void main(String[] a)throws Exception{var r=new BufferedReader(new InputStreamReader(System.in));String s;while((s=r.readLine())!=null){var sb=new StringBuilder();for(String h:s.split(" "))sb.appendCodePoint(Integer.parseInt(h,16));String t=sb.toString();var b=BreakIterator.getCharacterInstance(Locale.ROOT);b.setText(t);Set<Integer> bs=new HashSet<>();for(int i=b.first();i!=BreakIterator.DONE;i=b.next())bs.add(i);var m=Pattern.compile("\\X").matcher(t);Set<Integer> ps=new HashSet<>();ps.add(0);while(m.find())ps.add(m.end());for(Set<Integer> p:List.of(bs,ps)){StringBuilder o=new StringBuilder("1");for(int i=0;i<t.length();){i+=Character.charCount(t.codePointAt(i));o.append(p.contains(i)?"1":"0");}System.out.print(o+" ");}System.out.println();}}}
'''
NODE=r'''const fs=require('fs');const r=JSON.parse(fs.readFileSync(0,'utf8'));const s=new Intl.Segmenter('en',{granularity:'grapheme'});console.log(JSON.stringify(r.map(t=>{const b=new Set([...s.segment(t)].map(x=>x.index));b.add(t.length);let i=0;return '1'+[...t].map(c=>{i+=c.length;return b.has(i)?'1':'0'}).join('')})));'''
def py_mask(t):
    b={0}|{m.end() for m in regex.finditer(r'\X',t)}
    return ''.join('1' if i in b else '0' for i in range(len(t)+1))
with tempfile.TemporaryDirectory() as d:
    p=pathlib.Path(d)/'Probe.java';p.write_text(JAVA)
    rows=[s.split() for s in subprocess.check_output(['java',str(p)],input='\n'.join(POS+NEG)+'\n',text=True).splitlines()]
node=json.loads(subprocess.check_output(['node','-e',NODE],input=json.dumps(strings),text=True))
methods={'java_breakiterator':[x[0] for x in rows],'java_regex':[x[1] for x in rows],'node_icu':node,'python_regex':[py_mask(t) for t in strings]}
assert all(len(a)==len(strings) for a in methods.values())
print('python',sys.version,'regex',regex.__version__)
print('node',subprocess.check_output(['node','-p','JSON.stringify(process.versions)'],text=True).strip())
print('java',subprocess.check_output(['java','-version'],stderr=subprocess.STDOUT,text=True).strip())
for i,k in enumerate(POS+NEG):print(k,old[i],new[i],*[a[i] for a in methods.values()])
for k,a in methods.items():print(k,'old',sum(x==y for x,y in zip(a,old)),'new',sum(x==y for x,y in zip(a,new)))
