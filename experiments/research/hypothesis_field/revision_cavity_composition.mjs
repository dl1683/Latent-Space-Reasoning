// Public development diagnostic; parser/eliminator inherited from revision_cavity_probe.mjs at cc707f71c7c917125ae06a8b87745111778dab3e
import fs from 'node:fs';
import crypto from 'node:crypto';
function experiment(txt) {
 const card={};
 for(const m of txt.matchAll(/variable\s+"([^"]+)"\s*\{[^]*?type\s+discrete\s*\[(\d+)\]/g))card[m[1]]=+m[2];
 const size=vs=>vs.reduce((p,v)=>p*card[v],1), factors=[];let cptError=0;
 for(const m of txt.matchAll(/probability\s*\(([^)]+)\)\s*\{[^]*?table\s+([^;]+);/g)){
  const vs=[...m[1].matchAll(/"([^"]+)"/g)].map(x=>x[1]),a=m[2].trim().split(/\s+/).map(Number),n=size(vs.slice(1));
  if(a.length!==size(vs)||a.some(x=>!Number.isFinite(x)||x<0))throw Error("CPT");
  for(let i=0;i<n;i++){let s=0;for(let j=0;j<card[vs[0]];j++)s+=a[j*n+i];cptError=Math.max(cptError,Math.abs(s-1));if(Math.abs(s-1)>1.1e-6)throw Error("normalization");for(let j=0;j<card[vs[0]];j++)a[j*n+i]/=s;}
  factors.push({vs,a});
 }
 if(factors.length!==37||Object.keys(card).length!==37)throw Error("network");
 function dec(i,vs){const a=[];for(let k=vs.length-1;k>=0;k--){a[k]=i%card[vs[k]];i=Math.floor(i/card[vs[k]])}return a}
 function enc(a,vs){return a.reduce((p,x,k)=>p*card[vs[k]]+x,0)}
 function mul(f,keep){const v=[...new Set(f.flatMap(x=>x.vs))],maps=f.map(x=>x.vs.map(y=>v.indexOf(y))),km=keep.map(x=>v.indexOf(x)),a=new Float64Array(size(keep));if(km.some(k=>k<0))throw Error("absent keep");for(let i=0;i<size(v);i++){const x=dec(i,v);let w=1;for(let j=0;j<f.length;j++)w*=f[j].a[enc(maps[j].map(k=>x[k]),f[j].vs)];a[enc(km.map(k=>x[k]),keep)]+=w}return {vs:keep,a}}
 function marginal(input,keep,rev=false){let f=input.slice(),el=Object.keys(card).filter(x=>!keep.includes(x)),peak=0;while(el.length){const scope=v=>[...new Set(f.filter(x=>x.vs.includes(v)).flatMap(x=>x.vs))];el.sort((a,b)=>size(scope(a))-size(scope(b))||(rev?b.localeCompare(a):a.localeCompare(b)));const v=el.shift(),inc=f.filter(x=>x.vs.includes(v)),vs=scope(v);if(!inc.length)continue;peak=Math.max(peak,size(vs));f=f.filter(x=>!x.vs.includes(v));f.push(mul(inc,vs.filter(x=>x!==v)));}return {a:mul(f,keep).a,peak}}

 const panels=[["StrokeVolume","BP",["PCWP","History"]],["VentLung","ExpCO2",["SaO2","Press"]],["Catechol","HRBP",["BP","History"]],["Intubation","BP",["Press","HRBP"]],["LVFailure","CO",["PCWP","History"]],["Shunt","ArtCO2",["Press","HRSat"]]];
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.sqrt(dot(a,a));
 const maxabs=a=>a.reduce((s,x)=>Math.max(s,Math.abs(x)),0);
 const diff=(a,b)=>Array.from(a,(x,i)=>x-b[i]),sum=a=>a.reduce((s,x)=>s+x,0);
 function residual(a,Q){let r=Array.from(a);for(let pass=0;pass<2;pass++)for(const q of Q){let c=dot(r,q);r=r.map((x,i)=>x-c*q[i]);}return r}
 function orth(rows){const Q=[],scale=Math.max(...rows.map(norm));for(const row of rows){const v=residual(row,Q),n=norm(v);if(n>scale*1e-11&&n>0)Q.push(v.map(x=>x/n));}return Q}
 const result=[];
 for(const [name,target,C] of panels){
  const old=factors.find(f=>f.vs[0]===name),F=old.vs,n=size(F.slice(1)),m=card[name],nt=card[target],nr=size(C)*nt;
  const rest=factors.filter(f=>f!==old);
  for(const v of F)if(!rest.some(f=>f.vs.includes(v)))rest.push({vs:[v],a:Array(card[v]).fill(1)});
  const keep=[...F,...C,target];
  function tangent(H){return Array.from({length:nr},(_,j)=>Array.from({length:(m-1)*n},(_,i)=>H[i*nr+j]-H[((m-1)*n+i%n)*nr+j]));}
  function contract(H,w){return Array.from({length:nr},(_,j)=>w.reduce((s,x,i)=>s+x*H[i*nr+j],0))}
  const H=marginal(rest,keep).a,rows=tangent(H),Q=orth(rows),partners=[...new Set([...F.slice(1),C[0]])];
  const report={name,target,contexts:C,tangentDimension:(m-1)*n,baseRank:Q.length,partners,alternatives:0,activated:0,maxJointError:0,maxDirectError:0,maxTV:0,witness:null};
  if(Q.length===(m-1)*n){result.push(report);continue}
  const stacked=rows.slice();
  for(const partner of partners){
   const B=factors.find(f=>f.vs[0]===partner),pn=size(B.vs.slice(1));
   for(let state=0;state<card[partner];state++){
    const wB=B.a.map((_,i)=>Math.floor(i/pn)===state?1:0),changed=rest.map(f=>f===B?{vs:B.vs,a:wB}:f);
    const G=marginal(changed,keep).a,alt=tangent(G);stacked.push(...alt);report.alternatives++;
    let d=null,best=0;for(const row of alt){const r=residual(row,Q),v=norm(r);if(v>best){best=v;d=r}}
    if(!(best>1e-10))continue;
    const full=[...d,...Array.from({length:n},(_,p)=>-Array.from({length:m-1},(_,j)=>d[j*n+p]).reduce((a,b)=>a+b,0))];
    const scale=.95/m/maxabs(full),u=full.map(x=>1/m+scale*x),v=full.map(x=>1/m-scale*x);
    for(const w of [u,v])for(let p=0;p<n;p++){let mass=0;for(let j=0;j<m;j++){const a=w[j*n+p];if(a<0||a>1)throw Error("invalid CPT");mass+=a}if(Math.abs(mass-1)>1e-12)throw Error("unnormalized CPT")}
    const a=contract(H,u),b=contract(H,v),c=contract(G,u),e=contract(G,v);
    const base=maxabs(diff(a,b));if(base>1e-9)throw Error("not a base collision");
    const direct=(other,w)=>marginal([...other,{vs:F,a:w}],[...C,target],true).a;
    const err=Math.max(maxabs(diff(a,direct(rest,u))),maxabs(diff(b,direct(rest,v))),maxabs(diff(c,direct(changed,u))),maxabs(diff(e,direct(changed,v))));
    if(err>1e-9)throw Error("direct mismatch");report.maxDirectError=Math.max(report.maxDirectError,err);report.maxJointError=Math.max(report.maxJointError,base);
    let maxTV=0,context=-1,contextMass=null;
    for(let j=0;j<nr;j+=nt){const x=c.slice(j,j+nt),y=e.slice(j,j+nt),p=sum(x),q=sum(y);if(p<1e-12||q<1e-12)continue;let tv=.5*x.reduce((s,z,i)=>s+Math.abs(z/p-y[i]/q),0);if(tv>maxTV){maxTV=tv;context=j/nt;contextMass=[p,q]}}
    if(maxTV>=.05)report.activated++;
    if(maxTV>report.maxTV){report.maxTV=maxTV;report.witness={partner,state,context,contextMass,baseJointMaxDifference:base,afterJointMaxDifference:maxabs(diff(c,e)),cptMaxDifference:maxabs(diff(u,v)),maxTV}}
   }
  }
  report.stackedTangentRank=orth(stacked).length;
  result.push(report);
 }
 return {networkFactors:factors.length,originalCptMaxNormalizationError:cptError,panels:result,scope:"Author-designed CPT replacements; supplied scopes; development witness search, not held evaluation. Ranks numerical at relative 1e-11."};
}

const bytes=fs.readFileSync(process.argv[2]);
const sha=crypto.createHash('sha1').update('blob '+bytes.length+'\0').update(bytes).digest('hex');
if(sha!=='9de2e610c615acbc389d50744317669ce5ce95b4')throw Error('unexpected BIF Git blob');
console.log(JSON.stringify(experiment(bytes.toString('utf8')),null,2));
