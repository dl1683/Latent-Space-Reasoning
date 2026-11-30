// node revision_cavity_probe.mjs Gold_Alarm.bif
// External input Git blob 9de2e610c615acbc389d50744317669ce5ce95b4, sarisht/Medical.
import fs from 'node:fs';
function experiment(txt, includeCavities = false) {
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
 // The six panels and counterfactual rules are specified before measuring their outcomes.
 const panels=[
 ["StrokeVolume","BP",["PCWP","History"]],
 ["VentLung","ExpCO2",["SaO2","Press"]],
 ["Catechol","HRBP",["BP","History"]],
 ["Intubation","BP",["Press","HRBP"]],
 ["LVFailure","CO",["PCWP","History"]],
 ["Shunt","ArtCO2",["Press","HRSat"]]
 ];
 const results=[];let maxerr=0,total=0,globalFalseNeg=0,globalFalsePos=0,restoreWrong=0,restoreConditional=0,maxRestoreTV=0,globalBad=[];
 const sum=a=>a.reduce((s,x)=>s+x,0);
 const dist=(a,b)=>{const p=sum(a),q=sum(b);if(!(p>0&&q>0))throw Error("zero conditional");return .5*a.reduce((s,x,i)=>s+Math.abs(x/p-b[i]/q),0)};
 const maxdiff=(a,b)=>a.reduce((m,x,i)=>Math.max(m,Math.abs(x-b[i])),0);
 for(const [name,target,C] of panels){
  const old=factors.find(f=>f.vs[0]===name),F=old.vs,nf=size(F),nt=card[target],nc=size(C),pcols=size(F.slice(1));
  if(new Set([...F,...C,target]).size!==F.length+C.length+1)throw Error("overlap");
  const rest=factors.filter(f=>f!==old);
  // Every removed-factor variable must still be represented, even if isolated.
  for(const v of F)if(!rest.some(f=>f.vs.includes(v)))rest.push({vs:[v],a:Array(card[v]).fill(1)});
  const {a:H,peak}=marginal(rest,[...F,...C,target]);
  const independent=marginal(rest,[...F,...C,target],true).a;
  if(maxdiff(H,independent)>1e-9)throw Error("cavity cross order");
  function contract(w){const a=new Float64Array(nc*nt);for(let i=0;i<nf;i++)for(let j=0;j<nc*nt;j++)a[j]+=H[i*nc*nt+j]*w[i];return a}
  function uncond(x){const a=new Float64Array(nt);for(let i=0;i<nc;i++)for(let t=0;t<nt;t++)a[t]+=x[i*nt+t];return a}
  function cond(x,i){return x.slice(i*nt,(i+1)*nt)}
  const original=contract(old.a);
  const hard=old.a.map((x,i)=>i<pcols?1:0);
  const soft=old.a.map((x,i)=>.8*x+.2*hard[i]);
  const alt=old.a.map((x,i)=>old.a[((Math.floor(i/pcols)+1)%card[name])*pcols+(i%pcols)]);
  const variants=[["original",old.a],["20pct_toward_state0",soft],["cyclic_child_states",alt],["hard_state0",hard]];
  let rows=[],contextMinMass=1;
  for(const [label,w] of variants){
   const got=contract(w),direct=marginal([...rest,{vs:F,a:w}],[...C,target],true).a;
   const err=maxdiff(got,direct);maxerr=Math.max(maxerr,err);
   if(err>1e-9||Math.abs(sum(got)-1)>1e-9)throw Error("direct verification");
   if(label==="original")continue;
   const u=dist(uncond(got),uncond(original)),tv=[];
   for(let c=0;c<nc;c++){
    const before=cond(original,c),after=cond(got,c);
    contextMinMass=Math.min(contextMinMass,sum(before),sum(after));
    if(sum(before)<=0||sum(after)<=0)throw Error("context support");
    const v=dist(before,after);tv.push(v);total++;
    if(u<.05&&v>=.05){globalFalseNeg++;globalBad.push([name,target,label,c,u,v])}
    if(u>=.05&&v<.05)globalFalsePos++;
   }
   rows.push({label,globalTV:u,minContextTV:Math.min(...tv),maxContextTV:Math.max(...tv),contexts:tv.length,contextTVGe05:tv.filter(x=>x>=.05).length});
  }
  // Starting from the hard source version, multiplying its joint by old/hard on
  // supported cells cannot recover cells that hard made impossible. This is
  // the result of that specific incomplete reweighting algorithm, not a bound
  // on every posterior-only learner with a prior or source fallback.
  const supportOnly=contract(old.a.map((x,i)=>hard[i]>0?x:0));
  const rv=[];
  for(let c=0;c<nc;c++){let v=dist(cond(original,c),cond(supportOnly,c));rv.push(v);restoreConditional++;if(v>=.05)restoreWrong++;maxRestoreTV=Math.max(maxRestoreTV,v)}
  results.push({name,target,C,factorCells:nf,cavityCells:H.length,contexts:nc,peak,
   ...(includeCavities?{editResponseAudit:{childStates:card[name],parentConfigs:pcols,targetStates:nt,
    cavity:Array.from(H),factorVariants:[old.a,soft,alt,hard]}}:{}),
   cavityVsCrossOrder:maxdiff(H,independent),minContextMass:contextMinMass,edits:rows,
   restoreSupportOnlyGlobalTV:dist(uncond(original),uncond(supportOnly)),restoreSupportOnlyMinTV:Math.min(...rv),
   restoreSupportOnlyMaxTV:Math.max(...rv),restoreSupportOnlyGe05:rv.filter(x=>x>=.05).length});
 }
 return {cptError,panels:results,maxDirectAbsError:maxerr,contextEditPairs:total,globalFalseNeg,globalFalsePos,restoreConditional,restoreWrong,maxRestoreTV,globalBad:globalBad.sort((a,b)=>b[5]-a[5]).slice(0,10)};
}
const args=process.argv.slice(2),includeCavities=args.includes('--include-cavities');
const input=args.find(arg=>arg!=='--include-cavities');
if(!input)throw Error('expected Gold_Alarm.bif path');
console.log(JSON.stringify(experiment(fs.readFileSync(input, 'utf8'),includeCavities),null,2));
