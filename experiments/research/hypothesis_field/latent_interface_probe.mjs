// node latent_interface_probe.mjs Gold_Alarm.bif
// External input Git blob 9de2e610c615acbc389d50744317669ce5ce95b4, sarisht/Medical.
import fs from 'node:fs';
const run=function run(txt){
 const card={};for(const m of txt.matchAll(/variable\s+"([^"]+)"\s*\{[^]*?type\s+discrete\s*\[(\d+)\]/g))card[m[1]]=+m[2];const size=vs=>vs.reduce((p,v)=>p*card[v],1),fs=[];let cptError=0;
 for(const m of txt.matchAll(/probability\s*\(([^)]+)\)\s*\{[^]*?table\s+([^;]+);/g)){const vs=[...m[1].matchAll(/"([^"]+)"/g)].map(x=>x[1]),a=m[2].trim().split(/\s+/).map(Number),n=size(vs.slice(1));if(a.length!==size(vs)||a.some(x=>!Number.isFinite(x)||x<0))throw Error("CPT");for(let i=0;i<n;i++){let s=0;for(let j=0;j<card[vs[0]];j++)s+=a[j*n+i];cptError=Math.max(cptError,Math.abs(s-1));if(Math.abs(s-1)>1.1e-6)throw Error("normalization");for(let j=0;j<card[vs[0]];j++)a[j*n+i]/=s;}fs.push({vs,a});}
 if(fs.length!==37||Object.keys(card).length!==37)throw Error("network");
 function dec(i,vs){const a=[];for(let k=vs.length-1;k>=0;k--){a[k]=i%card[vs[k]];i=Math.floor(i/card[vs[k]])}return a}
 function enc(a,vs){return a.reduce((p,x,k)=>p*card[vs[k]]+x,0)}
 function mul(f,keep){const v=[...new Set(f.flatMap(x=>x.vs))],maps=f.map(x=>x.vs.map(y=>v.indexOf(y))),km=keep.map(x=>v.indexOf(x)),a=new Float64Array(size(keep));for(let i=0;i<size(v);i++){const x=dec(i,v);let w=1;for(let j=0;j<f.length;j++)w*=f[j].a[enc(maps[j].map(k=>x[k]),f[j].vs)];a[enc(km.map(k=>x[k]),keep)]+=w}return {vs:keep,a}}
 function marginal(keep,rev=false){let f=fs.slice(),el=Object.keys(card).filter(x=>!keep.includes(x)),peak=0;while(el.length){const scope=v=>[...new Set(f.filter(x=>x.vs.includes(v)).flatMap(x=>x.vs))];el.sort((a,b)=>size(scope(a))-size(scope(b))||(rev?b.localeCompare(a):a.localeCompare(b)));const v=el.shift(),inc=f.filter(x=>x.vs.includes(v)),vs=scope(v);peak=Math.max(peak,size(vs));f=f.filter(x=>!x.vs.includes(v));f.push(mul(inc,vs.filter(x=>x!==v)));}return {a:mul(f,keep).a,peak}}
 const panels=[
 ["cardiovascular",["PCWP","CVP","History"],["BP","CO","HRBP"],["LVFailure","Hypovolemia"]],
 ["ventilation",["Press","MinVol","ExpCO2"],["SaO2","PAP","FiO2"],["Intubation","Disconnect"]],
 ["cross_system",["PCWP","HRBP","Press"],["HREKG","SaO2","ExpCO2"],["LVFailure","Intubation"]]];
 function rng(seed){let x=seed;return n=>{x=(Math.imul(1664525,x)+1013904223)>>>0;return Math.floor(x/4294967296*n)}}
 const results=[];
 for(const [name,A,B,T] of panels){
  const nr=size(A),nb=size(B),nt=size(T),nc=nb*nt,{a:M,peak}=marginal([...A,...B,...T]),check=marginal([...A,...B,...T],true).a;
  const diff=M.reduce((p,x,i)=>Math.max(p,Math.abs(x-check[i])),0);
  if(Math.abs(M.reduce((a,b)=>a+b,0)-1)>1e-9||diff>1e-10||M.some(x=>x<0))throw Error("joint check");
  const row=new Float64Array(nr),col=new Float64Array(nc);for(let i=0;i<nr;i++)for(let j=0;j<nc;j++){row[i]+=M[i*nc+j];col[j]+=M[i*nc+j]}
  function score(P,seen){const out={neg:P.reduce((n,x)=>n+(x<-1e-12?1:0),0)};for(const [label,ar,br] of [["full",3,3],["withdraw1",2,3],["withdraw2",2,2]]){
    const na=size(A.slice(0,ar)),nB=size(B.slice(0,br)),n=na*nB,g=new Float64Array(n*nt),h=new Float64Array(n*nt),obs=new Uint32Array(n);
    for(let i=0;i<nr;i++)for(let j=0;j<nb;j++){const w=Math.floor(i/size(A.slice(ar)))*nB+Math.floor(j/size(B.slice(br)));for(let t=0;t<nt;t++){const k=i*nc+j*nt+t;g[w*nt+t]+=M[k];h[w*nt+t]+=P[k];obs[w]+=seen?.[k]??0}}
    let total=0,good=0,invalid=0,unseen=0,unseenGood=0,weighted=0,mass=0;const errs=[];
    for(let i=0;i<n;i++){const G=g.slice(i*nt,(i+1)*nt),H=h.slice(i*nt,(i+1)*nt),gs=G.reduce((a,b)=>a+b,0),hs=H.reduce((a,b)=>a+b,0);if(gs<=0)continue;total++;mass+=gs;if(!obs[i])unseen++;if(hs<=0||H.some(x=>x<-1e-12)){invalid++;weighted+=gs;continue}const tv=.5*G.reduce((p,x,k)=>p+Math.abs(x/gs-H[k]/hs),0);errs.push(tv);weighted+=gs*tv;if(tv<=.05){good++;if(!obs[i])unseenGood++}}
    errs.sort((a,b)=>a-b);out[label]={total,good,invalid,unseen,unseenGood,weightedTVWithInvalidAs1:weighted/mass,p95Valid:errs[Math.min(errs.length-1,Math.floor(errs.length*.95))]??null,maxValid:errs.at(-1)??null};
   }return out;}
  const ind=Float64Array.from(M,(_,k)=>row[Math.floor(k/nc)]*col[k%nc]);
  function train(scale,adaptive,seed){
   const rand=rng(seed),seen=new Uint8Array(M.length),P=new Float64Array(M.length),history=[],usedR=new Set(),usedC=new Set(),pivots=[];let stop="rank cap";
   const w=(i,j)=>scale==="raw"?1:scale==="sqrt"?Math.sqrt(row[i]*col[j]):row[i]*col[j];
   const get=(i,j)=>{seen[i*nc+j]=1;return M[i*nc+j]/w(i,j)},res=(i,j)=>get(i,j)-P[i*nc+j];
   for(let rank=1;rank<=8;rank++){
    const choices=[];for(let k=0;k<32;k++){const i=rand(nr),j=rand(nc);if(!usedR.has(i)&&!usedC.has(j))choices.push({i,j,e:res(i,j)})}
    const best=choices.reduce((a,b)=>Math.abs(b.e)>Math.abs(a?.e??0)?b:a,null);
    if(!best||Math.abs(best.e)<1e-11){stop="no stable sampled pivot";break}
    const pivot=adaptive?best:choices.find(p=>Math.abs(p.e)>=Math.max(1e-11,Math.abs(best.e)*.01));
    const {i,j,e}=pivot;const u=Float64Array.from({length:nr},(_,k)=>res(k,j)),v=Float64Array.from({length:nc},(_,k)=>res(i,k)/e);
    const next=Float64Array.from(P,(x,k)=>x+u[Math.floor(k/nc)]*v[k%nc]);let err=0;for(const [a,b] of [...pivots,[i,j]]){for(let l=0;l<nc;l++){const g=get(a,l);err=Math.max(err,Math.abs(next[a*nc+l]-g)/Math.max(1,Math.abs(g)))}for(let k=0;k<nr;k++){const g=get(k,b);err=Math.max(err,Math.abs(next[k*nc+b]-g)/Math.max(1,Math.abs(g)))}}
    if(!Number.isFinite(err)||err>1e-7){stop="unstable interpolation";break}
    P.set(next);usedR.add(i);usedC.add(j);pivots.push([i,j]);const Q=Float64Array.from(P,(x,k)=>x*w(Math.floor(k/nc),k%nc));history.push({rank,queried:seen.reduce((a,b)=>a+b,0),retained:rank*(nr+nc)+(scale==="raw"?0:nr+nc),interpolationError:err,score:score(Q,seen)});
   }
   return {stop,history,finalQueries:seen.reduce((a,b)=>a+b,0)};
  }
  const methods={};for(const s of ["raw","sqrt","ratio"])for(const a of [true,false])methods[s+(a?"_adaptive":"_random")]=[11,29,47].map(k=>train(s,a,k));
  results.push({name,A,B,T,shape:[nr,nc],peak,diff,marginalQueries:nr+nc,independent:score(ind,null),methods});
 }
 return {cptError,results};
};
console.log(JSON.stringify(run(fs.readFileSync(process.argv[2],'utf8')),null,2));
