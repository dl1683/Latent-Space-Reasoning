// D2 design probe only; public development sets, not the registered evaluation.
import {readFileSync} from "node:fs";
function probe(records){
 const beta=.55,alpha=.45;
 const stop=new Set("the a an of and to in on for with by is are was were be been this that from as at or it its his her their he she they what who which where when how did does do had has have also not but than into".split(" "));
 const words=s=>String(s).normalize("NFKD").toLowerCase().match(/[a-z0-9]+/g)||[];
 const tokens=s=>words(s).filter(w=>!stop.has(w));
 const cmp=(a,b)=>a<b?-1:a>b?1:0;
 const key=(title,sentences)=>JSON.stringify([title,sentences]);
 const count=xs=>{const m=new Map();for(const x of xs)m.set(x,(m.get(x)||0)+1);return m;};
 const corpus=new Map();
 for(const r of records)for(const [title,sentences] of r.context)corpus.set(key(title,sentences),{title,sentences});
 const docs=[...corpus].sort((a,b)=>cmp(a[0],b[0])).map(([k,d])=>({...d,key:k}));
 const N=docs.length,ids=new Map(docs.map((d,i)=>[d.key,i]));
 const bags=docs.map(d=>count([...tokens(d.title),...tokens(d.title),...tokens(d.sentences.join(" "))]));
 const df=new Map();for(const b of bags)for(const w of b.keys())df.set(w,(df.get(w)||0)+1);
 const vocab=[...df.keys()].sort(cmp),ix=new Map(vocab.map((w,i)=>[w,i]));
 const idf=vocab.map(w=>Math.log(1+(N-df.get(w)+.5)/(df.get(w)+.5)));
 const sparse=m=>{const a=[...m].filter(([w])=>ix.has(w)).map(([w,c])=>[ix.get(w),(1+Math.log(c))*idf[ix.get(w)]]).sort((a,b)=>a[0]-b[0]);const z=Math.sqrt(a.reduce((s,p)=>s+p[1]**2,0));return a.map(([i,x])=>[i,z?x/z:0]);};
 const X=bags.map(sparse),d=vocab.length;
 const zeros=n=>new Float64Array(n),dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;},norm=a=>Math.sqrt(dot(a,a));
 const sdot=(a,b)=>{let i=0,j=0,s=0;while(i<a.length&&j<b.length){if(a[i][0]===b[j][0])s+=a[i++][1]*b[j++][1];else if(a[i][0]<b[j][0])i++;else j++;}return s;};
 const G=X.map(x=>Float64Array.from(X,y=>sdot(x,y)));
 const phrase=s=>" "+words(s).join(" ")+" ",bodies=docs.map(d=>phrase(d.sentences.join(" ")));
 const aliases=docs.map(d=>{const a=phrase(d.title.replace(/\s*\([^)]*\)\s*$/,""));return a.trim().length>=3&&!stop.has(a.trim())?a:null;});
 const exp=Array.from({length:N},()=>new Set());for(let i=0;i<N;i++)for(let j=0;j<N;j++)if(i!==j&&aliases[j]&&bodies[i].includes(aliases[j]))exp[i].add(j);
 const P=Array.from({length:N},(_,i)=>{
  const e=new Map();for(const j of exp[i])e.set(j,3);
  for(let j=0;j<N;j++)if(exp[j].has(i))e.set(j,(e.get(j)||0)+1.5);
  for(const [j,s] of Array.from({length:N},(_,j)=>[j,j===i?0:G[i][j]]).sort((a,b)=>b[1]-a[1]||a[0]-b[0]).slice(0,6))if(s>=.12)e.set(j,(e.get(j)||0)+s);
  let z=[...e.values()].reduce((a,b)=>a+b,0);if(!z){e.set(i,1);z=1;}return [...e].map(([j,x])=>[j,x/z]);
 });
 if(P.some(r=>Math.abs(r.reduce((s,p)=>s+p[1],0)-1)>1e-10))throw Error("invalid stochastic graph");
 const apply=v=>{const y=zeros(N);for(let i=0;i<N;i++)for(const [j,w] of P[i])y[j]+=w*v[i];return y;};
 const transpose=M=>Array.from({length:M[0].length},(_,i)=>Float64Array.from(M,r=>r[i]));
 const applyMat=M=>transpose(transpose(M).map(apply));
 const push=M=>transpose(applyMat(transpose(applyMat(M))));
 const G1=push(G),G2=push(G1);
 const K=G.map((r,i)=>Float64Array.from(r,(x,j)=>x+alpha**2*G1[i][j]+alpha**4*G2[i][j]));
 const mv=(M,x)=>Float64Array.from(M,r=>dot(r,x)),mix=(x,y)=>Float64Array.from(x,(v,i)=>beta*v+alpha*y[i]);
 function basis(C,k,seed){
  const Q=[];let state=seed>>>0;
  const rng=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296-.5;};
  function orth(v){for(let t=0;t<2;t++)for(const u of Q){const a=dot(v,u);for(let i=0;i<N;i++)v[i]-=a*u[i];}const z=norm(v);if(z<1e-10)return null;for(let i=0;i<N;i++)v[i]/=z;return v;}
  for(let c=0;c<k;c++){let v=orth(Float64Array.from({length:N},rng));if(C)for(let i=0;i<8&&v;i++){const n=orth(mv(C,v));if(!n)break;v=n;}
   if(!v)for(let i=0;i<N&&!v;i++){const t=zeros(N);t[i]=1;v=orth(t);}if(!v)throw Error("basis failed");Q.push(v);}
  let err=0;for(let i=0;i<k;i++)for(let j=0;j<=i;j++)err=Math.max(err,Math.abs(dot(Q[i],Q[j])-Number(i===j)));if(err>1e-8)throw Error("orthogonality");
  return Q;
 }
 function world(Q){
  const k=Q.length,U=transpose(Q),AQ=Q.map(apply),T=Q.map(u=>Float64Array.from(AQ,v=>dot(u,v)));
  const E=Array.from({length:d},()=>zeros(k));
  for(let i=0;i<N;i++)for(const [j,w] of X[i])for(let c=0;c<k;c++)E[j][c]+=w*U[i][c];
  return {rank:k,U,T,E};
 }
 function zquery(w,q){const z=zeros(w.rank);for(const [i,x] of q)for(let j=0;j<w.rank;j++)z[j]+=x*w.E[i][j];return z;}
 function latent(w,q,steps){const z0=zquery(w,q);let z=z0;for(let i=0;i<steps;i++)z=mix(z0,mv(w.T,z));return mv(w.U,z);}
 function exact(q,steps){const x=Float64Array.from(X,r=>sdot(r,q));let z=x;for(let i=0;i<steps;i++)z=mix(x,apply(z));return z;}
 // The only corpus-dependent fit above sees document data, never questions or labels.
 const ranks=[...new Set([16,32,64].filter(k=>k<N))];
 const qb=basis(K,Math.max(...ranks),1729),pb=basis(G,Math.max(...ranks),1729);
 const worlds=[];
 for(const k of ranks){worlds.push({name:"krylov",w:world(qb.slice(0,k))},{name:"pca",w:world(pb.slice(0,k))});for(const seed of [19,73,211])worlds.push({name:"random_"+seed,w:world(basis(null,k,seed))});}
 const full=world(basis(null,N,73)); 
 const cases=[],excluded=[];
 for(const r of records){const gold=new Set(),bad=[];for(const [title] of r.supporting_facts){const matches=new Set(r.context.filter(x=>x[0]===title).map(x=>ids.get(key(...x))));if(matches.size!==1||matches.has(undefined))bad.push(title);else gold.add([...matches][0]);}if(bad.length||!gold.size){excluded.push({id:r._id??r.query_id,titles:[...new Set(bad)]});continue;}
  const q=sparse(count(tokens(r.question))),qwords=new Set(tokens(r.question)),silent=new Set([...gold].filter(i=>![...qwords].some(w=>bags[i].has(w))));
  cases.push({id:r._id??r.query_id,q,gold,silent});
 }
 const order=s=>Array.from({length:N},(_,i)=>i).sort((a,b)=>s[b]-s[a]||a-b);
 const evaluate=(score,steps)=>{
  let complete4=0,complete8=0,hits8=0,total=0,zeroHits=0,zeroTotal=0,err=0,energy=0,maxError=0,overlap=0;
  for(const c of cases){const v=score(c.q,steps),ref=exact(c.q,steps),r=order(v),o=order(ref),s4=new Set(r.slice(0,4)),s8=new Set(r.slice(0,8)),o8=new Set(o.slice(0,8));complete4+=Number([...c.gold].every(i=>s4.has(i)));complete8+=Number([...c.gold].every(i=>s8.has(i)));hits8+=[...c.gold].filter(i=>s8.has(i)).length;total+=c.gold.size;zeroHits+=[...c.silent].filter(i=>s8.has(i)).length;zeroTotal+=c.silent.size;overlap+=[...s8].filter(i=>o8.has(i)).length;
   for(let i=0;i<N;i++){const e=v[i]-ref[i];err+=e*e;energy+=ref[i]*ref[i];maxError=Math.max(maxError,Math.abs(e));}}
  return {complete_at_4:complete4,complete_at_8:complete8,hits_at_8:hits8,gold:total,zero_overlap_hits_at_8:zeroHits,zero_overlap_gold:zeroTotal,top8_agreement_with_full:overlap/(8*cases.length),relative_score_error:Math.sqrt(err/energy),max_score_error:maxError};
 };
 const fullControl=[0,1,2].map(steps=>({steps,...evaluate((q,s)=>latent(full,q,s),steps)}));
 if(fullControl.some(x=>x.max_score_error>1e-8))throw Error("full-rank parity failed");
 const results=worlds.map(({name,w})=>({name,rank:w.rank,metrics:[0,1,2].map(steps=>({steps,...evaluate((q,s)=>latent(w,q,s),steps)}))}));
 // Test residual stopping in the compressed document-coordinate representation.
 // A row of U is the source readout direction; orthogonal subtraction removes its span.
 function stopTest(w,tau){
  let stopped=0,incomplete=0,reads=0,zeroIncomplete=0;
  const examples=[];
  for(const c of cases){const z=zquery(w,c.q),start=norm(z);if(start<1e-12)continue;
   let r=Float64Array.from(z);const Q=[],seen=new Set(),ranking=order(latent(w,c.q,2));
   for(const i of ranking.slice(0,Math.min(N,64))){seen.add(i);const v=Float64Array.from(w.U[i]);for(let t=0;t<2;t++)for(const u of Q){const a=dot(u,v);for(let j=0;j<v.length;j++)v[j]-=a*u[j];}const n=norm(v);if(n>1e-10){for(let j=0;j<v.length;j++)v[j]/=n;Q.push(v);const a=dot(v,r);for(let j=0;j<r.length;j++)r[j]-=a*v[j];}
    const ratio=norm(r)/start;if(ratio<=tau){stopped++;reads+=seen.size;const missing=[...c.gold].filter(j=>!seen.has(j));if(missing.length){incomplete++;if(ratio<1e-8)zeroIncomplete++;if(examples.length<4)examples.push({id:c.id,read_count:seen.size,relative_residual:ratio,missing_gold:missing.length});}break;}
   }
  }return {threshold:tau,stopped,incomplete,zero_residual_incomplete:zeroIncomplete,mean_reads_if_stopped:stopped?reads/stopped:null,examples};
 }
 // Explicit source-derived bridge control from the completed preliminary diagnostic.
 // Same RRF seed and document-coordinate graph, not a semantic encoder.
 const av=bags.reduce((s,m)=>s+[...m.values()].reduce((a,b)=>a+b,0),0)/N;
 const lens=bags.map(m=>[...m.values()].reduce((s,v)=>s+v,0));
 const byIdf=w=>ix.has(w)?idf[ix.get(w)]:Math.log(1+(N+.5)/.5);
 function rrf(text){const q=count(tokens(text)),qv=sparse(q),bm=bags.map((m,i)=>{let s=0;for(const [w,c] of q){const f=m.get(w)||0;s+=c*byIdf(w)*f*2.2/(f+1.2*(.25+.75*lens[i]/av));}return s;});const sim=X.map(x=>sdot(x,qv)),a=order(bm),b=order(sim),z=zeros(N);a.forEach((i,j)=>z[i]+=1/(20+j));b.forEach((i,j)=>z[i]+=1/(20+j));return z;}
 let directComplete=0,propComplete=0,directHits=0,propHits=0,newHits=0,lostHits=0;
 const questionById=new Map(records.map(r=>[r._id??r.query_id,r.question]));
 for(const c of cases){const s=rrf(questionById.get(c.id)),direct=order(s),p0=zeros(N);let z=0;direct.slice(0,12).forEach((i,j)=>{p0[i]=1/(j+1);z+=p0[i];});for(let i=0;i<N;i++)p0[i]/=z;let p=p0;for(let i=0;i<2;i++)p=mix(p0,apply(p));const r=order(Float64Array.from(p,(x,i)=>x+1e-6*s[i])),a=new Set(direct.slice(0,8)),b=new Set(r.slice(0,8)),ga=[...c.gold].filter(i=>a.has(i)),gb=[...c.gold].filter(i=>b.has(i));directComplete+=Number(ga.length===c.gold.size);propComplete+=Number(gb.length===c.gold.size);directHits+=ga.length;propHits+=gb.length;newHits+=gb.filter(i=>!a.has(i)).length;lostHits+=ga.filter(i=>!b.has(i)).length;}
 if(propHits!==directHits+newHits-lostHits)throw Error("paired accounting");
 return {documents:N,features:d,questions:cases.length,excluded,directed_mentions:exp.reduce((s,r)=>s+r.size,0),edges:P.reduce((s,r)=>s+r.length,0),full_rank:fullControl,compressed:results,residual_stop:worlds.filter(x=>x.name==="krylov").map(({w})=>({rank:w.rank,results:[.1,1e-8].map(t=>stopTest(w,t))})),preliminary_rrf_bridge:{direct_complete_at_8:directComplete,graph_complete_at_8:propComplete,direct_gold_hits:directHits,graph_gold_hits:propHits,new_gold_hits:newHits,lost_gold_hits:lostHits}};
}
if(process.argv.length!==4)throw Error("usage: node probe.mjs hotpot.json musique.json");
console.log(JSON.stringify(process.argv.slice(2).map(p=>probe(JSON.parse(readFileSync(p,"utf8")))),null,2));
