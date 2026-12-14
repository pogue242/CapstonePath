// How much time do the new paths save? Runs the map's own routing code (pedestrian-map.html) in headless Chrome and
// routes every trip with and without the new paths. Method and results: README.md.
//
//   node time_savings.mjs <CapstonePath folder>         everything (about 10 minutes)
//   node time_savings.mjs <CapstonePath folder> walk    only the walking trips (under a minute)
import path from 'node:path';
import { open } from './browser.mjs';
if (!process.argv[2]) { console.error('Usage: node time_savings.mjs <CapstonePath folder> [walk]'); process.exit(1); }
const walkOnly = process.argv[3] === 'walk';
const p = await open(path.resolve(process.argv[2]));
console.log(await p.ev(`(async()=>{const W=await loadWalk(),T=await loadTransit(),P=W.X.h.paths,out=[];let x=11;const rnd=()=>(x=(x*16807)%2147483647)/2147483647;
 // Summary of savings v (seconds); a trip counts as faster from n seconds saved.
 const st=(n,v)=>{const w=v.filter(d=>d>=n).sort((a,b)=>a-b),s=a=>a.reduce((p,q)=>p+q,0);return {trips:v.length,faster:w.length,pct:+(100*w.length/v.length).toFixed(1),meanAll:+(s(v)/v.length).toFixed(1),meanFaster:+(s(w)/(w.length||1)).toFixed(0),medianFaster:Math.round(w[w.length>>1]||0),best:Math.round(w[w.length-1]||0)}};
 // Transit destinations: Stephansplatz, Hauptbahnhof, Kagran
 const D=[[48.2085,16.3730],[48.1851,16.3763],[48.2427,16.4337]].map(d=>L.latLng(...d));
 // 4 = official (GIP) paths, 8 = paths found by the models. Only paths that join OSM in two or more places, 8+ m end to end.
 for(const src of [4,8]){const E=new Map();for(let w=W.osmWays;w<W.nw;w++){const i=W.X.a.wayPath[w-W.osmWays];if(i<0||P[i].src!==src||P[i].joins<2)continue;const s=W.a.wayOff[w],e=W.a.wayOff[w+1]-1;if(e-s<2)continue;const u=W.a.wayNodes[s],v=W.a.wayNodes[e];if(haversine(nodePt(W,u),nodePt(W,v))<8)continue;if(!E.has(i))E.set(i,[]);E.get(i).push([u,v])}
  // Walking: from one end of each stretch of new path to the other.
  const L2=n=>L.latLng(W.lat[n],W.lon[n]);const wk=[],perPath=[];
  for(const [i,l] of E){const a=[];for(const [u,v] of l){const r=await computeRoute(L2(u),L2(v),{extra:src});if(r.base)a.push(r.base.seconds-r.seconds)}wk.push(...a);perPath.push(Math.max(...a))}
  out.push('src '+src+' paths '+E.size+' WALK per trip '+JSON.stringify(st(5,wk))+' per path(best end pair) '+JSON.stringify(st(5,perPath)));
  if(${walkOnly})continue;
  // Transit: from both ends of each path to each destination, weekday 9:00 and 9:11. Official paths: a random 350.
  let ids=[...E.keys()];if(src===4)ids=ids.sort(()=>rnd()-.5).slice(0,350);
  const arr=[],walk=[];const mn=l=>l.reduce((m,o)=>o.arrive<m.arrive?o:m);const pathBest=[];
  for(const i of ids){const [u,v]=E.get(i)[0];const sums=[];for(const n of [u,v]){let s=0,k=0;for(const d of D)for(const t of [32400,32400+660]){try{const r=await transitRoute(L2(n),d,{extra:src},{...parseWhen('2026-12-14T09:00'),t});const a=mn(r.options),b=mn(r.base);if(a.kind!=='transit')continue;const q=b.arrive-a.arrive;arr.push(q);walk.push(b.walkSec-a.walkSec);s+=q;k++}catch(e){}}if(k)sums.push(s/k)}if(sums.length)pathBest.push(Math.max(...sums))}
  out.push('src '+src+' TRANSIT paths '+ids.length+' arrival '+JSON.stringify(st(30,arr))+' walking '+JSON.stringify(st(30,walk))+' per path(better end, mean) '+JSON.stringify(st(30,pathBest)));}
 return out.join('\\n')})()`)); console.log(p.logs.filter(l=>!/tile/.test(l))); await p.close();
