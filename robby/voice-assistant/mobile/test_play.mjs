import assert from 'node:assert/strict';
import {test} from 'node:test';
import {MobilePlay} from '../static/mobile/play.js';
import {readFile} from 'node:fs/promises';
// The production module loads its bundled catalogue using browser fetch.
globalThis.fetch = async url => ({json:async()=>JSON.parse(await readFile(url,'utf8'))});
const {AvatarActions}=await import('../static/avatar-actions.js');
const {pose}=await import('../static/emotions.js');

function storage() {
  const values = new Map();
  return {getItem:k=>values.get(k), setItem:(k,v)=>values.set(k,v), removeItem:k=>values.delete(k)};
}
test('real idle sequence records only the movement that is being drawn', ()=>{
  const p=new MobilePlay(storage(),true), a=new AvatarActions(), start=a.nextIdle;
  a.frame(start,pose(),{}); assert.equal(a.queue[1].step.kind,'carousel');
  assert.equal(p.observe(a.queue[0],start,false),false);
  a.frame(start+260,pose(),{}); assert.equal(p.observe(a.queue[0],start+260,false),true);
  assert.equal(p.observe(a.queue[0],start+400,false),false);
  a.touch(start+500); assert.deepEqual(p.snapshot().map(e=>e.kind),['grimace']);
});
test('spin uses played samples of one long reply, respects cooldown and requested movements', ()=>{
  const p=new MobilePlay(storage(),false), a=new AvatarActions();
  const pos=(id,s)=>({id,sample:s*24000});
  p.trySpin(a,pos(1,17),19000); assert.equal(a.queue.length,0);
  p.trySpin(a,pos(1,18),20000); assert.equal(a.queue[0].source,'monologue');
  const f=a.frame(21000,pose(),{busy:true}); assert.ok(Math.abs(f.motion.bodySpin)>1);
  assert.equal(p.observe(a.queue[0],21000,false),true);
  a.clear(); p.trySpin(a,pos(1,22),120000); assert.equal(a.queue.length,0);
  p.trySpin(a,pos(2,18),45000); assert.equal(a.queue.length,0);
  a.play([{kind:'nod',duration_s:2}],'requested',120000);
  p.trySpin(a,pos(2,19),120001); assert.equal(a.queue.length,1);
  a.clear(); p.soberReply=2; p.trySpin(a,pos(2,20),120003); assert.equal(a.queue.length,0);
});
test('visible action recall survives a re-open only when enabled and expires after a day', ()=>{
  const store=storage(), p=new MobilePlay(store,true), when=Date.now();
  const q={source:'idle',step:{kind:'carousel'},start:0,end:6000};
  assert.equal(p.observe(q,500,true,when),false);
  assert.equal(p.observe(q,500,false,when),true);
  assert.equal(new MobilePlay(store,true).snapshot(when)[0].reason,'idle');
  assert.equal(p.snapshot(when+86400000).length,0);
  const reopened=new MobilePlay(store,true); reopened.clear(false);
  assert.equal(new MobilePlay(store,true).snapshot().length,0);
  reopened.observe(q,500,false,when); assert.equal(reopened.snapshot(when).length,1);
  assert.equal(new MobilePlay(store,true).snapshot().length,0);
});
