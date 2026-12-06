import assert from 'node:assert/strict';
import {WakeEcho} from './static/wake-echo.js';

const echo=new WakeEcho(), frames=35, hop=320, delay=1121;
let seed=42, previous=0;
function sample(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2147483648-1;}
const playback=Float32Array.from({length:frames*hop},()=>previous=.8*previous+.2*sample());
const independent=Float32Array.from({length:frames*hop},(_,i)=>i>=16*hop?sample()*.08:0);
for(let f=0;f<frames;f++){
 const first=f*hop;
 const mic=Float32Array.from({length:hop},(_,i)=>independent[first+i]+.13*(playback[first+i-delay]||0));
 const out=echo.clean(mic,playback.subarray(first,first+hop));
 if(f>6){
  const maxError=out.reduce((err,value,i)=>Math.max(err,Math.abs(value-independent[first+i])),0);
  assert.ok(maxError<.00001,`frame ${f}: error ${maxError}`);
 }
}
const silent=new Float32Array(hop), near=independent.slice(-hop);
for(let i=0;i<16;i++)echo.clean(silent,silent);
assert.deepEqual(echo.clean(near,silent),near);
console.log('Wakeword echo, independent speech, and playout tail passed.');
