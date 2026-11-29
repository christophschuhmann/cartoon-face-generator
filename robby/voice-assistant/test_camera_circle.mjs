import assert from 'node:assert/strict';
import {orientationPose,motionPose,Sweep,project,makeMap} from './static/camera-circle-geometry.js';

function near(actual,wanted){assert.ok(Math.abs(actual-wanted)<1e-8,actual+' != '+wanted);}
function runSweep(angles){
  const sweep=new Sweep(),captures=[];
  let hit;
  for(const angle of angles){hit=sweep.observe(angle);
    if(hit.sector!==null){captures.push(hit.sector);sweep.sectors.add(hit.sector);}}
  return {captures,complete:hit.complete};
}
for(const sign of [1,-1]){
  const angles=Array.from({length:361},(_,i)=>(347+sign*i+360)%360);
  const scan=runSweep(angles);assert.equal(scan.captures.length,12);assert.ok(scan.complete);
  assert.equal(runSweep(angles.slice(0,331)).complete,false);
}
assert.deepEqual(runSweep([0,30,60,30,0,30,60]).captures,[0,1,2]);
assert.equal(runSweep([0,30,90,120,150,180,210,240,270,300,330,0]).complete,false);
const pose=orientationPose({alpha:330,beta:90,gamma:0});
near(pose.heading,30);near(pose.pitch,0);near(pose.roll,0);
near(orientationPose({alpha:0,beta:0,gamma:0}).pitch,-90);
near(orientationPose({alpha:0,beta:0,gamma:-90},90).roll,0);
near(motionPose({accelerationIncludingGravity:{x:0,y:9.8,z:0},rotationRate:{alpha:0,beta:0,gamma:-30}},0,1,0,false).heading,30);
const frame={sector:0,bearing:0,pitch:0,roll:0,width:640,height:480};
const center=[400,400,600,600],right=[900,400,1000,600];
for(const [bearing,expected] of [[0,[0,0,2]],[90,[2,0,0]],[180,[0,0,-2]],[270,[-2,0,0]]]){
  project({...frame,bearing},center,2,65).forEach((n,i)=>near(n,expected[i]));
}
assert.ok(project(frame,right,2,65)[0]>0);
assert.ok(project({...frame,roll:90},right,2,65)[1]>0);
const map=makeMap({fov:65,frames:[{...frame,result:{scene:'Tasse',objects:[
  {name:'Tasse',box:center,distance_m:2},{name:'Wand',box:right,distance_m:null}]}}]});
assert.deepEqual(map.cells[0].voxel,[0,0,8]);assert.equal(map.unlocated[0].name,'Wand');
console.log('Circle coverage, bearings, camera roll, gyro fallback, depth and voxel tests passed.');
