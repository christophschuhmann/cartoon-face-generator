import {motionPose,orientationPose} from './camera-circle-geometry.js';

export function requestSensors(){
  // iOS requires both calls directly inside a user gesture, before camera permission resolves.
  function ask(type,absolute){
    try{return type?.requestPermission ? type.requestPermission(...(absolute?[true]:[])) : Promise.resolve('unspecified');}
    catch(e){return Promise.reject(e);}
  }
  return Promise.allSettled([ask(window.DeviceOrientationEvent,true),ask(window.DeviceMotionEvent,false)]);
}

export function watchPose(front,onPose,onStatus){
  const start=performance.now();
  let source=null,relative=null,lastMotion=null,gyroHeading=0,lastGood=start,lastStatus='';
  const angle=()=>screen.orientation?.angle ?? window.orientation ?? 0;
  const say=message=>{if(message!==lastStatus){lastStatus=message;onStatus(message);}};
  const emit=(pose,kind)=>{
    if(!pose || (source && source!==kind))return;
    if(Math.abs(pose.pitch)>45){say('Hold the phone upright with the lens facing the room.');return;}
    source=kind;lastGood=performance.now();say(kind);onPose({...pose,source:kind});
  };
  const absolute='Compass-referenced browser orientation', local='Relative browser orientation',
    gyro='Gyroscope + gravity · heading may drift';
  function orient(e){
    const pose=orientationPose(e,angle(),front);if(!pose)return;
    // Give the compass-backed event a short chance to arrive, then keep one frame of reference.
    if(e.type==='deviceorientationabsolute' || e.absolute || (pose.compassHeading!=null && !Number.isFinite(e.alpha)))emit(pose,absolute);
    else {relative={pose,at:performance.now()};if(source===local || performance.now()-start>=350)emit(pose,local);}
  }
  function motion(e){
    if(source && source!==gyro)return;
    const now=performance.now(),seconds=lastMotion===null?0:(now-lastMotion)/1000;lastMotion=now;
    if(now-start<1100 || seconds>0.3)return;
    const pose=motionPose(e,gyroHeading,seconds,angle(),front);
    if(pose){gyroHeading=pose.heading;emit(pose,gyro);}
  }
  const timer=setInterval(()=>{
    const now=performance.now();
    if(!source && relative && now-start>=350 && now-relative.at<1500)emit(relative.pose,local);
    if(now-lastGood>2800)say('No usable motion updates. Hold the phone upright or restart with Manual angles.');
  },350);
  window.addEventListener('deviceorientationabsolute',orient);
  window.addEventListener('deviceorientation',orient);
  window.addEventListener('devicemotion',motion);
  return ()=>{clearInterval(timer);window.removeEventListener('deviceorientationabsolute',orient);
    window.removeEventListener('deviceorientation',orient);window.removeEventListener('devicemotion',motion);};
}
