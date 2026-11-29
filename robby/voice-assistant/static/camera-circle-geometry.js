// Bearings increase clockwise from the first photo. Coordinates are right, up, forward.
const radians = Math.PI / 180;
const degrees = 1 / radians;
export const sectorCount = 12;
export const voxelSize = 0.25;
export const wrap = angle => (angle % 360 + 360) % 360;
const delta = (next, prev) => wrap(next - prev + 180) - 180;
const clamp = x => Math.min(1, Math.max(-1, x));

function gravityPose(gx, gy, gz, screenAngle, front) {
  const s = Math.sin(screenAngle * radians), c = Math.cos(screenAngle * radians);
  const pitch = Math.asin(clamp(front ? gz : -gz)) * degrees;
  const roll = Math.atan2((front ? -1 : 1) * (gx*c - gy*s), gx*s + gy*c) * degrees;
  return {pitch, roll};
}

// W3C intrinsic Z-X'-Y'' rotation. The lens looks along -device Z for a rear camera.
export function orientationPose(event, screenAngle = 0, front = false) {
  const {alpha, beta, gamma} = event;
  if (![beta, gamma].every(Number.isFinite)) return null;
  const b = beta*radians, g = gamma*radians;
  const cb = Math.cos(b), sb = Math.sin(b), cg = Math.cos(g), sg = Math.sin(g);
  const tilt = gravityPose(-cb*sg, sb, cb*cg, screenAngle, front);
  const compass = Number.isFinite(event.webkitCompassHeading) && event.webkitCompassHeading >= 0
    && !(Number.isFinite(event.webkitCompassAccuracy) && (event.webkitCompassAccuracy < 0 || event.webkitCompassAccuracy > 35));
  if (!Number.isFinite(alpha) && !compass) return null;
  // WebKit's heading is measured in the direction the back of the device points.
  const heading = Number.isFinite(alpha) ? Math.atan2(-sg, sb*cg)*degrees - alpha : event.webkitCompassHeading;
  return {...tilt, heading:wrap(heading + (front ? 180 : 0)),
    compassHeading:compass ? wrap(event.webkitCompassHeading + (front ? 180 : 0)) :
      event.absolute || event.type === 'deviceorientationabsolute' ? wrap(heading + (front ? 180 : 0)) : null};
}

export function motionPose(event, previous, seconds, screenAngle, front) {
  const g = event.accelerationIncludingGravity, rate = event.rotationRate;
  if (!g || !rate || ![g.x,g.y,g.z,rate.alpha,rate.beta,rate.gamma].every(Number.isFinite)) return null;
  const norm = Math.hypot(g.x,g.y,g.z);
  if (norm < 7 || norm > 13) return null;
  const [gx,gy,gz] = [g.x/norm, g.y/norm, g.z/norm];
  const speed = -(gx*rate.beta + gy*rate.gamma + gz*rate.alpha);
  return {...gravityPose(gx,gy,gz,screenAngle,front),
    heading:wrap(previous + speed*seconds), compassHeading:null};
}

export class Sweep {
  last = null;
  turn = 0;
  constructor() { this.sectors = new Set(); }
  observe(heading) {
    if (this.last !== null) this.turn += delta(heading,this.last);
    this.last = heading;
    const bearing = wrap(this.turn), sector = Math.round(bearing/30) % sectorCount;
    const near = Math.abs(delta(bearing,sector*30)) <= 5;
    return {bearing, sector:near && !this.sectors.has(sector) ? sector : null,
      complete:this.sectors.size === sectorCount && Math.abs(this.turn) >= 355 && near && sector === 0};
  }
}

export function project(frame, box, range, fov) {
  const [left,top,right,bottom] = box;
  const focal = Math.tan(fov*radians/2);
  const u = ((left+right)/1000-1)*focal;
  const v = (1-(top+bottom)/1000)*focal*(frame.height/frame.width);
  const roll = frame.roll*radians, pitch = frame.pitch*radians, yaw = frame.bearing*radians;
  const side = u*Math.cos(roll)-v*Math.sin(roll);
  const vertical = u*Math.sin(roll)+v*Math.cos(roll);
  const ahead = Math.cos(pitch)-vertical*Math.sin(pitch);
  const x = side*Math.cos(yaw)+ahead*Math.sin(yaw);
  const y = Math.sin(pitch)+vertical*Math.cos(pitch);
  const z = ahead*Math.cos(yaw)-side*Math.sin(yaw);
  const scale = range/Math.hypot(x,y,z);
  return [x,y,z].map(n=>n*scale);
}

export function makeMap(scan) {
  const cells = new Map(), unlocated = [];
  const views = scan.frames.map(frame => {
    const {photo,result,...pose} = frame;
    const objects = (result?.objects || []).map(obj => {
      const point = project(frame,obj.box,1,scan.fov);
      const bearing = wrap(Math.atan2(point[0],point[2])*degrees);
      const observation = {sector:frame.sector,name:obj.name,caption:obj.caption,
        distance_m:obj.distance_m,bearing_deg:Math.round(bearing)%360,distance_basis:obj.distance_basis || 'scene'};
      if (!(Number.isFinite(obj.distance_m) && obj.distance_m > 0)) {
        unlocated.push(observation);
        return {...obj,position_m:null,voxel:null,bearing_deg:observation.bearing_deg};
      }
      const xyz = point.map(n=>n*obj.distance_m);
      const voxel = xyz.map(n=>Math.floor(n/voxelSize+1e-10));
      const key = voxel.join(',');
      if (!cells.has(key)) cells.set(key,{voxel,observations:[]});
      cells.get(key).observations.push(observation);
      return {...obj,position_m:xyz.map(n=>Number(n.toFixed(3))),voxel,bearing_deg:observation.bearing_deg};
    });
    return {...pose,scene:result?.scene || null,model:result?.model || null,provider:result?.provider || null,elapsed_ms:result?.elapsed_ms ?? null,spatial:result?.spatial,objects};
  });
  return {version:1,created:scan.created,model:'Inkling 2 Mini',mode:scan.mode,voxel_edge_m:voxelSize,
    horizontal_fov_deg:scan.fov,max_words:scan.words,axes:'x right, y up, z forward from the first camera position',
    views,cells:[...cells.values()],unlocated};
}

const directions = ['vorne','vorne rechts','rechts','hinten rechts','hinten','hinten links','links','vorne links'];
export function mapLines(map) {
  return map.views.filter(view=>view.scene).map(view=>{
    const items = view.objects.map(o=>o.name+(o.distance_basis==='image_surface'?' (auf Bildfläche)':'')
      +' '+directions[Math.round(o.bearing_deg/45)%8]
      +(o.distance_m!=null?' ~'+o.distance_m+' m':' (Distanz unbekannt)'));
    return Math.round(view.bearing)%360+'° · '+(items.length?items.join(', '):view.scene);
  });
}
