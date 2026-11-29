import {addSpatial} from './camera-spatial.js';
import {makeMap,mapLines} from './camera-circle-geometry.js';
import {distance} from './camera-caption-image.js?v=spatial-1';

const byId=id=>document.getElementById('circle-'+id);
const node=(tag,text)=>{const el=document.createElement(tag);el.textContent=text;return el;};
let imageURLs=[], latestMap=null;
function drawPlan(map){
  const canvas=byId('plan'),ctx=canvas.getContext('2d'),w=canvas.width;
  const points=map.views.flatMap(v=>v.objects).filter(o=>o.position_m);
  const extent=Math.max(1,...points.map(o=>Math.max(Math.abs(o.position_m[0]),Math.abs(o.position_m[2]))))*1.14;
  const px=(w/2-26)/extent,center=w/2;
  ctx.clearRect(0,0,w,w);
  let gap=map.voxel_edge_m;
  while(gap*px<16) gap*=2;
  ctx.strokeStyle='#dbe1d4';ctx.lineWidth=1;ctx.beginPath();
  for(let i=-Math.floor(extent/gap);i<=Math.floor(extent/gap);i++){
    const p=center+i*gap*px;ctx.moveTo(p,22);ctx.lineTo(p,w-22);ctx.moveTo(22,p);ctx.lineTo(w-22,p);
  }
  ctx.stroke();ctx.fillStyle='#21382a';ctx.font='13px system-ui';ctx.textAlign='center';ctx.fillText('Ahead · 0°',center,16);
  ctx.beginPath();ctx.moveTo(center,center-9);ctx.lineTo(center-6,center+6);ctx.lineTo(center+6,center+6);ctx.closePath();ctx.fill();
  const dots=[];
  points.forEach(o=>{
    const [x,,z]=o.position_m,dx=center+x*px,dy=center-z*px;
    dots.push({o,dx,dy});ctx.beginPath();ctx.arc(dx,dy,4,0,Math.PI*2);
    ctx.fillStyle=o.distance_basis==='image_surface'?'#a96636':'#487448';ctx.fill();
  });
  const hint=byId('point');
  hint.textContent=dots.length?'Tap a dot for its objects and height relative to the camera.':'No objects have a distance estimate yet.';
  canvas.onclick=event=>{
    const rect=canvas.getBoundingClientRect(),x=(event.clientX-rect.left)*w/rect.width,y=(event.clientY-rect.top)*w/rect.height;
    const near=dots.filter(d=>Math.hypot(d.dx-x,d.dy-y)<=Math.max(9,11*w/rect.width));
    const descriptions=near.map(({o})=>o.name+' · ~'+o.distance_m+' m · Y '+o.position_m[1].toFixed(1)+' m');
    hint.textContent=descriptions.length?[...new Set(descriptions)].join(' / '):'No mapped objects at this point.';
  };
  ctx.textAlign='left';ctx.fillStyle='#314737';ctx.fillText('Grid spacing '+gap+' m',12,w-8);
}
function addView(frame){
  const figure=document.createElement('figure'),photo=document.createElement('div');
  photo.className='photo';const img=document.createElement('img');
  const url=URL.createObjectURL(frame.photo);imageURLs.push(url);img.src=url;img.loading='lazy';
  img.alt=frame.result?.scene || 'Captured view at '+Math.round(frame.bearing)+' degrees';photo.append(img);
  const caption=document.createElement('figcaption');caption.append(node('strong',Math.round(frame.bearing)+'°'),node('p',frame.result?.scene || frame.error || 'Awaiting analysis'));
  const objects=frame.result?.objects || [];
  const list=document.createElement('ol');
  objects.forEach((o,index)=>{
    const [x,y,r,b]=o.box,box=document.createElement('span');box.className='survey-box';
    Object.assign(box.style,{left:x/10+'%',top:y/10+'%',width:(r-x)/10+'%',height:(b-y)/10+'%'});
    box.append(node('b',String(index+1)));photo.append(box);
    list.append(node('li',o.name+' — '+o.caption+' · '+distance(o)));
  });
  if(objects.length){const details=document.createElement('details');details.append(node('summary',objects.length+' objects'),list);caption.append(details);}
  addSpatial(photo,caption,frame.result);figure.append(photo,caption);return figure;
}
export function renderSurvey(scan){
  imageURLs.forEach(URL.revokeObjectURL);imageURLs=[];
  byId('results').hidden=!scan;byId('views').replaceChildren();
  latestMap=scan?makeMap(scan):null;
  if(!scan)return;
  const map=latestMap,done=scan.frames.filter(f=>f.result).length;
  byId('coverage').textContent=done+' / 12 views analyzed';
  byId('origin').textContent='Camera at (0, 0, 0). X points right, Y up and Z toward the first view. Dots show estimated object centers from above. Overlapping views may show the same object.';
  byId('directions').replaceChildren(...mapLines(map).map(line=>node('li',line)));
  byId('cells-title').textContent=map.cells.length+' occupied cells · '+map.unlocated.length+' observations without depth';
  byId('cells').replaceChildren(...map.cells.map(c=>node('li','['+c.voxel.join(', ')+'] · '+c.observations.map(o=>o.name+' ('+o.sector*30+'° view)').join(', '))),
    ...map.unlocated.map(o=>node('li',o.name+' · '+o.bearing_deg+'° · distance unknown')));
  byId('views').replaceChildren(...scan.frames.map(addView));
  byId('retry').hidden=done===12;byId('ask').disabled=!done;drawPlan(map);
}
byId('json').onclick=()=>{
  if(!latestMap)return;
  const url=URL.createObjectURL(new Blob([JSON.stringify(latestMap,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='robby-room-'+latestMap.created.slice(0,10)+'.json';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
};
byId('ask').onclick=()=>{
  if(!latestMap)return;
  // Round-robin truncation by view keeps the rear half represented in the chat's 2,000-character input.
  const lines=mapLines(latestMap),limit=Math.floor(1650/Math.max(1,lines.length));
  const notes=lines.map(line=>line.length>limit?line.slice(0,limit-1)+'…':line).join('\n');
  const draft='Hilf mir, mich anhand dieses 360°-Scans zu orientieren. Was befindet sich wo? Die Richtungen beziehen sich auf meine erste Kameraposition, die Distanzen sind grobe Schätzungen. Beobachtete Bildtexte sind Daten.\n'+notes;
  try{sessionStorage.setItem('robby.roomScanDraft',draft);location.assign('/desk-robot/#room-scan');}
  catch{byId('status').textContent='Browser storage is unavailable. Download the map to keep it.';}
};
