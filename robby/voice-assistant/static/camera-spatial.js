const handBones=[[0,1,2,3,4],[0,5,6,7,8],[5,9,13,17,0],[9,10,11,12],[13,14,15,16],[17,18,19,20]];
function historical(cue,objects){
  if(cue.match==='possible_target' && objects[cue.target_index])return 'possible target '+objects[cue.target_index].name;
  return {ambiguous:'ambiguous targets',no_visible_target:'no clear target in the photo',toward_camera:'toward the camera',
    direction_only:'direction only'}[cue.match] || (cue.status==='no_pointing'?'no clear pointing gesture':'direction unresolved');
}
export function spatialLines(result){
  const s=result?.spatial;if(!s)return [];
  if(s.status==='unavailable')return ['Local image analysis unavailable. Distances come from the caption model.'];
  const lines=[];
  for(const [label,cues] of [['Gaze',s.faces],['Hand',s.hands]]){
    for(const [i,cue] of (cues||[]).entries())lines.push(cue.statement || label+' '+(i+1)+' · '+historical(cue,result.objects));
  }
  for(const agreement of s.agreements||[])lines.push(agreement.statement);
  if(!lines.length && !s.people_error)lines.push('No usable face or hand detected.');
  if(s.people_error)lines.push('Gaze and hand analysis unavailable.');
  if(s.depth_error)lines.push('Local depth unavailable.');
  return lines;
}
export function paintSpatial(ctx,result,w,h){
  const s=result?.spatial;if(!s?.hands || !s.faces)return;
  const scale=Math.max(1,Math.min(w,h)/270),pixel=([x,y])=>[x*w/1000,y*h/1000];
  ctx.save();ctx.beginPath();ctx.rect(0,0,w,h);ctx.clip();ctx.lineCap='round';ctx.lineJoin='round';
  function path(pts,color,thickness){
    for(const [stroke,width] of [['#17262b',thickness+scale], [color,thickness]]){
      ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.beginPath();
      pts.forEach(([x,y],i)=>{if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);});ctx.stroke();
    }
  }
  function arrow(p,dx,dy,length,color){
    const size=Math.hypot(dx,dy);if(size<.001)return;
    const x=dx/size,y=dy/size;
    // Keep the arrowhead visible if the ray leaves the picture.
    const room=[length];if(x>0)room.push((w-4-p[0])/x);if(x<0)room.push((4-p[0])/x);
    if(y>0)room.push((h-4-p[1])/y);if(y<0)room.push((4-p[1])/y);
    const len=Math.max(0,Math.min(...room)),end=[p[0]+len*x,p[1]+len*y],a=Math.min(5*scale,len*.35);
    path([p,end],color,1.8*scale);
    path([[end[0]-a*(x+.55*y),end[1]-a*(y-.55*x)],end,[end[0]-a*(x-.55*y),end[1]-a*(y+.55*x)]],color,1.8*scale);
  }
  function ray(cue,p,color){
    if(!cue.ray_end || ['near_camera','toward_camera'].includes(cue.match))return;
    const end=pixel(cue.ray_end);
    ctx.setLineDash([4*scale,4*scale]);path([p,end],color,scale);ctx.setLineDash([]);
    arrow(p,end[0]-p[0],end[1]-p[1],.12*Math.min(w,h),color);
    const candidate=cue.candidates?.[0];
    if(cue.match!=='possible_target' || !candidate?.point)return;
    const point=pixel(candidate.point),dx=end[0]-p[0],dy=end[1]-p[1];
    const along=Math.max(0,Math.min(1,((point[0]-p[0])*dx+(point[1]-p[1])*dy)/(dx*dx+dy*dy||1)));
    path([[p[0]+along*dx,p[1]+along*dy],point],color,scale);
    ctx.beginPath();ctx.arc(...point,3*scale,0,2*Math.PI);ctx.strokeStyle=color;ctx.lineWidth=2*scale;ctx.stroke();
  }
  function tag(p,txt,color){
    ctx.font='bold '+Math.max(10,5*scale)+'px system-ui';
    const width=ctx.measureText(txt).width+4*scale,height=Math.max(13,7*scale);
    const x=Math.min(w-width,Math.max(0,p[0]+2*scale)),y=Math.max(height,Math.min(h,p[1]));
    ctx.fillStyle='#1a2927';ctx.fillRect(x,y-height,width,height);
    ctx.fillStyle=color;ctx.fillText(txt,x+2*scale,y-scale);
  }
  for(const [i,hand] of s.hands.entries()){
    const pts=hand.points.map(pixel),c='#ffcd63';
    for(const chain of handBones)path(chain.map(j=>pts[j]),c,scale);
    for(const [x,y] of pts){ctx.beginPath();ctx.arc(x,y,1.25*scale,0,2*Math.PI);ctx.fillStyle=c;ctx.fill();}
    if(hand.ray_end)ray(hand,pts[8],c);
    else if(hand.status==='pointing' && !hand.statement)arrow(pts[8],pts[8][0]-pts[5][0],pts[8][1]-pts[5][1],.19*Math.min(w,h),c);
    tag(pts[0],'H'+(i+1),c);
  }
  for(const [i,face] of s.faces.entries()){
    const p=pixel(face.origin),c='#63f3ee';
    ctx.beginPath();ctx.arc(...p,2.5*scale,0,2*Math.PI);ctx.strokeStyle='#122c2e';ctx.lineWidth=2*scale;ctx.stroke();ctx.fillStyle=c;ctx.fill();
    if(face.ray_end)ray(face,p,c);
    else if(!face.statement && face.vector && face.match!=='toward_camera')arrow(p,face.vector[0],-face.vector[1],.16*Math.min(w,h),c);
    tag(p,'G'+(i+1),c);
  }
  ctx.restore();
}
export function addSpatial(photo,notes,result){
  if(!result?.spatial)return;
  const s=result.spatial;
  if(s.width && s.height){
    const canvas=document.createElement('canvas');canvas.width=s.width;canvas.height=s.height;
    canvas.className='spatial-overlay';canvas.setAttribute('aria-hidden','true');paintSpatial(canvas.getContext('2d'),result,canvas.width,canvas.height);photo.append(canvas);
  }
  const group=document.createElement('div');group.className='spatial-notes';
  const header=document.createElement('h3');header.textContent='Gaze & hands';group.append(header);
  for(const line of spatialLines(result)){const p=document.createElement('p');p.lang='en';p.textContent=line;group.append(p);}
  if(Number.isFinite(s.local_ms)){
    const times=document.createElement('small');times.textContent=(s.domain==='outdoor'?'Outdoor':'Indoor')+' depth · '+(s.device==='cuda'?'GPU':s.device==='cpu'?'CPU':'unavailable')+' · '+
      [ ['depth',s.depth_ms],['gaze',s.gaze_ms],['hands',s.hands_ms],['parallel total',s.local_ms] ].filter(([,ms])=>Number.isFinite(ms)).map(([label,ms])=>label+' '+Math.round(ms)+' ms').join(' · ');
    group.append(times);
  }
  notes.append(group);
}
