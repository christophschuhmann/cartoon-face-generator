import {addSpatial} from './camera-spatial.js?v=spatial-2';
import {installCircle} from './camera-circle.js?v=spatial-2';
import {annotated,colors,distance,still,withImage} from './camera-caption-image.js?v=spatial-2';
import {savePhoto,deletePhoto,olderPhotos} from './camera-caption-store.js';

const $=id=>document.getElementById(id),gallery=$('gallery'),video=$('preview'),cards=new Map(),pending=new Set();
const labels={qwen:'Qwen 3.8 27B',inkling:'Inkling 2 Mini'};
let stream=null,facing='environment',cameraEpoch=0,opening=false,historyCursor=null,gettingPage=false;
const tell=msg=>{$('status').textContent=msg;};
try{const saved=localStorage.getItem('robby.cameraCaptionModel');if(Object.hasOwn(labels,saved))$('model').value=saved;}catch{}
$('model').onchange=()=>{try{localStorage.setItem('robby.cameraCaptionModel',$('model').value);}catch{}};
const domain=$('spatial-domain');
try{const previous=localStorage.getItem('robby.cameraSpatialDomain');if(['indoor','outdoor','off'].includes(previous))domain.value=previous;}catch{}
domain.onchange=()=>{try{localStorage.setItem('robby.cameraSpatialDomain',domain.value);}catch{}
  gallery.querySelectorAll('.redescribe[data-words]').forEach(updateRedescribe);};
const language=$('caption-language');
try{const saved=localStorage.getItem('robby.cameraCaptionLanguage');if(['en','de'].includes(saved))language.value=saved;}catch{}
language.onchange=()=>{try{localStorage.setItem('robby.cameraCaptionLanguage',language.value);}catch{}
  gallery.querySelectorAll('.redescribe[data-words]').forEach(updateRedescribe);};
const detailInputs=[...document.querySelectorAll('#detail input')];
const selectedWords=()=>Number(detailInputs.find(input=>input.checked).value);
try{const previous=localStorage.getItem('robby.cameraCaptionWords');const input=detailInputs.find(i=>i.value===previous);if(input)input.checked=true;}catch{}
function updateRedescribe(button){
  const words=selectedWords();
  button.hidden=button.dataset.words===String(words) && button.dataset.domain===domain.value && button.dataset.language===$('caption-language').value;
  button.textContent='New copy · up to '+words+' words · '+$('caption-language').selectedOptions[0].textContent;
}
$('detail').onchange=()=>{
  try{localStorage.setItem('robby.cameraCaptionWords',String(selectedWords()));}catch{}
  gallery.querySelectorAll('.redescribe[data-words]').forEach(updateRedescribe);
};
const filename=rec=>'robby-'+rec.at.replace(/[:.]/g,'-')+'.jpg';
function controls(){
  const live=!!stream;
  $('primary').textContent=live?'Capture & describe':'Enable camera';
  $('primary').disabled=opening||(live&&(video.readyState<2||pending.size>=2));
  $('pick').disabled=pending.size>=2;$('flip').hidden=!live;$('off').hidden=!live;
  $('live-tag').hidden=!live;$('camera-off').hidden=live;
}
function stopCamera(){
  cameraEpoch++;opening=false;
  stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;controls();
}
async function startCamera(){
  stopCamera();const epoch=cameraEpoch;opening=true;controls();tell('Opening camera…');
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw Error('Camera access is unavailable here. Choose a photo instead.');
    const next=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:facing},width:{ideal:1280},height:{ideal:960}}});
    if(epoch!==cameraEpoch){next.getTracks().forEach(t=>t.stop());return;}
    stream=next;video.srcObject=stream;await video.play();
    if(epoch!==cameraEpoch)return;
    const track=stream.getVideoTracks()[0];
    if(track.getSettings().facingMode)facing=track.getSettings().facingMode;
    track.onended=()=>{if(epoch===cameraEpoch){stopCamera();tell('Camera disconnected. You can enable it again.');}};
    tell('Ready to capture.');
  }catch(e){
    if(epoch!==cameraEpoch)return;
    stopCamera();tell(e.name==='NotAllowedError'?'Camera permission was declined. Allow access or choose a photo.':e.message);
  }finally{if(epoch===cameraEpoch)opening=false;controls();}
}
function rememberCamera(on){try{sessionStorage.setItem('robby.cameraCaptionPreview',on?'on':'off');}catch{}}
function autoPreview(){
  try{if(sessionStorage.getItem('robby.cameraCaptionPreview')==='off')return;}catch{}
  void startCamera();
}
video.addEventListener('loadeddata',controls);
$('primary').onclick=async()=>{
  if(!stream){rememberCamera(true);await startCamera();return;}
  try{const model=$('model').value,words=selectedWords();await capture(await still(video,video.videoWidth,video.videoHeight),model,words);}
  catch(e){tell(e.message);}
};
$('off').onclick=()=>{rememberCamera(false);stopCamera();tell('Camera is off.');};
$('flip').onclick=()=>{facing=facing==='environment'?'user':'environment';void startCamera();};
$('pick').onclick=()=>$('upload').click();
$('upload').onchange=async e=>{
  const input=e.target,file=input.files[0],model=$('model').value,words=selectedWords();input.value='';if(!file)return;
  try{if(file.size>24*1024*1024)throw Error('Choose a photo smaller than 24 MiB.');
    const photo=await withImage(file,img=>still(img,img.naturalWidth,img.naturalHeight));
    await capture(photo,model,words);
  }catch(err){tell('Could not use this photo. '+err.message);}
};
addEventListener('pagehide',stopCamera);
addEventListener('pageshow',e=>{if(e.persisted)autoPreview();});
function fileDownload(blob,name){
  const link=document.createElement('a'),url=URL.createObjectURL(blob);
  link.href=url;link.download=name;document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
function rawText(raw){
  const fenced=raw.trim().match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  try{return JSON.stringify(JSON.parse(fenced?fenced[1]:raw),null,2);}catch{return raw;}
}
function el(tag,text,cls){const n=document.createElement(tag);if(cls)n.className=cls;n.textContent=text;return n;}

function showObjects(card,objects){
  const list=card.querySelector('.objects'),overlay=card.querySelector('.boxes'),note=card.querySelector('.callout');
  let selection=-1;const handles=[];
  function toggle(index){
    selection=selection===index?-1:index;
    handles.forEach(([box,row],i)=>{for(const button of [box,row])button.setAttribute('aria-pressed',String(i===selection));});
    note.hidden=selection<0;
    note.classList.toggle('long',selection>=0&&objects[selection].caption.length>160);
    if(selection>=0){const o=objects[selection];note.textContent=(selection+1)+' · '+o.caption+' — '+distance(o);}
  }
  // Small boxes sit above large background boxes so both remain selectable.
  const areas=objects.map(o=>(o.box[2]-o.box[0])*(o.box[3]-o.box[1]));
  objects.forEach((o,i)=>{
    const [x0,y0,x1,y1]=o.box;
    const box=el('button','','box'),row=el('button','','object-row');
    for(const button of [box,row]){button.type='button';button.style.setProperty('--mark',colors[i]);button.onclick=()=>toggle(i);button.setAttribute('aria-pressed','false');}
    box.setAttribute('aria-label',(i+1)+'. '+o.name+' · '+o.caption+' · '+distance(o));
    Object.assign(box.style,{left:x0/10+'%',top:y0/10+'%',width:(x1-x0)/10+'%',height:(y1-y0)/10+'%',zIndex:String(1+areas.filter(a=>a>areas[i]).length)});
    box.append(el('span',(i+1)+' · '+o.name+(o.distance_m!=null?' · ~'+Number(o.distance_m.toPrecision(2))+' m':'')));overlay.append(box);
    const body=document.createElement('span');body.append(el('b',o.name),el('small',o.caption),el('i',distance(o)));
    row.append(el('span',String(i+1),'key'),body);const li=document.createElement('li');li.append(row);list.append(li);
    handles.push([box,row]);
  });
  note.style.zIndex=String(objects.length+2);
}

function display(rec,prepend=false){
  const previous=cards.get(rec.id),card=$('card').content.firstElementChild.cloneNode(true);
  const localURL=previous?.url||URL.createObjectURL(rec.photo);
  if(previous)previous.card.replaceWith(card);else if(prepend)gallery.prepend(card);else gallery.append(card);
  cards.set(rec.id,{card,url:localURL});$('empty').hidden=true;
  const q=s=>card.querySelector(s),result=rec.result,working=pending.has(rec.id);
  const stamp=new Date(rec.at);q('.stamp').textContent=stamp.toLocaleString(undefined,{dateStyle:'medium',timeStyle:'medium'});
  const words=result?.max_words??rec.maxWords;
  q('.model-name').textContent=[labels[rec.model],words?'≤ '+words+' words':'',result?.provider,result?.elapsed_ms!=null?(result.elapsed_ms/1000).toFixed(1)+' s':''].filter(Boolean).join(' · ');
  q('.still').src=localURL;q('.still').loading='lazy';
  for(const selector of ['.scene','.objects','.callout'])q(selector).lang=result?.language??rec.language??'de';
  q('.scene').textContent=result?.scene||'';q('.still').alt=result?.scene||'Captured photo';
  const done=!!result?.scene;
  q('.progress').textContent=working?'Analyzing this photo…':rec.error||(done?(result.omitted?result.omitted+' invalid object annotation(s) omitted.':result.objects.length?'':'No objects were localized.'):'Analysis interrupted. Retry this photo.');
  q('.objects-title').hidden=!result?.objects?.length;
  if(result?.objects?.length)showObjects(card,result.objects);
  addSpatial(q('.photo'),q('.notes'),result);
  q('.raw').hidden=!result?.raw;if(result?.raw)q('pre').textContent=rawText(result.raw);
  q('.download').hidden=!rec.exported;q('.download').onclick=()=>fileDownload(rec.exported,filename(rec));
  if(rec.exported&&navigator.canShare){
    const file=new File([rec.exported],filename(rec),{type:'image/jpeg'});
    if(navigator.canShare({files:[file]})){q('.share').hidden=false;q('.share').onclick=async()=>{
      try{await navigator.share({files:[file]});}catch(e){if(e.name!=='AbortError')tell('Sharing unavailable. Download the image instead.');}
    };}
  }
  q('.retry').hidden=working||(done&&!!rec.exported);q('.retry').onclick=()=>analyze(rec);
  if(done&&!working){
    const again=q('.redescribe');again.dataset.language=result.language??rec.language??'de';again.dataset.words=words==null?'':String(words);again.dataset.domain=rec.spatialDomain??(result.spatial?.domain||'off');
    updateRedescribe(again);again.onclick=()=>capture(rec.photo,rec.model,selectedWords());
  }
  q('.remove').disabled=working;q('.remove').onclick=async()=>{
    try{await deletePhoto(rec.id);}catch(e){if(rec.saved){tell('Could not remove this photo from device storage.');return;}}
    card.remove();URL.revokeObjectURL(localURL);cards.delete(rec.id);$('empty').hidden=cards.size!==0;
  };
}
async function persist(rec){
  try{await savePhoto({...rec,saved:true});rec.saved=true;return true;}
  catch{return false;}
}
async function capture(photo,model,maxWords){
  if(pending.size>=2){tell('Two photos are being analyzed. Try again in a moment.');return;}
  const at=new Date().toISOString(),id=at+'_'+crypto.randomUUID();
  const rec={at,id,model,photo,maxWords,language:$('caption-language').value,spatialDomain:domain.value};display(rec,true);await analyze(rec);
}
async function analyze(rec){
  if(pending.has(rec.id)||pending.size>=2){tell('Wait for a current analysis to finish.');return;}
  pending.add(rec.id);delete rec.error;display(rec);controls();tell('Photo captured. Results appear in your history.');
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),75000);
  try{
    await persist(rec);
    if(!rec.result?.scene){
      const params=new URLSearchParams({model:rec.model,language:rec.language??'de',max_words:String(rec.maxWords??20),spatial:rec.spatialDomain??'indoor'});
      const response=await fetch('/camera-captions/analyze?'+params,{method:'POST',headers:{'Content-Type':'image/jpeg'},body:rec.photo,signal:controller.signal});
      if(!response.headers.get('content-type')?.includes('application/json'))throw Error('The server is unavailable (HTTP '+response.status+'). Retry this photo.');
      const body=await response.json();rec.result=body;
      if(!response.ok)throw Error(body.error||'Analysis failed. Retry this photo.');
    }
    rec.exported=await annotated(rec.photo,rec.result);
  }catch(e){rec.error=e.name==='AbortError'?'The provider timed out. Retry this photo.':e.message;}
  finally{
    clearTimeout(timer);const saved=await persist(rec);pending.delete(rec.id);display(rec);controls();
    tell(!saved?'Device storage unavailable. Download to keep this photo.':rec.error?'Photo kept. You can retry it in the history.':'Captioned photo saved to this device.');
  }
}
async function loadPage(){
  if(gettingPage)return;gettingPage=true;
  try{const page=await olderPhotos(historyCursor,4);for(const rec of page.photos){if(!cards.has(rec.id))display(rec);historyCursor=rec.id;}$('more').hidden=!page.more;}
  catch{tell('Device storage unavailable. You can still download photos from this session.');}
  finally{gettingPage=false;}
}
$('more').onclick=loadPage;controls();void loadPage();autoPreview();

void installCircle({video,selectedWords,frontFacing:()=>facing==='user',readyCamera:async()=>{
  if(!stream && !opening){rememberCamera(true);await startCamera();}
  const until=performance.now()+12000;
  while((opening || (stream && video.readyState<2)) && performance.now()<until){
    await new Promise(resolve=>setTimeout(resolve,60));
  }
  if(!stream || video.readyState<2)throw Error('Camera unavailable. Allow camera access and start the scan again.');
}});
