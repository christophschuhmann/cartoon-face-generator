import {RoboClient, WORKLET} from '../client.js';
import {createDeskRobotRig} from '../desk-robot3d.js';
import {AvatarActions} from '../avatar-actions.js';
import {Companion} from '../companion.js';
import {attachPetting} from '../avatar-petting.js';
import {VoiceLabCapture} from '../roboteur-capture.js';
import {startSpeakers, resetSpeaker, speakerEvent} from './speakers.js';
import {MobilePlay} from './play.js';

const $ = id => document.getElementById(id);
const sheet = $('sheet'), talk = $('speak'), native = window.RobbyVault;
const defaults = {mode:'hold', route:'live', labVoice:'', enabled:true, knowledge_budget:25000, compress_at:5000, hops:1};
let prefs = {...defaults, ...JSON.parse(localStorage.getItem('robby.mobile.settings') || '{}')};
const isLab = () => prefs.route==='roboteur';
const labCapture = new VoiceLabCapture();
let labSampleRate=48000;
let cap = localStorage.getItem('robby.mobile.cap');
if (!cap) {
  cap = Array.from(crypto.getRandomValues(new Uint8Array(32)), b => b.toString(16).padStart(2,'0')).join('');
  localStorage.setItem('robby.mobile.cap', cap);
}
for (const id of ['googleKey','routerKey']) if (native) $(id).value=native.read(id) || '';
$('keyNote').textContent = native ? 'Eigene Schlüssel werden auf diesem Gerät verschlüsselt gespeichert. Leeren und „Fertig“ entfernt sie.' : 'Eigene Schlüssel gelten für diese geöffnete Seite und verfallen beim Neuladen.';
const rig = createDeskRobotRig($('avatar')), actions = new AvatarActions();
const play = new MobilePlay(localStorage, prefs.enabled);
let seriousTurn = false;
const quietExpressions = new Set(['sadness','grief','sympathy','empathic_pain','distress','fear','concern']);
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let lastFrame=0, ready=false, active=false, playing=false, busy=false, error='', version=0;
let capture=null, pending=null, readyTimer, pressed=null, liveBacklog=[];
let userWords='',robbyWords='',holdFrame=null;
const companion=new Companion($('comp-settings'),{changed:()=>shutdown(),send:m=>client.send(m),
  canSendVideo:()=>!isLab() && active && ready && prefs.mode==='live'});
const pet=attachPetting({element:$('avatar'),rig,actions,allowed:()=>!sheet.open,
  onPet:()=>{if(ready && !isLab()){client.send('pet-stroke');return true;}return false;}});
function needsPermission(){
  if(!native || native.hasMicrophone())return false;
  native.requestMicrophone(prefs.mode==='live');
  return true;
}
window.robbyPermission=(ok,live)=>{
  if(document.hidden||sheet.open)return;
  if(ok && live && prefs.mode==='live' && !active){void toggleLive();return;}
  error=ok?'Mikrofon bereit. Jetzt zum Sprechen gedrückt halten.':'Mikrofonzugriff fehlt. Bitte in den Android-App-Einstellungen erlauben.';
  draw();
};
function draw() {
  const live=prefs.mode==='live';
  const state=error?'error':(capture?.stream||live&&active&&ready)?'record':busy?'busy':'idle';
  document.body.dataset.state=state;
  $('statusText').textContent=error || (capture ? (capture.stream?'Ich höre zu':'Mikrofon wird geöffnet …') :
    playing?'Robby spricht':busy?'Robby antwortet …':active?(ready?'Ich höre zu':'Verbindung wird aufgebaut …'):'Bereit');
  $('buttonText').textContent=live?(active?'Gespräch beenden':'Live-Gespräch starten'):(capture?'Loslassen zum Senden':'Zum Sprechen halten');
  $('hint').textContent=live?(active?'Antippen schaltet das Mikrofon aus.':'Antippen öffnet das Mikrofon.'):'Loslassen, um zu senden.';
  talk.setAttribute('aria-label',$('buttonText').textContent);
  if(live)talk.setAttribute('aria-pressed',String(active));else talk.removeAttribute('aria-pressed');
}
function render(now) {
  if(!document.hidden && !sheet.open && now-lastFrame>=32){
    const position = playing && client.ctx?.state==='running' ? client.clock.position(now) : null;
    if (position && seriousTurn) play.soberReply = position.id;
    if (!capture && !reduced.matches) play.trySpin(actions,position,now);
    let f=actions.frame(now,rig.idlePose(),{busy:playing||!!capture||busy,reduced:reduced.matches,hidden:false});
    const touch=pet.frame(now,f.pose,reduced.matches);if(touch)f={...f,pose:touch.pose,motion:{...f.motion,tilt:(f.motion.tilt||0)+touch.motion.tilt}};
    rig.update({...f.controls,gazeTarget:companion.localGaze.tracker.read(now),pose:f.pose,actionMotion:f.motion,actionEyes:f.eyes,audioLevel:Math.min(1,client.level()*5)},Math.min(now-lastFrame,100),now);
    if (play.observe(actions.queue[0],now,reduced.matches) && ready) sendActions();
    lastFrame=now;
  }
  requestAnimationFrame(render);
}
function sendActions(){ if(!isLab())client.send('avatar-events:'+JSON.stringify(play.snapshot())); }
function packets(blocks) {
  // At most 0.5 s per wire packet; retain the final partial group.
  for(let i=0;i<blocks.length;i+=25){
    const group=blocks.slice(i,i+25), n=group.reduce((sum,b)=>sum+b.length,0);
    const buf=new ArrayBuffer(8+2*n), out=new Int16Array(buf,8);
    new DataView(buf).setInt32(4,-1,true);
    let at=0;
    for(const block of group)for(const x of block)out[at++]=Math.max(-32768,Math.min(32767,Math.round(x*32767)));
    client.ws.send(buf);
  }
}
function submit() {
  if(!pending || !ready || client.ws?.readyState!==1)return;
  client.send('buddy:browser:begin');if(holdFrame)client.send('camera-frame:'+holdFrame);holdFrame=null;packets(pending);pending=null;
  client.send('buddy:browser:go');busy=true;draw();
}
const client = new RoboClient({
  playbackReserve:.035,
  socketPath:()=>`/desk-robot/${isLab()?'roboteur':'mobile'}/ws?mode=${prefs.mode==='live'?'open':'buddy'}${isLab()?'&profiles=1':''}`,
  outputRate:()=>isLab()?labSampleRate:24000,
  pairedCapture:()=>isLab() && prefs.mode==='live',
  pairedMic:(mic,ref)=>{
    if(!ready || client.ws?.readyState!==WebSocket.OPEN)return;
    labCapture.feed(client.ws,mic,ref);
    client.sentMicSamples+=mic.length;
  },
  input:reading=>{if(active && !playing && reading.rms>.012) actions.touch();},
  localMic:x=>{
    if(!active)return true;
    companion.mic(x,!playing);
    if(!ready){if(liveBacklog.length<200)liveBacklog.push(x);return true;}
    return false;
  },
  connection:async up=>{
    if(up) {
      play.resetTurn(); seriousTurn=false;
      if(isLab()){
        labCapture.reset();
        try {startSpeakers(client);}
        catch(e){shutdown();error=e.message;draw();return;}
      }
      else {
        const ws=client.ws;const extra=await companion.handshake(prefs.mode==='live'||prefs.route==='live');
        if(client.ws!==ws)return;
        client.send(JSON.stringify({...extra,knowledge_budget:prefs.knowledge_budget,type:'memory_init',avatar_events:play.snapshot(),capability:cap,enabled:prefs.enabled,compress_at:prefs.compress_at,
          hops:prefs.hops,route:prefs.mode==='live'?'live':prefs.route,google_key:$('googleKey').value.trim(),router_key:$('routerKey').value.trim()}));
      }
      clearTimeout(readyTimer);
      readyTimer=setTimeout(()=>{if(!ready){shutdown();error='Keine Verbindung. Bitte erneut versuchen.';draw();}},18000);
    } else {
      resetSpeaker();companion.stop();userWords=robbyWords='';
      if((active||pending||busy||capture) && !error)error='Verbindung beendet. Bitte erneut versuchen.';
      clearTimeout(readyTimer);ready=false;active=busy=playing=false;pending=null;liveBacklog=[];discard();draw();
    }
  },
  playing:on=>{playing=on;draw();},
  message:m=>{
    if(isLab())speakerEvent(m,prefs.mode==='live');
    if(isLab() && m.type==='live_ready'){
      if(!m.speaker_memory || (prefs.mode==='live' && !m.active_speaker_barge_in)){
        shutdown();error='Sprechererkennung bei Roboteur derzeit nicht verfügbar.';draw();return;
      }
      labSampleRate=m.sample_rate;
      if(prefs.labVoice && prefs.labVoice!==m.voice){
        if(m.voices?.some(v=>v.id===prefs.labVoice && v.status==='ready'))client.send('roboteur:voice:'+prefs.labVoice);
        else {shutdown();error='Diese Roboteur-Stimme ist nicht verfügbar. Bitte eine andere wählen.';draw();return;}
      }
    }
    if(isLab() && m.type==='roboteur_voice' && m.unavailable){shutdown();error='Stimme derzeit nicht verfügbar.';draw();return;}
    if(isLab() && m.type==='roboteur_turn')busy=true;
    if(m.type==='live_ready'){clearTimeout(readyTimer);ready=true;sendActions();if(active&&liveBacklog.length)packets(liveBacklog);liveBacklog=[];submit();}
    if(m.type==='profile_offer')companion.suggest(m.name);
    if(!isLab() && m.type==='transcript'){if(m.role==='user'){userWords+=m.text;companion.heard(userWords);}else robbyWords+=m.text;}
    if(!isLab() && m.type==='turn_done'){companion.turn(userWords,robbyWords);userWords=robbyWords='';}
    if(m.type==='barge'){userWords=robbyWords='';companion.clearIntroduction();}
    if(m.type==='turn_done'||m.type==='barge')busy=false;
    if(m.type==='error'){error=m.error || m.text || 'Die Sprachanfrage ist fehlgeschlagen.';busy=false;}
    if(m.type==='notice')error=m.text;
    if(m.type==='memory_status'&&m.state==='error')$('feedback').textContent='Der letzte Gedächtnisabgleich ist fehlgeschlagen.';
    if(m.type==='user_turn' || m.type==='transcript' && m.role==='user'){actions.touch();seriousTurn=false;}
    if(m.type==='action'){
      if(m.steps.some(s=>s.kind==='emotion' && quietExpressions.has(s.emotion))) seriousTurn=true;
      if(actions.queue[0]?.source==='monologue')actions.clear();
      actions.touch();const scheduled=actions.play(m.steps,'requested');
      if(!isLab())client.send('action-result:'+JSON.stringify({id:m.id,scheduled}));
    }
    draw();
  }
});
function releaseHardware(c) {
  if(!c)return;
  clearTimeout(c.limit);
  c.stream?.getTracks().forEach(t=>t.stop());
  if(c.worklet){c.worklet.port.onmessage=null;c.worklet.disconnect();}
  c.source?.disconnect();c.gain?.disconnect();
  if(c.ctx?.state!=='closed')c.ctx?.close().catch(()=>{});
}
function discard() {const c=capture;capture=null;pressed=null;releaseHardware(c);}
function shutdown() {
  companion.stop();holdFrame=null;userWords=robbyWords='';version++;active=busy=playing=ready=false;pending=null;liveBacklog=[];discard();
  clearTimeout(readyTimer);client.stop();actions.clear();draw();
}
async function startHold() {
  if(capture || sheet.open || needsPermission())return;
  if(isLab() && ready && (busy||playing)){
    client.stopAudio();client.send('interrupt');busy=false;
  }else if(busy||playing||pending)shutdown();
  const id=version, c={blocks:[]};capture=c;error='';draw();
  try {
    // Unlock playback and request the microphone from this same user gesture.
    const connected=client.start(false);
    connected.catch(e=>{if(version===id){shutdown();error=e.message;draw();}});
    c.ctx=new AudioContext({latencyHint:'interactive'});
    const micPromise=navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true}});
    c.ctx.resume().catch(()=>{});
    const stream=await micPromise;
    if(capture!==c){stream.getTracks().forEach(t=>t.stop());return;}
    c.stream=stream;draw();if(!isLab())void companion.startCamera(false,prefs.route==='live');
    const url=URL.createObjectURL(new Blob([WORKLET],{type:'application/javascript'}));
    try{await c.ctx.audioWorklet.addModule(url);}finally{URL.revokeObjectURL(url);}
    if(capture!==c)return;
    c.source=c.ctx.createMediaStreamSource(stream);c.worklet=new AudioWorkletNode(c.ctx,'robo-mic');
    c.gain=c.ctx.createGain();c.gain.gain.value=0;c.source.connect(c.worklet).connect(c.gain).connect(c.ctx.destination);
    const limit=isLab()?18:60;
    c.worklet.port.onmessage=e=>{
      if(capture!==c)return;
      c.blocks.push(e.data.x);
      if(!isLab())companion.mic(e.data.x,!playing);
      if(c.blocks.length>=limit*50)finishHold();
    };
    c.limit=setTimeout(finishHold,limit*1000);
  }catch(e){if(capture===c){shutdown();error=e.name==='NotAllowedError'?'Bitte Mikrofonzugriff erlauben.':'Mikrofon konnte nicht geöffnet werden.';draw();}}
}
function finishHold() {
  const c=capture;if(!c)return;
  holdFrame=prefs.route==='live'&&companion.cfg.camera?companion.photo():null;companion.stopCamera();discard();
  if(c.blocks.length<5){shutdown();error='Zum Sprechen gedrückt halten, dann loslassen.';}
  else{pending=c.blocks;busy=true;submit();}
  draw();
}
async function toggleLive(){
  if(active){shutdown();return;}
  if(needsPermission())return;
  active=true;error='';draw();const id=version;
  try{await client.start(true);if(id===version && active && !isLab())void companion.startCamera();}catch(e){if(id===version){shutdown();error=e.name==='NotAllowedError'?'Bitte Mikrofonzugriff erlauben.':e.message;draw();}}
}
let lastPointerRelease=-Infinity;
talk.onpointerdown=e=>{
  if(prefs.mode!=='hold'||e.button!==0||pressed!==null)return;
  e.preventDefault();talk.setPointerCapture(e.pointerId);void startHold();pressed=e.pointerId;
};
talk.onpointerup=e=>{lastPointerRelease=performance.now();if(pressed===e.pointerId)finishHold();};
talk.onpointercancel=talk.onlostpointercapture=e=>{if(pressed===e.pointerId)shutdown();};
talk.oncontextmenu=e=>e.preventDefault();
talk.onclick=e=>{if(prefs.mode==='live')void toggleLive();else if(e.detail===0 && !keyboardUsed && performance.now()-lastPointerRelease>500){if(capture)finishHold();else void startHold();}};
let keyboardUsed=false;
talk.onkeydown=e=>{if(prefs.mode==='hold'&&[' ','Enter'].includes(e.key)){e.preventDefault();if(!e.repeat){keyboardUsed=true;void startHold();}}};
talk.onkeyup=e=>{if(keyboardUsed){e.preventDefault();finishHold();setTimeout(()=>keyboardUsed=false,0);}};
function preferencesForm(){
  document.querySelector('input[value="'+prefs.mode+'"]').checked=true;
  $('labVoice').value=prefs.labVoice;$('knowledge').value=prefs.knowledge_budget;$('route').value=prefs.route;$('memory').checked=prefs.enabled;$('threshold').value=prefs.compress_at;$('hops').value=prefs.hops;modeHelp();
}
function modeHelp(){
  const live=document.querySelector('[name=mode]:checked').value==='live';
  const route=$('route');
  for(const name of ['google','router'])route.querySelector(`option[value="${name}"]`).disabled=live;
  if(live && ['google','router'].includes(route.value))route.value='live';
  const lab=route.value==='roboteur';
  $('labOptions').hidden=!lab;
  $('personalOptions').hidden=lab;
  $('speakerPanel').open=false;
  $('modeHelp').textContent=live && lab?
    'Während Robby spricht, kannst du direkt dazwischenreden. Andere Stimmen werden dabei ausgeblendet. „Stopp Robby“ gilt für alle. Sobald Robby schweigt, kann jeder das Gespräch übernehmen.':live?'Das Mikrofon bleibt vom Start bis zum Beenden geöffnet. Du kannst Robby beim Sprechen unterbrechen.':
    lab?'Sprich bis zu 18 Sekunden. Loslassen sendet die Aufnahme, nach 18 Sekunden wird sie automatisch gesendet.':'Nur die Aufnahme zwischen Drücken und Loslassen wird gesendet.';
  $('routeHelp').textContent=lab?'Sag zum Kennenlernen zum Beispiel „Hallo, ich bin Anna“ und erzähl ein paar Sekunden weiter. Roboteur lernt Stimmen automatisch und speichert eigene Profile und Notizen auf dem Server. Kein API-Schlüssel nötig.':
    route.value==='router'?'¹ OpenRouter erzeugt den Text. Google erzeugt die Stimme.':route.value==='google'?'Hydrogen schreibt, Flash Lite spricht Satz für Satz.':'Robby hört und spricht direkt mit Gemini Live.';
}
document.querySelectorAll('[name=mode],#route').forEach(el=>el.onchange=modeHelp);
$('settings').onclick=()=>{shutdown();error='';draw();preferencesForm();$('feedback').textContent='';sheet.showModal();};
async function memoryApi(action,extra={}) {
  const r=await fetch('/desk-robot/api/memory',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({capability:cap,action,...extra})});
  if(!r.ok)throw Error('Das Gedächtnis ist gerade nicht erreichbar.');
  return r.json();
}
async function save(){
  const next={mode:document.querySelector('[name=mode]:checked').value,route:$('route').value,labVoice:$('labVoice').value,enabled:$('memory').checked,
    knowledge_budget:Number($('knowledge').value),compress_at:Number($('threshold').value),hops:Number($('hops').value)};
  try{
    if(prefs.enabled && !next.enabled)await memoryApi('invalidate');
    if(native)for(const id of ['googleKey','routerKey'])if(!native.write(id,$(id).value.trim()))throw Error('Schlüssel konnte nicht gespeichert werden.');
    if(prefs.enabled!==next.enabled)play.clear(next.enabled);
    localStorage.setItem('robby.mobile.settings',JSON.stringify(next));prefs=next;sheet.close();draw();
  }catch(e){$('feedback').textContent=e.message;}
}
$('save').onclick=$('close').onclick=save;
sheet.oncancel=e=>{e.preventDefault();void save();};
let searchSeq=0;
async function browse(){
  const seq=++searchSeq, query=$('query').value.trim();
  try{
    const {entries}=await memoryApi(query?'search':'list',{query});if(seq!==searchSeq)return;
    const box=$('entries');box.replaceChildren();
    if(!entries.length)box.textContent=query?'Kein passender Eintrag.':'Noch keine gespeicherten Einträge.';
    for(const r of entries){
      const el=document.createElement('details'),title=document.createElement('summary'),p=document.createElement('p');
      title.textContent=r.title;p.textContent=r.summary;el.append(title,p);box.append(el);
      el.ontoggle=async()=>{if(!el.open)return;try{
        const {entry}=await memoryApi('entry',{id:r.id});if(!entry)return;
        const related=[...new Set(Object.values(entry.facts||{}).map(f=>f.related).filter(Boolean))];
        p.textContent=[({routine:'Routine',person:'Person',preference:'Vorliebe',concept:'Thema',place:'Ort',event:'Ereignis',group:'Gruppe',object:'Gegenstand'})[entry.kind],entry.detail,'Suchwörter · '+entry.triggers.join(', '),related.length?'Verknüpft mit · '+related.join(', '):''].filter(Boolean).join('\n\n');
      }catch(e){p.textContent=e.message;}};
    }
  }catch(e){$('feedback').textContent=e.message;}
}
$('explore').onclick=()=>{const l=$('library');l.hidden=!l.hidden;$('explore').setAttribute('aria-expanded',String(!l.hidden));if(!l.hidden)void browse();};
let searchTimer;$('query').oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(browse,250);};
for(const [id,action,question] of [['clearHistory','clear_history','Gespräch neu beginnen und den bisherigen Verlauf löschen?'],['erase','reset','Alle gespeicherten Einträge und Gespräche endgültig löschen?']]){
  $(id).onclick=async()=>{if(!confirm(question))return;try{await memoryApi(action);play.clear();$('feedback').textContent=action==='reset'?'Gedächtnis gelöscht.':'Gespräch zurückgesetzt.';if(!$('library').hidden)await browse();}catch(e){$('feedback').textContent=e.message;}};
}
window.robbySuspend=shutdown;
window.robbyBack=()=>{if(sheet.open){void save();return true;}if(active||capture||busy||playing){shutdown();return true;}return false;};
// Android explicitly suspends capture on activity pause/stop. A system permission
// sheet can hide the WebView while its original getUserMedia call is still pending.
document.addEventListener('visibilitychange',()=>{if(document.hidden && !native)shutdown();});
addEventListener('pagehide',shutdown);
talk.disabled=false;draw();requestAnimationFrame(render);
