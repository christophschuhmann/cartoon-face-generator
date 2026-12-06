import {attachMemory} from './live-memory.js?v=3';
import {Companion} from './companion.js';
import {attachPetting} from './avatar-petting.js';
import {RoboClient} from './client.js?v=inkling-barge-3';
import {BrowserBuddy} from './buddy-browser.js?v=six-2';
import {createDeskRobotRig} from './desk-robot3d.js';
import {AvatarActions} from './avatar-actions.js';

import {MobilePlay} from './mobile/play.js';

const play=new MobilePlay(null,false);
const $ = id => document.getElementById(id);
const rig = createDeskRobotRig($('avatar')), actions = new AvatarActions();
const engine=$('live-model');
const requestedEngine = new URLSearchParams(location.search).get('engine');
function validEngine(value){return ['inkling','gemini'].includes(value);}
let savedEngine;
try {savedEngine=localStorage.getItem('robby.web.voiceEngine.v2');} catch {}
engine.value=validEngine(requestedEngine)?requestedEngine:validEngine(savedEngine)?savedEngine:'inkling';
const inkling=()=>engine.value==='inkling';
const buddyMode=()=>box.checked;
const box = $('buddy-mode'), call = $('call'), interrupt = $('interrupt');
const language=$('wake-language');
try {
  box.checked=localStorage.getItem('robby.live.wakeEnabled.v2')!=='false';
  const saved=localStorage.getItem('robby.live.wakeLanguage');
  language.value=['en','de-v2'].includes(saved)?saved:'de';
} catch {}
const germanWake=()=>language.value!=='en';
let ready = false, starting = false, lastError = '', line = {}, wakeText = '', wakeState = 'waiting';
let resetting = false, classicReply = null, activeReply = null;
let spoken = false, lastFrame = 0, wake, seriousTurn = false;
const quietExpressions=new Set(['sadness','grief','sympathy','empathic_pain','distress','fear','concern']);
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let userWords='',robbyWords='';
const companion=new Companion($('comp-settings'),{changed:()=>{if(client.ws){client.stop();update();$('activity').textContent='Einstellung gespeichert. Bitte Gespräch neu starten.';}},
  send:m=>client.send(m),canSendVideo:()=>ready && !inkling() && !!client.stream && (!buddyMode()||wakeState==='recording')});
const pet=attachPetting({element:$('avatar'),rig,actions,onPet:r=>{
  if(!ready)return false;
  client.send(inkling()?'avatar:'+JSON.stringify({event:'petted',duration_ms:r.duration_ms}):'pet-stroke');return true;
}});
function update() {
  const provider=inkling()?'Inkling':'Gemini';
  $('engine-detail').textContent=inkling()?'Inkling 2 Mini antwortet über OpenRouter. Robbys Mira-Stimme wird hier mit Humaneness Small 1.1 Alpha erzeugt. Alle 800 ms wählt der Server eine von vier Fortsetzungen.':'Gemini hört und spricht über die Google Live API.';
  const hasMic = !!client.stream, active = !!client.ws;
  let state = 'off', text = 'Mikrofon aus';
  if (lastError) { state='error'; text=lastError; }
  else if (starting || (active && !ready)) { state='loading'; text='Verbindung zu '+provider+' wird aufgebaut …'; }
  else if (ready && !hasMic) { text='Textgespräch · Mikrofon aus'; }
  else if (ready && buddyMode()) { state=wakeState; text=wakeText || 'Lokale Wakewords werden geladen …'; }
  else if (ready) { state='open'; text=inkling()?'Live · Robby hört zu':'Live · Mikrofon streamt zu Gemini'; }
  if (spoken && ready && state !== 'recording') {state='speaking';text='Robby spricht';}
  $('status').textContent=text; $('lamp').dataset.state=state;
  call.disabled=starting||resetting; box.disabled=call.disabled; engine.disabled=call.disabled;
  language.disabled=call.disabled;$('wake-language-label').hidden=!buddyMode();
  $('wake-discard').hidden=!(hasMic&&buddyMode()&&wakeState==='recording');
  call.textContent=hasMic?'Gespräch beenden':active?'Mikrofon einschalten':'Gespräch starten';
  interrupt.disabled=!(spoken || inkling() && activeReply!==null);
  $('guide').textContent=buddyMode()?
    germanWake()?'„Gespräch starten“ antippen und das Mikrofon erlauben. Sobald „Warte auf Hey Robby“ erscheint, sag „Hey Robby“. Bei rotem Licht sprich deine Frage. '+(language.value==='de-v2'?'„Los bitte“ sendet die Aufnahme.':'„Los bitte“ oder „Go please“ sendet. „Stop Robby“, „Stop bitte“ oder „Stop please“ verwirft die Aufnahme oder unterbricht Robbys Antwort.')+' Bis zum Senden bleibt die Aufnahme auf deinem Gerät.':
    '„Hey Buddy“ sagen und auf das rote Licht warten. Dann sprechen. „Go Buddy“ sendet die Aufnahme, „Stop Buddy“ verwirft sie. Während Robby spricht, stoppt „Stop Buddy“ die Antwort.'+(inkling()?' Mit „Hey Buddy“ kannst du direkt eine neue Frage aufnehmen.':''):
    (inkling()?'Sag „Stopp“ für Ruhe oder sprich mit einer neuen Frage dazwischen. Robby übermittelt die Frage nach einer kurzen Sprechpause als Text an Inkling.':'Das Mikrofon streamt Sprache und Raumgeräusche an Gemini. Sprich dazwischen, um Robby zu unterbrechen.')+' „Gespräch beenden“ schaltet das Mikrofon aus.';

}
function addText(role,text) {
  if (!text) return;
  $('empty').hidden=true;
  if (!line[role]) {
    const row=document.createElement('li'), speaker=document.createElement('strong');
    row.dataset.role=role;
    speaker.textContent=role==='user'?'Du':'Robby';
    const body=document.createElement('span'); row.append(speaker,body); $('turns').append(row);
    line[role]=body;
    while ($('turns').children.length>80) $('turns').firstElementChild.remove();
  }
  line[role].append(document.createTextNode(text));
  $('turns').scrollTop=$('turns').scrollHeight;
}
function message(m) {
  if(m.type==='profile_offer')companion.suggest(m.name);
  if(m.type==='transcript'){if(m.role==='user'){userWords+=m.text;companion.heard(userWords);}else robbyWords+=m.text;}
  if(m.type==='endpoint'&&m.transcript){userWords=m.transcript;companion.heard(userWords,true);}
  if(m.type==='user_turn'&&m.text)userWords=m.text;
  if(m.type==='reply'&&m.text)robbyWords=m.text;
  if(m.type==='turn_done'){companion.turn(userWords,robbyWords);userWords=robbyWords='';}
  if(m.type==='barge'){userWords=robbyWords='';companion.clearIntroduction();}
  if(m.type==='endpoint' || m.type==='transcript' && m.role==='user'){actions.touch();seriousTurn=false;}
  if((m.steps || m.avatar_actions)?.some(s=>s.kind==='emotion' && quietExpressions.has(s.emotion))) seriousTurn=true;
  if (m.type==='memory_status') memory.status(m);
  if (m.type==='memory_recall') $('memory-used').textContent=m.titles?.length?'Zuletzt abgerufen · '+m.titles.join(', '):'Letzte Suche ohne Treffer.';
  if (m.type==='live_ready' || inkling() && m.type==='ready') {
    ready=true;lastError='';wake.sync();client.send('avatar-events:'+JSON.stringify(play.snapshot()));update();
  }
  if (inkling()) {
    if(m.type==='latency_start'){activeReply=m.reply_id;update();}
    if(m.type==='reply_cancelled' && activeReply===m.reply_id){client.stopAudio();activeReply=null;update();}
    if(m.type==='barge' || m.type==='turn_done'){activeReply=null;update();}
    if (m.type==='endpoint' && m.transcript) {delete line.user;addText('user',m.transcript);delete line.user;}
    if (m.type==='reply' && m.text) {
      if(classicReply!==m.reply_id || !line.robby){delete line.robby;addText('robby',m.text);classicReply=m.reply_id;}
      else line.robby.textContent=m.text;
      actions.bindRequested(m.reply_id,m.avatar_action_id);
      if(!actions.hasRequested(m.avatar_action_id)) actions.set(m.reply_id,m.avatar_actions,m.performance,m.avatar_event?'optional':'reply');
      if(m.sources?.length) message({type:'lookup',sources:m.sources});
    }
    if(m.type==='avatar_action' && actions.request(m.action_id,m.steps,performance.now(),{waitForAudio:m.wait_for_audio===true}))
      $('activity').textContent='Animation · '+m.steps.map(step=>step.emotion||step.kind).join(' → ');
    if(m.type==='speech_recovery') $('speech-retry').hidden=!m.available;
    if(m.type==='service_status'||m.type==='busy') $('activity').textContent=m.text;
    if(m.type==='pipeline_metrics' && m.metrics?.llm_actual_provider)
      $('context-info').textContent='Letzte Antwort über '+m.metrics.llm_actual_provider+'.';
  }
  if (m.type==='user_turn') {
    const last=$('turns').lastElementChild;
    if (m.turn_key && last?.dataset.turnKey===m.turn_key) last.querySelector('span').textContent=m.text;
    else {
      delete line.user;addText('user',m.text);delete line.user;
      if (m.turn_key) $('turns').lastElementChild.dataset.turnKey=m.turn_key;
    }
  }
  if (m.type==='transcript') addText(m.role,m.text);
  if (m.type==='turn_done' || m.type==='barge') {actions.finishSpeech();line={};classicReply=null;}
  if (m.type==='buddy_wake') wake.message(m);
  if (m.type==='action') {
    actions.touch();
    const scheduled=actions.play(m.steps,'requested');
    const names=m.steps.map(s=>s.emotion || ({spin:'Drehung',somersault:'Salto',grimace:'Grimasse'}[s.kind]||s.kind));
    $('activity').textContent=scheduled?'Animation · '+names.join(' → '):'Animation momentan belegt.';
    client.send('action-result:'+JSON.stringify({id:m.id,scheduled}));
  }
  if (m.type==='lookup') {
    $('activity').textContent='Quellen · ';
    for (const s of m.sources) {
      try {
        const url=new URL(s.url);
        if (url.protocol!=='https:') continue;
        const a=document.createElement('a');a.href=url.href;a.rel='noopener noreferrer';a.target='_blank';
        a.textContent=[s.publisher,s.title].filter(Boolean).join(' · ')||url.hostname;$('activity').append(a);
      } catch {}
    }
  }
  if (m.type==='error') {lastError=m.error||m.text;update();}
  if (m.type==='notice') $('activity').textContent=m.text;
}
const client = new RoboClient({
  socketPath:()=>'/desk-robot/'+engine.value+'/ws?mode='+(buddyMode()?'buddy':'open')+'&memory=1',
  wakeEcho:()=>inkling(),
  localMic:x=>{if(!ready)return true;companion.mic(x,!spoken && (!buddyMode()||wakeState==='recording'));return buddyMode() && wake.audio(x);},
  canInterrupt:()=>inkling() && activeReply!==null,
  interruptForWake:()=>{if(spoken || activeReply!==null)interruptReply();},
  playing:flag=>{spoken=flag;update();},
  connection:async on=>{
    if(on){
      play.resetTurn();seriousTurn=false;
      const ws=client.ws,extra=await companion.handshake(!inkling());if(ws!==client.ws)return;
      const settings=memory.handshake();
      if(inkling()){
        companion.notify();
        for(const command of ['wake:off','identity:off','identity:open:on','identity:focus:enabled:off',
          'identity:background-filter:off','reply:quick:off','buddy:'+(buddyMode()?'on':'off')]) client.send(command);
        client.send('memory:'+JSON.stringify({...settings,action:'configure'}));
      }else client.send(JSON.stringify({...settings,...extra}));
    }else{companion.stop();userWords=robbyWords='';ready=false;line={};classicReply=null;activeReply=null;wake.setEnabled(false);wakeText='';$('speech-retry').hidden=true;}
    update();
  },
  microphone:on=>{if(on)void companion.startCamera(false,!inkling());else companion.stopCamera();update();},message
});
wake = new BrowserBuddy(client,(text,state)=>{
  wakeState=state;
  const german=germanWake();
  wakeText=({loading:'Wakewords werden lokal geladen …',waiting:german?'Warte auf Hey Robby':'Warte lokal auf „Hey Buddy“',
    recording:german?(language.value==='de-v2'?'Aufnahme läuft · „Los bitte“ zum Senden':'Aufnahme läuft · „Los bitte“ sendet, „Stop Robby“ verwirft'):'Aufnahme läuft · „Go Buddy“ sendet, „Stop Buddy“ verwirft',
    processing:'Aufnahme wird übermittelt …'})[state]||text;
  if (text.includes('say “Go Buddy” again') || text.includes('repeat Go Buddy'))wakeText=german?'Aufnahme bleibt erhalten · „Los bitte“ noch einmal sagen':'Aufnahme bleibt erhalten · bitte „Go Buddy“ noch einmal sagen';
  if (text.startsWith('Stopped')) wakeText=german?'Verworfen · warte auf Hey Robby':'Verworfen · warte auf „Hey Buddy“';
  if(german && text.startsWith('Recording reached'))wakeText='Aufnahme nach 60 Sekunden verworfen · warte auf Hey Robby';
  update();
});
async function start(withMic) {
  window.dispatchEvent(new Event('robby-live-start'));
  starting=true;lastError='';update();
  if (buddyMode() && withMic && !wake.enabled) wake.setEnabled(true,language.value);
  try {await companion.library;await client.start(withMic);}
  catch(e) {lastError=e.message;wake.setEnabled(false);}
  finally {starting=false;update();}
}
const memory = attachMemory(async apply=>{
  if(resetting)throw Error('Das Gespräch wird gerade zurückgesetzt.');
  resetting=true;update();
  const socket=client.ws, active=!!socket, withMic=!!client.stream;
  const closed=socket && socket.readyState!==WebSocket.CLOSED ? new Promise(resolve=>{
    const timeout=setTimeout(resolve,2000);
    socket.addEventListener('close',()=>{clearTimeout(timeout);resolve();},{once:true});
  }) : Promise.resolve();
  try {
    window.dispatchEvent(new Event('robby-live-start'));
    client.stop();actions.clear();play.clear();line={};spoken=false;lastError='';
    $('turns').replaceChildren();$('empty').hidden=false;$('message').value='';
    $('activity').textContent='';$('context-info').textContent='';$('memory-used').textContent='';
    await apply();await closed;
    if(active)await start(withMic);
  } finally {resetting=false;update();}
});
window.addEventListener('robby-classic-start',()=>{client.stop();update();});
call.onclick=()=>{if(client.stream){client.stop();update();}else void start(true);};
$('speech-retry').onclick=()=>client.send('retry:speech');
function interruptReply(){
  if(inkling() && activeReply!==null){
    client.cancelledReplies.add(activeReply);
    client.send('interrupt:'+activeReply);
  }else client.send('interrupt');
  client.stopAudio();
}
interrupt.onclick=interruptReply;
$('wake-discard').onclick=()=>wake.discard();
box.onchange=language.onchange=engine.onchange=async e=>{
  const withMic=!!client.stream, active=!!client.ws;
  if (active) {
    const ws=client.ws;
    const closed=new Promise(resolve=>{const timer=setTimeout(resolve,2000);ws.addEventListener('close',()=>{clearTimeout(timer);resolve();},{once:true});});
    starting=true;client.stop();update();await closed;starting=false;
  }
  try {localStorage.setItem('robby.live.wakeEnabled.v2',String(box.checked));localStorage.setItem('robby.live.wakeLanguage',language.value);if(e.target===engine)localStorage.setItem('robby.web.voiceEngine.v2',engine.value);} catch {}
  lastError='';update();
  if(e.target===engine) {line={};actions.clear();}
  if(active){$('activity').textContent='Neues Gespräch mit '+engine.selectedOptions[0].textContent+'.';await start(withMic);}
};
$('typing').onsubmit=async e=>{
  e.preventDefault();const input=$('message'),text=input.value.trim();if(!text||starting||resetting)return;
  if (!client.ws) await start(false);
  if (client.ws?.readyState!==WebSocket.OPEN) return;
  line={};lastError='';seriousTurn=false;actions.touch();update();addText('user',text);companion.clearIntroduction();userWords=text;input.value='';client.send('text:'+text);
};
// Expose the same audio and animation diagnostics as the classic demo.
window.robo=client; window.robotFace={rig,actions,recentTurns:()=>Array.from($('turns').children).slice(-2).map(row=>({
  role:row.dataset.role==='user'?'user':'assistant',content:row.querySelector('span').textContent.slice(-1000)
}))};
window.buddyWakeDiagnostics=()=>wake.history.slice();
function render(now){
  const position=spoken && client.ctx?.state==='running'?client.clock.position(now):null;
  if(position && seriousTurn) play.soberReply=position.id;
  if(ready && !document.hidden && !reduced.matches) play.trySpin(actions,position,now);
  let frame=actions.frame(now,rig.idlePose(),{position,busy:spoken,reduced:reduced.matches,hidden:document.hidden});
  const touch=pet.frame(now,frame.pose,reduced.matches);if(touch)frame={...frame,pose:touch.pose,motion:{...frame.motion,tilt:(frame.motion.tilt||0)+touch.motion.tilt}};
  rig.update({...frame.controls,gazeTarget:companion.localGaze.tracker.read(now),pose:frame.pose,actionMotion:frame.motion,actionEyes:frame.eyes,
    audioLevel:Math.min(1,client.level()*5)},now-lastFrame,now);
  if(!document.hidden && play.observe(actions.queue[0],now,reduced.matches) && ready)client.send('avatar-events:'+JSON.stringify(play.snapshot()));
  lastFrame=now;requestAnimationFrame(render);
}
document.addEventListener('visibilitychange',()=>{if(document.hidden)companion.stopCamera();else if(client.stream)void companion.startCamera(false,!inkling());});
addEventListener('pagehide',()=>{wake.setEnabled(false);client.stop();});
update();requestAnimationFrame(render);
