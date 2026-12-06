import {LocalGaze} from './local-gaze.js';
import {WORKLET} from './client.js';
// Device-scoped enrollment. Raw reference media leave this browser only when the
// participant has enabled profiles and opens a Gemini Live session.
const key='robby.companion.v1';
const read=()=>{try{return JSON.parse(localStorage.getItem(key))||{};}catch{return {};}};
const nameOK=n=>typeof n==='string' && /^[\p{L}][\p{L} .’'-]{0,47}$/u.test(n.trim());
const fresh=()=>({status:'unknown',name:null});
function encode(bytes){
  let s='';for(let i=0;i<bytes.length;i+=16000)s+=String.fromCharCode(...bytes.subarray(i,i+16000));
  return btoa(s);
}
function wav(x){
  const b=new ArrayBuffer(44+2*x.length),v=new DataView(b);
  const str=(i,s)=>[...s].forEach((c,j)=>v.setUint8(i+j,c.charCodeAt(0)));
  str(0,'RIFF');v.setUint32(4,b.byteLength-8,true);str(8,'WAVEfmt ');v.setUint32(16,16,true);
  v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true);v.setUint32(28,32000,true);
  v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,'data');v.setUint32(40,x.length*2,true);
  x.forEach((s,i)=>v.setInt16(44+2*i,Math.round(Math.max(-1,Math.min(1,s))*32767),true));
  return encode(new Uint8Array(b));
}
const dbp=()=>new Promise((resolve,reject)=>{
  const req=indexedDB.open('robby.speaker.references',1);
  req.onupgradeneeded=()=>req.result.createObjectStore('people',{keyPath:'name'});
  req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);
});
async function records(method,arg){
  const db=await dbp();
  try{return await new Promise((ok,fail)=>{
    const tx=db.transaction('people',method==='getAll'?'readonly':'readwrite');
    const store=tx.objectStore('people'),r=arg===undefined?store[method]():store[method](arg);
    tx.oncomplete=()=>ok(r.result);tx.onabort=tx.onerror=()=>fail(tx.error||r.error);
  });}finally{db.close();}
}
// Only a directly spoken self-introduction starts automatic enrollment. A
// mentioned name, a typed message or an uncorroborated model tool call cannot.
export function introducedName(text, final=false, suggested=''){
  const words=(text||'').trim();
  const match=words.match(/(?:^|[.!?]\s+)(?:(?:hey|hi|hallo|hello|moin|guten tag|guten morgen|grüß dich|servus|ach|also|übrigens|ja|robby|robbie|robi|hobby|buddy)[,!.?\s]+)*(mein name ist|ich hei(?:ß|ss)e|my name is|ich bin(?: der| die)?|i am|i['’]m)\s+([\p{L}][\p{L}’'-]{0,40})(?=[\s.,!?;:]|$)/iu);
  if(!match||(!final && words.endsWith(match[2])))return '';
  const n=match[2];
  if(!nameOK(n)||/^(kein|keine|nicht|not|a|an|ein|eine|der|die|das|the|von|aus|hier|heute|wieder|jetzt)$/i.test(n))return '';
  if(/^(ich bin|i am|i['’]m)/i.test(match[1]) && n.toLocaleLowerCase()!==suggested.toLocaleLowerCase())return '';
  return n[0].toLocaleUpperCase()+n.slice(1);
}
async function addNewProfile(row,current){
  const db=await dbp();
  try{return await new Promise((resolve,reject)=>{
    const tx=db.transaction('people','readwrite'),store=tx.objectStore('people');let result='existing';
    const keys=store.getAllKeys();
    keys.onsuccess=()=>{
      if(!current()){result='cancelled';return;}
      if(keys.result.some(k=>k.toLocaleLowerCase()===row.name.toLocaleLowerCase()))return;
      if(keys.result.length>=8){result='full';return;}
      store.add(row);result='saved';
    };
    tx.oncomplete=()=>resolve(result);tx.onerror=tx.onabort=()=>reject(tx.error);
  });}finally{db.close();}
}
export class Companion{
  constructor(root,{changed,send,canSendVideo}){
    const saved=read();
    this.cfg={adopt:false,camera:true,gaze:saved.camera!==false,profiles:false,bond:'new',adopter:'',...saved};
    this.localGaze=new LocalGaze(message=>this.status(message));this.session=0;
    this.changed=changed;this.send=send;this.canSendVideo=canSendVideo;
    this.people=[];this.speaker=fresh();this.epoch=0;this.camGeneration=0;this.lastLookup=-Infinity;
    this.resetMic();this.offer=null;this.lastName='';this.previousQuestion=false;
    root.innerHTML=`<label class="switch"><input type="checkbox" data-comp="adopt"> Adopt Me · Baby-Robby</label>
    <p>Ein verspielter kleiner Roboter aus Münster. In diesem Modus merkt er sich eine klare Stimmvorstellung automatisch, wenn du deinen Namen nennst und einige Sekunden allein sprichst.</p>
    <label class="switch"><input type="checkbox" data-comp="camera"> Gemini Live darf die Frontkamera sehen</label>
    <p>Während eines Sprachgesprächs erhält Google etwa ein Bild pro Sekunde. Eine Kamera-Freigabe ist erforderlich.</p>
    <label class="switch"><input type="checkbox" data-comp="gaze"> Robbys Blick folgt meinem Gesicht</label>
    <p>Robby dreht den Kopf zur Position deiner Augen. Das funktioniert lokal mit der Frontkamera, auch wenn die Bildübertragung an Gemini ausgeschaltet ist.</p>
    <label class="switch"><input type="checkbox" data-comp="profiles"> Personen anhand ihrer Stimme wiedererkennen</label>
    <p>Stell dich mit Namen vor und sprich etwa fünf Sekunden allein. Bei Adopt Me wird die Stimmprobe mit Namen ohne Rückfrage gespeichert. Außerhalb davon prüfst du sie vor dem Speichern. Ein Referenzfoto kannst du bei einer manuellen Aufnahme ausdrücklich hinzufügen. Stimmprobe und Vergleichsvektor liegen auf diesem Gerät. Gemini Live erhält bei aktiven Profilen die gespeicherten Referenzen beim nächsten Gespräch. Inkling erhält nur einen möglichen Namen.</p>
    <label data-comp="owner" hidden>Bezugsperson · bestätigter Name <input maxlength="48" autocomplete="off"></label>
    <div data-comp="people"></div><button type="button" class="sub" data-comp="new">Letzte Vorstellung speichern …</button>
    <button type="button" class="sub" data-comp="reset">Adoptionsgeschichte zurücksetzen</button><small data-comp="status" role="status"></small>`;
    this.el=k=>root.querySelector('[data-comp="'+k+'"]');
    for(const k of ['adopt','camera','gaze','profiles']){
      const box=this.el(k);box.checked=this.cfg[k];
      box.onchange=()=>{this.cfg[k]=box.checked;this.persist();this.stop();this.offer=null;this.badge.hidden=true;
        this.redraw();this.changed();};
    }
    this.el('owner').querySelector('input').onchange=e=>{
      const n=e.target.value.trim();if(n&&!nameOK(n)){e.target.value=this.cfg.adopter;return;}
      this.cfg.adopter=n;this.persist();this.notify();
    };
    this.el('new').textContent='Eigene Stimme aufnehmen …';
    this.el('new').onclick=()=>this.recordProfile();
    this.el('reset').onclick=()=>{this.cfg.bond='new';this.cfg.adopter='';this.previousQuestion=false;
      this.persist();this.redraw();this.changed();};
    this.badge=document.createElement('button');this.badge.type='button';this.badge.hidden=true;
    this.badge.className='comp-offer';this.badge.onclick=()=>this.review(this.offer?.name);
    document.body.append(this.badge);
    this.toast=document.createElement('span');this.toast.className='comp-notice';this.toast.hidden=true;
    this.toast.setAttribute('role','status');document.body.append(this.toast);
    this.indicator=document.createElement('span');this.indicator.hidden=true;this.indicator.className='comp-camera';
    this.indicator.setAttribute('role','status');document.body.append(this.indicator);
    this.library=records('getAll').then(rows=>{this.people=rows;}).catch(()=>{this.status('Gerätespeicher momentan nicht verfügbar.');});
    this.library.then(()=>this.redraw());this.redraw();
  }
  persist(){localStorage.setItem(key,JSON.stringify(this.cfg));}
  status(s){this.el('status').textContent=s;}
  get profilesEnabled(){return this.cfg.adopt || this.cfg.profiles;}
  receipt(message){
    this.status(message);this.toast.textContent=message;this.toast.hidden=false;
    clearTimeout(this.toastTimer);this.toastTimer=setTimeout(()=>this.toast.hidden=true,5500);
  }
  redraw(){
    this.el('profiles').checked=this.profilesEnabled;this.el('profiles').disabled=this.cfg.adopt;
    const area=this.el('people');area.replaceChildren();this.el('new').hidden=!this.profilesEnabled;
    this.el('owner').hidden=!this.cfg.adopt||this.cfg.bond!=='accepted';
    this.el('owner').querySelector('input').value=this.cfg.adopter;
    this.el('reset').hidden=!this.cfg.adopt||this.cfg.bond==='new';
    for(const row of this.people){
      const p=document.createElement('p'),del=document.createElement('button');del.type='button';
      p.append(document.createTextNode(row.name+(row.photo?' · Stimme und Foto ':' · Stimme ')));
      del.textContent='Entfernen';del.onclick=async()=>{if(!confirm(row.name+'s lokale Referenzen entfernen?'))return;
        await records('delete',row.name);this.people=this.people.filter(r=>r.name!==row.name);
        this.stop();this.redraw();this.changed();};p.append(del);area.append(p);
    }
  }
  state(){return {...this.cfg,profiles:this.profilesEnabled,speaker:this.speaker};}
  notify(){
    if(this.profilesEnabled)this.status(this.speaker.name?'Stimme ähnlich wie '+this.speaker.name+' · vorläufig.':
        this.speaker.status==='uncertain'?'Stimme nicht eindeutig.':'Aktuelle Stimme unbekannt.');
    this.send('companion:'+JSON.stringify(this.state()));}
  async handshake(refs){
    await this.library;
    return {companion:this.state(),references:refs&&this.profilesEnabled?this.people.map(({name,wav,photo})=>({name,wav,photo: this.cfg.camera?photo:null})):[]};
  }
  resetMic(){this.blocks=[];this.size=0;this.quiet=0;this.lastSpeech=0;}
  stop(){
    ++this.session;this.clearIntroduction();this.enrolling=null;this.toast.hidden=true;
    ++this.epoch;this.stopCamera();this.resetMic();this.speaker=fresh();this.lastClip=null;this.lastName='';
    this.offer=null;this.badge.hidden=true;this.previousQuestion=false;this.spokenText='';
    this.cancelRecord?.();this.dialog?.close();
    clearTimeout(this.matchTimer);this.worker?.close();this.worker=null;
  }
  stopCamera(){
    ++this.camGeneration;clearInterval(this.cameraTimer);this.localGaze.stop();
    this.video?.srcObject?.getTracks().forEach(t=>t.stop());
    this.video=null;this.indicator.hidden=true;
  }
  async startCamera(referenceOnly=false,share=true){
    this.stopCamera();
    const follow=this.cfg.gaze&&!referenceOnly, transmit=this.cfg.camera&&share&&!referenceOnly;
    if(document.hidden||!(follow||transmit||referenceOnly&&this.cfg.camera))return;
    const generation=this.camGeneration,video=document.createElement('video');video.muted=true;video.playsInline=true;
    try{
      const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:320},height:{ideal:240},frameRate:{ideal:follow?6:2,max:8}},audio:false});
      if(generation!==this.camGeneration||document.hidden){stream.getTracks().forEach(t=>t.stop());return;}
      this.video=video;video.srcObject=stream;await video.play();
      if(generation!==this.camGeneration)return;
      if(follow)void this.localGaze.start(video);
      this.indicator.textContent=transmit?'● Kamera · Gemini':follow?'● Blickfolge lokal':'● Referenzkamera';this.indicator.hidden=false;
      this.cameraTimer=setInterval(()=>{if(transmit && this.canSendVideo()){const jpg=this.photo();if(jpg)this.send('camera-frame:'+jpg);}},1050);
    }catch{if(generation===this.camGeneration){this.stopCamera();this.indicator.hidden=false;this.indicator.textContent='Kamera aus · Audio verfügbar';}}
  }
  photo(){
    const v=this.video;if(!v?.videoWidth||v.readyState<2)return null;
    const c=document.createElement('canvas');c.width=320;c.height=Math.round(320*v.videoHeight/v.videoWidth);
    c.getContext('2d').drawImage(v,0,0,c.width,c.height);return c.toDataURL('image/jpeg',.65).split(',')[1];
  }
  clip(){const count=Math.min(this.size,80000),x=new Float32Array(count);let i=count;
    for(let n=this.blocks.length-1;n>=0&&i>0;n--){const a=this.blocks[n],take=Math.min(i,a.length);
      i-=take;x.set(a.subarray(a.length-take),i);}return x;}
  async model(){
    const module=await import('./local-speaker.js');this.worker??=new module.LocalSpeaker();
    return {engine:this.worker,match:module.matchSpeaker};
  }
  mic(block,eligible=true){
    if(!this.profilesEnabled||!eligible||!block?.length)return;
    let e=0;for(const x of block)e+=x*x;
    const voiced=e/block.length>.000045,now=performance.now();
    if(voiced){
      if(this.quiet>11200 || now-this.lastSpeech>850){
        ++this.epoch;this.resetMic();
        if(this.speaker.status!=='unknown'){this.speaker=fresh();this.notify();}
      }
      this.quiet=0;this.lastSpeech=now;
    }else{this.quiet+=block.length;if(!this.size||this.quiet>3200)return;}
    this.blocks.push(block.slice());this.size+=block.length;
    while(this.size-this.blocks[0].length>=80000)this.size-=this.blocks.shift().length;
    if(!voiced||this.size<48000||now-this.lastLookup<1250)return;
    this.lastLookup=now;const x=this.clip();
    this.lastClip={x,at:now,epoch:this.epoch,photo:this.cfg.camera&&!this.cfg.adopt?this.photo():null};
    if(this.pendingIntro && this.size>=72000)this.enrollIntroduction();
    if(this.people.length && !this.checking)void this.identify(x,this.epoch);
  }
  async identify(x,epoch){
    this.checking=true;
    try{const {engine,match}=await this.model();if(epoch!==this.epoch)return;
      const r=await engine.embed(x);if(epoch!==this.epoch)return;
      this.speaker=match(r.vector,this.people);this.notify();
      clearTimeout(this.matchTimer);this.matchTimer=setTimeout(()=>{this.speaker=fresh();this.notify();},8500);
    }catch{if(epoch===this.epoch){this.speaker=fresh();this.notify();}}
    finally{this.checking=false;}
  }
  clearIntroduction(){
    this.introText='';this.introSuggested='';this.pendingIntro=null;
  }
  heard(text,final=false){
    if(!this.cfg.adopt)return;
    this.introText=text;
    const name=introducedName(text,final,this.introSuggested);
    if(!name || performance.now()-this.lastSpeech>15000 || !this.size)return;
    this.pendingIntro={name,epoch:this.epoch};
    if(this.size>=72000 || final)this.enrollIntroduction();
  }
  async enrollIntroduction(){
    const intro=this.pendingIntro;
    if(!intro || this.enrolling || intro.epoch!==this.epoch || this.size<38400 ||
       this.people.some(p=>p.name.toLocaleLowerCase()===intro.name.toLocaleLowerCase()))return;
    const x=this.clip(),session=this.session,job={};
    this.pendingIntro=null;this.enrolling=job;
    try{
      const {LocalSpeaker,matchSpeaker}=await import('./local-speaker.js');const engine=new LocalSpeaker();let r;
      try{r=await engine.embed(x);}finally{engine.close();}
      if(session!==this.session||!this.cfg.adopt)return;
      const match=matchSpeaker(r.vector,this.people);
      if(match.status==='known' && match.name.toLocaleLowerCase()!==intro.name.toLocaleLowerCase()){
        this.receipt('Die Stimme ähnelt einem vorhandenen Profil. Du kannst den Namen in den Einstellungen prüfen.');return;
      }
      const result=await addNewProfile({name:intro.name,model:r.model,embedding:Array.from(r.vector),wav:wav(x),photo:null},()=>this.session===session&&this.cfg.adopt);
      this.people=await records('getAll');this.redraw();
      if(session!==this.session)return;
      if(result==='full'){this.receipt('Alle acht Stimmprofile sind belegt.');return;}
      if(result==='saved'){
        this.lastName=intro.name;this.receipt('Stimme von '+intro.name+' gespeichert');
      }
    }catch{if(session===this.session)this.receipt('Stimmprobe zu kurz oder unklar. Nenne deinen Namen und sprich einige Sekunden allein.');}
    finally{if(this.enrolling===job)this.enrolling=null;}
  }
  suggest(n){
    if(this.cfg.adopt){
      if(nameOK(n)){this.introSuggested=n;this.heard(this.introText,true);}return;
    }
    if(!this.profilesEnabled||!nameOK(n)||this.people.some(r=>r.name.toLowerCase()===n.toLowerCase()))return;
    if(this.size>=56000 && performance.now()-this.lastSpeech<5000)this.lastClip={x:this.clip(),at:this.lastSpeech,photo:this.photo()};
    if(!this.lastClip||performance.now()-this.lastClip.at>12000)return;
    this.lastName=n;this.offer={...this.lastClip,name:n};this.badge.textContent=n+' · Vorstellung prüfen';this.badge.hidden=false;
    clearTimeout(this.offerTimer);this.offerTimer=setTimeout(()=>{this.offer=null;this.badge.hidden=true;},30000);
  }
  turn(user,reply){
    const words=(user||'').trim();
    // The legacy manual flow can offer a named clip for review. Automatic
    // enrollment only considers text observed by the microphone transcript path.
    const intro=words.match(/(?:^|[\s,.!?])(?:ich hei(?:ß|ss)e|mein name ist|my name is|ich bin(?: der| die)?|i am called)\s+([\p{Lu}][\p{L}’-]{1,35})(?=\s|[,.;!?]|$)/u)
      || words.match(/\b(?:Ich hei(?:ß|ss)e|Mein Name ist|My name is|Ich bin(?: der| die)?)\s+([\p{Lu}][\p{L}’-]{1,35})/u);
    if(this.cfg.adopt){
      if(this.introText)this.heard(this.introText,true);
      this.clearIntroduction();
    }else if(intro)this.suggest(intro[1]);
    if(this.cfg.adopt){
      let b=this.cfg.bond;
      if(/\b(?:ich adoptiere dich|ich möchte dich adoptieren|i(?:'ll| will) adopt you)\b/i.test(words)||
        b==='invited'&&this.previousQuestion&&/^(?:ja|yes|gerne|gern)\b/i.test(words))b='accepted';
      else if(b==='invited' && this.previousQuestion && /^(?:nein|no|später|vielleicht später|lieber nicht|noch nicht|not now|maybe later)\b/i.test(words))b='declined';
      this.previousQuestion=/\b(?:adoptieren|adopt me)\b/i.test(reply||'') && /\?/.test(reply);
      if(b==='new'&&this.previousQuestion)b='invited';
      if(b!==this.cfg.bond){this.cfg.bond=b;if(b==='accepted')this.cfg.adopter=intro?.[1]||this.speaker.name||'';
        this.persist();this.notify();this.redraw();}
    }
  }
  async recordProfile(){
    if(!this.profilesEnabled||this.cancelRecord)return;
    this.changed();
    const d=document.createElement('dialog');d.className='comp-review';
    d.innerHTML='<h2>Deine Stimmprobe</h2><p>Nenne deinen Namen und erzähle fünf Sekunden lang etwas, während du allein sprichst. Du kannst im nächsten Schritt anhören und verwerfen.</p><p role="status"></p><button>Abbrechen</button> <button>Aufnehmen</button>';
    const [cancel,start]=d.querySelectorAll('button'),msg=d.querySelector('[role=status]');
    let stream,ctx,node,source,mute,done=false;
    const release=()=>{done=true;stream?.getTracks().forEach(t=>t.stop());node?.disconnect();source?.disconnect();mute?.disconnect();
      if(ctx&&ctx.state!=='closed')void ctx.close();};
    this.cancelRecord=()=>d.close();cancel.onclick=()=>d.close();
    d.onclose=()=>{release();this.cancelRecord=null;d.remove();};
    start.onclick=async()=>{
      start.disabled=true;msg.textContent='Mikrofon wird geöffnet …';
      try{
        ctx=new AudioContext();await ctx.resume();
        if(!d.open)return;
        stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true}});
        if(!d.open){release();return;}
        const url=URL.createObjectURL(new Blob([WORKLET],{type:'application/javascript'}));
        try{await ctx.audioWorklet.addModule(url);}finally{URL.revokeObjectURL(url);}
        if(!d.open)return;
        source=ctx.createMediaStreamSource(stream);node=new AudioWorkletNode(ctx,'robo-mic');mute=ctx.createGain();mute.gain.value=0;
        source.connect(node).connect(mute).connect(ctx.destination);const x=new Float32Array(80000);let count=0;
        if(this.cfg.camera&&!this.video)void this.startCamera(true);
        msg.textContent='Jetzt sprechen …';
        node.port.onmessage=e=>{
          if(done||!d.open)return;
          const part=e.data.x.subarray(0,x.length-count);x.set(part,count);count+=part.length;
          msg.textContent='Aufnahme · '+(count/16000).toFixed(1)+' / 5 Sekunden';
          if(count===x.length){
            const sample={x,at:performance.now(),photo:this.photo()};this.stopCamera();release();d.close();
            this.offer=sample;this.review('');
          }
        };
      }catch{release();msg.textContent='Mikrofon nicht verfügbar. Bitte Berechtigung prüfen und erneut öffnen.';}
    };
    d.addEventListener('close',()=>{if(!this.canSendVideo())this.stopCamera();},{once:true});
    document.body.append(d);d.showModal();
  }
  review(n){
    const sample=this.offer || (this.lastClip && performance.now()-this.lastClip.at<20000?this.lastClip:null);
    if(!sample){this.status('Bitte im Gespräch etwa fünf Sekunden allein sprechen und den eigenen Namen nennen.');return;}
    if(this.dialog?.open)return;
    this.changed();
    const d=this.dialog=document.createElement('dialog');d.className='comp-review';
    d.innerHTML=`<h2>Meine Vorstellung</h2><p>Ist hier nur deine eigene Stimme zu hören? Prüfe den Namen und das optionale Kamerabild.</p>
      <label>Name <input maxlength="48" autocomplete="off"></label><audio controls></audio><div><img alt="Referenzbild aus der Vorstellung"><label><input type="checkbox"> Dieses Bild gehört zu mir und darf als Referenz dienen</label></div>
      <p>Bestätigte Referenzen werden auf diesem Gerät gespeichert und bei aktivierten Profilen an Gemini Live übermittelt.</p>
      <p role="status"></p><button type="button">Verwerfen</button> <button type="button">Meine Referenz speichern</button>`;
    const [input,check]=d.querySelectorAll('input'),[cancel,save]=d.querySelectorAll('button'),msg=d.querySelector('[role=status]');
    input.value=n||'';const audio=wav(sample.x);d.querySelector('audio').src='data:audio/wav;base64,'+audio;
    if(sample.photo)d.querySelector('img').src='data:image/jpeg;base64,'+sample.photo;else d.querySelector('div').hidden=true;
    cancel.onclick=()=>d.close();
    d.onclose=()=>{d.remove();this.offer=null;this.badge.hidden=true;};
    save.onclick=async()=>{
      const name=input.value.trim();if(!nameOK(name)){msg.textContent='Bitte einen Namen eingeben.';return;}
      if(this.people.length>=8&&!this.people.some(p=>p.name===name)){msg.textContent='Acht Profile sind belegt. Entferne zuerst eine alte Referenz.';return;}
      save.disabled=true;msg.textContent='Stimme wird auf diesem Gerät geprüft …';
      try{
        const mod=await import('./local-speaker.js');const engine=new mod.LocalSpeaker();let r;
        try{r=await engine.embed(sample.x);}finally{engine.close();}
        if(!d.open||!this.profilesEnabled){msg.textContent='Die Aufnahme hat sich geändert. Bitte erneut prüfen.';return;}
        const row={name,embedding:Array.from(r.vector),model:r.model,wav:audio,photo:check.checked?sample.photo:null};
        await records('put',row);this.people=await records('getAll');this.lastName=name;
        this.status('Gespeichert. Gemini erhält diese Referenz ab dem nächsten Gespräch.');this.redraw();d.close();
      }catch{msg.textContent='Die Stimmprobe konnte nicht gespeichert werden. Bitte bei ruhiger Umgebung fünf Sekunden allein sprechen und erneut versuchen.';}
      finally{save.disabled=false;}
    };
    document.body.append(d);d.showModal();
  }
}
