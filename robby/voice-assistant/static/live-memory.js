// The classic and Live interfaces share one browser capability and preference.
const $ = id => document.getElementById(id);
const pref = 'robby.memorySettings', cap = 'robby.memoryCapability', notify = 'robby.memoryChange';
const defaults = {enabled:true, knowledge_budget:25000, history_budget:5000, hops:1};
function preferences() {
  try {return {...defaults, ...JSON.parse(localStorage.getItem(pref) || '{}')};}
  catch {return {...defaults,enabled:false};}
}
export function attachMemory(restart) {
  let cfg = preferences(), busy = false, revision = 0;
  let key;
  function token(create) {
    key = localStorage.getItem(cap) || key;
    if (!key && create) {
      key = Array.from(crypto.getRandomValues(new Uint8Array(32)), x=>x.toString(16).padStart(2,'0')).join('');
      localStorage.setItem(cap,key);
    }
    return key;
  }
  function draw() {
    $('memory-enabled').checked = cfg.enabled;
    $('memory-badge').textContent = cfg.enabled ? 'Gedächtnis an' : 'Gedächtnis aus';
    for (const [id,field] of [['kb','knowledge_budget'],['hb','history_budget'],['hops','hops']]) {
      $(id).value=cfg[field]; if(id!=='hops') $(id+'-out').value=cfg[field].toLocaleString('de-DE');
    }
  }
  function save() {
    localStorage.setItem(pref,JSON.stringify(cfg));
    localStorage.setItem('robby.memoryDefaultVersion','1');
  }
  function lock(value) {
    busy=value;
    $('memory-settings').querySelectorAll('input,button,select').forEach(el=>{el.disabled=value;});
  }
  async function api(action, extra={}) {
    const capability=token(false);
    if(!capability) return {count:0,messages:0,entries:[]};
    const r=await fetch('/desk-robot/api/memory',{method:'POST',headers:{'Content-Type':'application/json'},
      cache:'no-store',body:JSON.stringify({action,capability,...extra})});
    if(!r.ok) throw Error('Gedächtnis nicht erreichbar. Bitte erneut versuchen.');
    return r.json();
  }
  function counts(data) {
    $('memory-counts').textContent=data.count+' Wissenseinträge · '+data.messages+' gespeicherte Nachrichten';
  }
  function error(e) {$('memory-status').textContent=e.message || 'Gedächtnis nicht erreichbar.';}
  async function refresh() {
    const version=revision;
    try {const data=await api('status');if(version===revision) counts(data);}catch(e){error(e);}
  }
  async function browse(query='') {
    const version=++revision;
    const data=await api(query?'search':'list',{query}); if(version!==revision)return;
    const box=$('memory-entries');box.replaceChildren();counts(data);
    if(!data.entries.length) box.textContent=query?'Keine passenden Einträge.':'Noch keine Wissenseinträge.';
    for(const entry of data.entries) {
      const row=document.createElement('article'),title=document.createElement('button'),summary=document.createElement('p'),remove=document.createElement('button');
      title.className='secondary';title.textContent=entry.title;summary.textContent=entry.summary;
      remove.className='danger';remove.textContent='Eintrag löschen';
      title.onclick=async()=>{try{const {entry:full}=await api('entry',{id:entry.id});summary.textContent=full?.detail||entry.summary;}catch(e){error(e);}};
      remove.onclick=()=>{if(confirm('Diesen Eintrag samt Versionen löschen und den Gesprächskontext leeren?'))void change('delete',{id:entry.id});};
      row.append(title,summary,remove);box.append(row);
    }
  }
  async function change(action,extra={}) {
    if(busy)return;
    lock(true);++revision;
    const enabled=$('memory-enabled').checked;
    try {
      await restart(async()=>{
        const result=await api(action,extra);counts(result);
        if(action==='invalidate'){cfg.enabled=enabled;save();}
        $('memory-entries').replaceChildren();$('memory-query').value='';
        if(action!=='invalidate')localStorage.setItem(notify,crypto.randomUUID());
      });
      $('memory-status').textContent=action==='reset'?'Gedächtnis gelöscht. Das Gespräch beginnt neu.':
        action==='invalidate'?(enabled?'Gedächtnis eingeschaltet.':'Gedächtnis ausgeschaltet. Vorhandenes Wissen bleibt gespeichert.'):
        action==='delete'?'Eintrag gelöscht.':'Gesprächskontext zurückgesetzt. Gespeichertes Wissen bleibt erhalten.';
      if($('memory-library').open)await browse();
    }catch(e){error(e);}finally{draw();lock(false);}
  }
  $('memory-link').onclick=()=>{$('memory-settings').open=true;};
  $('memory-settings').ontoggle=()=>{if($('memory-settings').open)void refresh();};
  $('memory-library').ontoggle=()=>{if($('memory-library').open)browse().catch(error);};
  $('memory-search').onclick=()=>browse($('memory-query').value.trim()).catch(error);
  $('memory-query').onkeydown=e=>{if(e.key==='Enter')$('memory-search').click();};
  $('memory-browse').onclick=()=>browse().catch(error);
  $('memory-enabled').onchange=()=>change('invalidate');
  $('context-reset').onclick=()=>change('clear_history');
  $('memory-reset').onclick=()=>{if(confirm('Alle Wissenseinträge, frühere Fassungen und den gespeicherten Verlauf dieses Browsers endgültig löschen?'))void change('reset');};
  for(const [id,field] of [['kb','knowledge_budget'],['hb','history_budget'],['hops','hops']]) {
    $(id).oninput=()=>{cfg[field]=Number($(id).value);draw();};
    $(id).onchange=()=>{try{save();}catch(e){error(e);}};
  }
  addEventListener('storage',e=>{
    let reset=e.key===notify;
    if(e.key===pref){const was=cfg.enabled;cfg=preferences();draw();reset=was!==cfg.enabled;}
    if(reset){++revision;$('memory-entries').replaceChildren();restart(refresh).catch(error);}
  });
  function openFromHash() {
    if(location.hash==='#memory-settings')$('memory-settings').open=true;
  }
  addEventListener('hashchange',openFromHash);
  draw();openFromHash();
  return {
    handshake() {
      try {return {type:'memory_init',...cfg,capability:cfg.enabled?token(true):null};}
      catch {cfg.enabled=false;draw();error(Error('Der Browser blockiert die Speicherung. Gedächtnis ausgeschaltet.'));return {type:'memory_init',enabled:false};}
    },
    status(m) {
      if(m.state==='error') error(Error('Das Wiki konnte nicht aktualisiert werden. Das Gespräch kann weitergehen.'));
      if(m.state==='ready' && $('memory-settings').open)void refresh();
    }
  };
}
