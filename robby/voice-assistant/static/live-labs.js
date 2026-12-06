import './lfm3-lab.js?v=live-launch-1';

const model = document.querySelector('#classic-model');
const provider = document.querySelector('#classic-provider');
const open = document.querySelector('#open-classic');
const notice = document.querySelector('#classic-notice');
const storageKey = 'robby.llmSelection';
let catalog;

function updateProviders(preferred) {
  const options = model.value === 'qwen' ? catalog.providers
    : model.value === 'inkling' ? [{id:'auto', label:'Automatisch · niedrigste Latenz'}]
    : [{id:'local', label:'Lokal · '+catalog.local_device}];
  provider.replaceChildren(...options.map(item => new Option(item.label, item.id)));
  if (options.some(item => item.id === preferred)) provider.value = preferred;
  provider.disabled = options.length <= 1;
  notice.textContent = ['qwen','inkling'].includes(model.value)
    ? 'OpenRouter erhält den Gesprächstext. ' + (catalog.server_key_available
      ? 'Der Serverschlüssel ist eingerichtet.' : 'Ein persönlicher Schlüssel kann in der klassischen Demo eingegeben werden.')
    : 'Dieses Sprachmodell läuft auf dem Robby-Server.';
}

async function load() {
  try {
    const response = await fetch('/api/llm/models', {cache:'no-store'});
    if (!response.ok) throw Error();
    catalog = await response.json();
    let saved;
    try { saved = JSON.parse(localStorage.getItem(storageKey)); } catch {}
    model.replaceChildren(...catalog.models.map(item => new Option(item.label, item.id)));
    model.value = catalog.models.some(item=>item.id===saved?.model)
      ? saved.model : (catalog.models.find(item=>item.id==='qwen')?.id || catalog.default.model);
    updateProviders(saved?.model===model.value ? saved.provider : undefined);
    model.disabled = false;
    open.disabled = false;
  } catch {
    notice.textContent = 'Der Modellkatalog ist derzeit nicht erreichbar.';
  }
}
model.addEventListener('change', ()=>updateProviders());
open.addEventListener('click', ()=>{
  try {
    localStorage.setItem(storageKey, JSON.stringify({model:model.value,provider:provider.value}));
  } catch {
    notice.textContent='Der Browser blockiert die Speicherung. Bitte erlaube die Speicherung für diese Seite.';
    return;
  }
  openWorkspace();
});
load();

const settings = document.querySelector('#classic-settings');
const category = document.querySelector('#settings-category');
const workspace = document.querySelector('#classic-workspace');
let frame, marker, panel, observer;
function closeFrame() {
  observer?.disconnect(); observer=null;
  frame?.contentWindow?.robo?.stop();
  frame?.contentWindow?.robotFace?.cameraControls?.stop();
  frame?.remove();frame=null;marker=null;panel=null;workspace.hidden=true;
}
function showCategory() {
  const doc=frame?.contentDocument;
  if(!doc?.querySelector('#settings-slot'))return;
  if(panel && marker)marker.replaceWith(panel);
  const target=category.value.startsWith('.') ? doc.querySelector(category.value) : doc.getElementById(category.value);
  const slot=doc.querySelector('#settings-slot');
  panel=target;marker=null;
  if(!target){slot.textContent=doc.body.dataset.settingsReady?'Dieser Bereich ist momentan nicht verfügbar.':'Einstellungen werden geladen …';return;}
  marker=doc.createComment('settings');target.before(marker);slot.replaceChildren(target);
  if(target.tagName==='DETAILS')target.open=true;
}
function mount(mode) {
  closeFrame();
  const element=document.createElement('iframe');frame=element;
  element.title=mode==='settings'?'Klassische Einstellungen':'Klassische Gesprächspipeline';
  element.allow='microphone; camera; autoplay';
  element.onload=()=>{
    if(frame!==element || mode!=='settings')return;
    const doc=element.contentDocument,slot=doc.createElement('section');slot.id='settings-slot';doc.body.append(slot);
    doc.addEventListener('robby-settings-ready',showCategory,{once:true});
    showCategory();
    observer=new ResizeObserver(()=>{element.style.height=Math.max(150,Math.min(650,Math.ceil(slot.getBoundingClientRect().height+12)))+'px';});
    observer.observe(slot);
  };
  element.src='?engine=classic&embed='+mode;
  document.querySelector(mode==='settings'?'#settings-host':'#classic-host').append(element);
  workspace.hidden=mode!=='conversation';
}
function openWorkspace() {
  window.dispatchEvent(new Event('robby-classic-start'));
  settings.open=false;mount('conversation');
  workspace.scrollIntoView({block:'start'});
}
settings.ontoggle=()=>{
  if(settings.open)mount('settings');
  else if(frame?.parentElement?.id==='settings-host')closeFrame();
};
category.onchange=showCategory;
document.querySelector('#classic-close').onclick=()=>{closeFrame();document.querySelector('#live-model').focus();};
window.addEventListener('robby-live-start',()=>{settings.open=false;closeFrame();});
