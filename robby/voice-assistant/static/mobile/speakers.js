// The profile capability belongs only to Voice Lab. Keep it out of URLs and logs.
const vault = window.RobbyVault;
const storageKey = 'labProfileKey';
function profileKey() {
  let key = vault ? vault.read(storageKey) : localStorage.getItem(storageKey);
  if (!key) {
    key = Array.from(crypto.getRandomValues(new Uint8Array(32)), byte => byte.toString(16).padStart(2, '0')).join('');
    if (vault) {
      if (!vault.write(storageKey, key)) throw Error('Stimmprofile können nicht eingerichtet werden.');
    } else localStorage.setItem(storageKey, key);
  }
  return key;
}

export function startSpeakers(client) {
  client.send(JSON.stringify({type:'roboteur_init', key:profileKey()}));
}

const badge = document.getElementById('speakerStatus');
const panel = document.getElementById('speakerPanel');
const list = document.getElementById('speakerList');
const status = document.getElementById('profileStatus');
const reload = document.getElementById('refreshProfiles');
const clear = document.getElementById('clearProfiles');
const stages = ['Gast', 'Name vermutet', 'Vorläufiges Profil', 'Wiedererkannt'];
let current = '';
let transient;
function show(text) {
  badge.hidden = !text;
  badge.textContent = text;
}
export function resetSpeaker() {
  clearTimeout(transient);
  current = '';
  show('');
}
function notice(text) {
  clearTimeout(transient);
  show(text);
  transient = setTimeout(()=>show(current), 3000);
}
export function speakerEvent(m, live) {
  if (m.type==='speaker_identity') {
    const guest = m.cluster_id?.replace(/^GUEST_0*/, 'Gast ') || 'Gast';
    const name = m.status==='ACCEPTED' ? m.display_name : m.name_hint ? m.name_hint+'?' : guest;
    current = m.collision_with ? 'Stimme unklar' : (live?'Im Gespräch · ':'Stimme · ')+name;
    clearTimeout(transient);
    show(current);
  } else if (m.type==='speech_check') {
    if (m.command==='stop') notice('Stopp erkannt');
    else if (m.command==='barge_in') notice('Ich höre dir zu');
    else if (m.reason==='other_speaker_during_reply') notice('Andere Stimme im Hintergrund');
  } else if (m.type==='speaker_profiles') {
    const saved = m.profiles.find(s=>current.endsWith('· '+s.name));
    if (saved) notice(saved.name+' · '+stages[saved.tier]);
  }
}
function addRow(title, info, kind, id) {
  const row = document.createElement('div');
  row.className='profileRow';
  const label = document.createElement('div');
  const heading = document.createElement('strong');
  heading.textContent = title;
  const detail = document.createElement('small');
  detail.textContent=info;
  label.append(heading, detail);
  const remove = document.createElement('button');
  remove.textContent='Löschen';
  remove.className='danger';
  remove.setAttribute('aria-label',title+' löschen');
  remove.onclick=()=>{
    const prompt = kind==='articles' ? 'Notiz löschen?' : 'Stimmprofil und zugehörige Notizen löschen?';
    if (confirm(prompt)) loadProfiles(kind,id);
  };
  row.append(label,remove);
  list.append(row);
}
function display(snapshot) {
  const {speakers, guests, articles} = snapshot;
  list.replaceChildren();
  status.textContent = speakers.length+' gespeichert · '+guests.length+' zu Gast · '+articles.length+' Notizen';
  for (const s of speakers) {
    addRow(s.display_name, stages[s.epistemic_tier]+' · Stimmbeispiele '+s.prototypes_count+'/'+s.k_max, 'speakers', s.speaker_id);
  }
  for (const g of guests) {
    const label = g.guest_id.replace(/^GUEST_0*/, 'Gast ');
    addRow(g.name_hint?label+' · '+g.name_hint+'?':label, 'Vorübergehend · Beiträge '+g.turns, 'speakers',g.guest_id);
  }
  for (const a of articles) addRow(a.title,a.summary,'articles',a.article_id);
}
let loading = false;
async function loadProfiles(action='list', id) {
  if (loading) return;
  loading = true;
  reload.disabled=clear.disabled=true;
  list.replaceChildren();
  status.textContent='Wird geladen …';
  const controller = new AbortController();
  const timer = setTimeout(()=>controller.abort(), 15000);
  try {
    const response = await fetch('/desk-robot/roboteur/profiles',{
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({key:profileKey(),action,id}), signal:controller.signal
    });
    if (!response.ok) throw Error();
    display(await response.json());
  } catch {
    status.textContent='Profile nicht erreichbar. Bitte erneut laden.';
  } finally {
    clearTimeout(timer);
    loading=false;
    reload.disabled=clear.disabled=false;
  }
}
panel.ontoggle=()=>{if(panel.open)loadProfiles();};
reload.onclick=()=>loadProfiles();
clear.onclick=()=>{
  if(confirm('Alle Roboteur-Stimmprofile, Gäste und Notizen dieser Installation löschen?')) loadProfiles('clear');
};
