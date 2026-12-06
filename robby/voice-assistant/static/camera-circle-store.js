// Only the latest completed sweep lives on this device. A cancelled capture leaves it intact.
let opening;
function database() {
  if (!opening) opening = new Promise((resolve,reject)=>{
    const req = indexedDB.open('robby-room-survey',1);
    req.onupgradeneeded = ()=>req.result.createObjectStore('latest');
    req.onsuccess = ()=>resolve(req.result);
    req.onerror = ()=>reject(req.error);
  });
  return opening;
}
async function transaction(mode,action) {
  const db=await database();
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('latest',mode);
    const result=action(tx.objectStore('latest'));
    tx.oncomplete=()=>resolve(result?.result);
    tx.onabort=()=>reject(tx.error);
  });
}
export async function loadSurvey(){
  const records=await transaction('readonly',store=>store.getAll());
  const meta=records.find(record=>record.created);
  return meta ? {...meta,frames:records.filter(r=>Number.isInteger(r.sector)).sort((a,b)=>a.sector-b.sector)} : null;
}
export function saveSurvey({frames,...metadata}){
  return transaction('readwrite',store=>{
    store.clear();store.put(metadata,'meta');
    for(const frame of frames) store.put(frame,frame.sector);
  });
}
export function saveFrame(created,frame){
  return transaction('readwrite',store=>{
    const req=store.get('meta');
    req.onsuccess=()=>{if(req.result?.created===created)store.put(frame,frame.sector);};
  });
}
export const forgetSurvey=()=>transaction('readwrite',store=>{store.clear();});
