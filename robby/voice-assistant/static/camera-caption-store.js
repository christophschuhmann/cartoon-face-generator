const database=new Promise((resolve,reject)=>{
  const request=indexedDB.open('robby-camera-captions',1);
  request.onupgradeneeded=()=>request.result.createObjectStore('photos',{keyPath:'id'});
  request.onsuccess=()=>resolve(request.result);
  request.onerror=()=>reject(request.error);
});
database.catch(()=>{});

async function write(action){
  const db=await database;
  await new Promise((resolve,reject)=>{
    const tx=db.transaction('photos','readwrite');
    tx.oncomplete=resolve;tx.onabort=()=>reject(tx.error);tx.onerror=()=>reject(tx.error);
    action(tx.objectStore('photos'));
  });
}
export const savePhoto=record=>write(store=>store.put(record));
export const deletePhoto=id=>write(store=>store.delete(id));

export async function olderPhotos(before,count){
  const db=await database;
  return new Promise((resolve,reject)=>{
    const cursor=db.transaction('photos').objectStore('photos')
      .openCursor(before?IDBKeyRange.upperBound(before,true):null,'prev');
    const photos=[];
    cursor.onsuccess=()=>{
      const c=cursor.result;
      if(!c||photos.length===count){resolve({photos,more:!!c});return;}
      photos.push(c.value);c.continue();
    };
    cursor.onerror=()=>reject(cursor.error);
  });
}
