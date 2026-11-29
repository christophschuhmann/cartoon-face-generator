// One-shot handoff from Camera Captions. The user reviews and sends the text.
if(location.hash==='#room-scan'){
  try{
    const field=document.getElementById('message'),draft=sessionStorage.getItem('robby.roomScanDraft');
    if(field && draft && !field.value){
      field.value=draft.slice(0,field.maxLength);field.dispatchEvent(new Event('input',{bubbles:true}));
      sessionStorage.removeItem('robby.roomScanDraft');field.scrollIntoView({block:'center'});field.focus({preventScroll:true});
    }
  }catch{}
}
