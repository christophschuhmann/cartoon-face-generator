import {paintSpatial,spatialLines} from './camera-spatial.js';
export const colors=['#d9f685','#8ce6df','#ffc38e','#c7bcff','#ffe98b','#ffb9cb','#9fdbc3','#b7d9ff'];
export function distance(obj){
  const surface=obj.distance_basis==='image_surface';
  if(obj.distance_m==null)return surface?'Entfernung zur Bildfläche unklar':'Entfernung unklar';
  const estimate='ca. '+new Intl.NumberFormat('de',{maximumSignificantDigits:2}).format(obj.distance_m)+' m';
  const method=obj.distance_source==='metric_depth'?' · Tiefenmodell':obj.distance_source==='caption'?' · Caption-Schätzung':'';
  return (surface?estimate+' bis zur Bildfläche':estimate)+method+(obj.depth_mixed?' · uneinheitliche Tiefe':'');
}
export const jpeg=(canvas,quality=.91)=>new Promise((resolve,reject)=>canvas.toBlob(blob=>blob?resolve(blob):reject(Error('Image export failed.')),'image/jpeg',quality));

export async function still(source,width,height){
  if(!width||!height)throw Error('Wait for the camera preview to appear.');
  const scale=Math.min(1,1280/Math.max(width,height)),canvas=document.createElement('canvas');
  canvas.width=Math.round(width*scale);canvas.height=Math.round(height*scale);
  canvas.getContext('2d').drawImage(source,0,0,canvas.width,canvas.height);
  return jpeg(canvas);
}

export async function withImage(blob,run){
  const url=URL.createObjectURL(blob),im=new Image();
  try {im.src=url;await im.decode();return await run(im);}
  finally {URL.revokeObjectURL(url);}
}

function wrap(ctx,text,width){
  const lines=[];let line='';
  for(const word of text.split(/\s+/)){
    const next=line?line+' '+word:word;
    if(line&&ctx.measureText(next).width>width){lines.push(line);line='';}
    if(ctx.measureText(word).width>width){
      for(const letter of word){if(line&&ctx.measureText(line+letter).width>width){lines.push(line);line='';}line+=letter;}
    }else line=line?line+' '+word:word;
  }
  if(line)lines.push(line);
  return lines;
}

// Append a caption key to the photo so every full sentence survives sharing at phone size.
export async function annotated(photo,result){
  return withImage(photo,async image=>{
    const width=1080,height=Math.round(width*image.height/image.width);
    const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d'),rows=[];
    let y=height+48;
    function textBlock(text,font,size,color,indent=30){
      ctx.font=font;
      for(const line of wrap(ctx,text,width-indent-30)){
        rows.push({line,x:indent,y,font,color});y+=size;
      }
    }
    textBlock(result.scene,'600 31px system-ui',41,'#1f2c26');y+=12;
    result.objects.forEach((obj,i)=>{
      textBlock((i+1)+'. '+obj.name+'  ·  '+distance(obj),'bold 25px system-ui',34,'#1c3426');
      textBlock(obj.caption,'23px system-ui',32,'#3b493f',53);y+=13;
    });
    for(const line of spatialLines(result))textBlock(line,'23px system-ui',32,'#214842',48);
    textBlock('Robby Camera Captions  ·  '+result.model+'  ·  Entfernungen geschätzt','19px system-ui',26,'#506351');
    canvas.width=width;canvas.height=y+12;
    ctx.fillStyle='#f7f7ef';ctx.fillRect(0,0,width,canvas.height);
    ctx.drawImage(image,0,0,width,height);
    result.objects.forEach((obj,i)=>{
      const [x0,y0,x1,y1]=obj.box,x=x0*width/1000,top=y0*height/1000;
      ctx.strokeStyle=colors[i];ctx.lineWidth=4;
      ctx.strokeRect(x,top,(x1-x0)*width/1000,(y1-y0)*height/1000);
      ctx.font='bold 22px system-ui';const title=(i+1)+' · '+obj.name+(obj.distance_m!=null?' · ~'+Number(obj.distance_m.toPrecision(2))+' m':'');
      const badge=Math.min(width,ctx.measureText(title).width+18);
      const left=Math.min(x,width-badge),tagY=Math.min(top,height-32);
      ctx.fillStyle=colors[i];ctx.fillRect(left,tagY,badge,32);
      ctx.fillStyle='#132218';ctx.fillText(title,left+8,tagY+24,badge-14);
    });
    paintSpatial(ctx,result,width,height);
    for(const row of rows){ctx.font=row.font;ctx.fillStyle=row.color;ctx.fillText(row.line,row.x,row.y);}
    return jpeg(canvas);
  });
}
