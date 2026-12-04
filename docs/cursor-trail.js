(() => {
 const enabled=matchMedia('(any-pointer: fine) and (prefers-reduced-motion: no-preference)');
 if(!enabled.matches)return;
 const canvas=document.createElement('canvas');
 const view=canvas.getContext('2d');
 if(!view)return;
 canvas.id='cursor-trail';
 canvas.setAttribute('aria-hidden','true');
 document.body.append(canvas);

 const lifetime=420;
 const trail=[];
 const sparks=[];
 let last=null,frame=0,width=0,height=0;
 let sparkleIndex=0;
 function resize(){
  const bounds=canvas.getBoundingClientRect(), dpr=Math.min(2,devicePixelRatio||1);
  width=bounds.width;height=bounds.height;
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
  view.setTransform(dpr,0,0,dpr,0,0);
  clear();
 }
 function clear(){
  cancelAnimationFrame(frame);frame=0;last=null;
  trail.length=0;sparks.length=0;
  view.clearRect(0,0,width,height);
 }
 function glow(x,y,r,alpha){
  const light=view.createRadialGradient(x,y,0,x,y,r);
  light.addColorStop(0,'#fff3ce');
  light.addColorStop(.24,'#ffd18c');
  light.addColorStop(.63,'#d89d4c70');
  light.addColorStop(1,'#d89d4c00');
  view.globalAlpha=alpha;
  view.fillStyle=light;
  view.fillRect(x-r,y-r,r*2,r*2);
 }
 function render(now){
  frame=0;
  while(trail.length&&now-trail[0].time>=lifetime)trail.shift();
  while(sparks.length&&now-sparks[0].time>=lifetime)sparks.shift();
  view.clearRect(0,0,width,height);
  for(let i=1;i<trail.length;i++){
   const a=trail[i-1],b=trail[i];
   if(b.break)continue;
   const strength=1-Math.max(0,now-a.time)/lifetime;
   view.globalAlpha=strength*strength*.54;
   view.strokeStyle='#e4af66';
   view.lineWidth=.7+1.5*strength;
   view.lineCap='round';
   view.beginPath();view.moveTo(a.x,a.y);view.lineTo(b.x,b.y);view.stroke();
  }
  for(const spark of sparks){
   const age=Math.max(0,now-spark.time);
   glow(spark.x+spark.dx*age,spark.y+spark.dy*age,spark.r,(1-age/lifetime)**2*.66);
  }
  const head=trail.at(-1);
  if(head)glow(head.x,head.y,10,(1-Math.max(0,now-head.time)/lifetime)**1.5*.82);
  view.globalAlpha=1;
  if(trail.length||sparks.length)frame=requestAnimationFrame(render);
 }
 function move(e){
  if(e.pointerType!=='mouse'||!enabled.matches)return;
  const x=e.clientX,y=e.clientY,time=performance.now();
  const distance=last?Math.hypot(x-last.x,y-last.y):0;
  if(last&&distance<2)return;
  const fresh=!last||time-last.time>120||distance>165;
  trail.push({x,y,time,break:fresh});
  if(!fresh&&distance>6){
   const angle=Math.atan2(y-last.y,x-last.x)+(++sparkleIndex%2?1:-1)*1.4;
   sparks.push({x:(x+last.x)/2,y:(y+last.y)/2,time,dx:Math.cos(angle)*.024,dy:Math.sin(angle)*.024,r:2.5+sparkleIndex%4*.65});
  }
  if(trail.length>90)trail.shift();
  if(sparks.length>60)sparks.shift();
  last={x,y,time};
  if(!frame)frame=requestAnimationFrame(render);
 }

 resize();
 window.addEventListener('resize',resize);
 window.addEventListener('pointermove',move,{passive:true});
 window.addEventListener('blur',clear);
 document.documentElement.addEventListener('pointerleave',()=>{last=null;});
 enabled.addEventListener('change',clear);
})();
