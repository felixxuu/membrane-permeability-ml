(() => {
 const motion = matchMedia('(prefers-reduced-motion: reduce)');
 if (motion.matches || location.hash) return;

 const overlay = document.querySelector('#scale-intro');
 const surface = document.querySelector('#scale-scene');
 const label = document.querySelector('#scale-label');
 const skip = document.querySelector('#scale-skip');
 const controls = skip.parentElement;
 const view = surface.getContext('2d');
 if (!view) return;

 const silver = '#b8d0da', gold = '#e4c491';
 const duration = 5100;
 const handoffTime = 3500;
 let handedOff = false;
 const start = performance.now();
 let frameId = 0, stage = -1;
 const clamp = value => Math.max(0, Math.min(1, value));
 const ease = value => { const p = clamp(value); return p * p * (3 - 2 * p); };

 function ellipse(x,y,rx,ry,color,fill=false) {
  view.beginPath();
  view.ellipse(x,y,rx,ry,0,0,Math.PI*2);
  if (fill) { view.fillStyle=color; view.fill(); }
  else { view.strokeStyle=color; view.stroke(); }
 }
 function light(x,y,r,inner,outer) {
  const gradient=view.createRadialGradient(x-r*.25,y-r*.32,r*.06,x,y,r);
  gradient.addColorStop(0,inner);gradient.addColorStop(1,outer);
  return gradient;
 }
 function contour(cx,cy,rx,ry,phase) {
  view.beginPath();
  for(let i=0;i<=90;i++){
   const a=i*Math.PI/45;
   const ripple=1+.045*Math.sin(a*7+phase)+.026*Math.cos(a*13-phase);
   const x=cx+Math.cos(a)*rx*ripple,y=cy+Math.sin(a)*ry*ripple;
   if(i===0)view.moveTo(x,y);else view.lineTo(x,y);
  }
  view.closePath();
 }
 function brain() {
  view.save();view.translate(-35,-4);view.rotate(-.14);
  for(let layer=15;layer>0;layer--){
   const z=layer/15;
   contour(z*23,z*16,150*(1-z*.20),91*(1-z*.16),.3);
   view.fillStyle=light(z*23,z*16,150,'#4a6d7d','#0a1922');view.fill();
  }
  contour(0,0,150,91,.3);
  view.fillStyle=light(-22,-12,165,'#91aeb9','#132632');view.fill();view.clip();
  for(let i=0;i<25;i++){
   const y=-105+i*8.8;
   view.beginPath();
   for(let j=0;j<=75;j++){
    const x=-161+j*4.35;
    const yy=y+Math.sin(x*.048+i*.37)*(7+i%4)+Math.cos(x*.022-i*.29)*13;
    if(j===0)view.moveTo(x,yy);else view.lineTo(x,yy);
   }
   view.lineWidth=4.2;view.strokeStyle='#142b38aa';view.stroke();
   view.save();view.translate(-.7,-1.25);view.lineWidth=1.16;view.strokeStyle='#c5dfe277';
   view.beginPath();
   for(let j=0;j<=75;j++){
    const x=-161+j*4.35,y2=y+Math.sin(x*.048+i*.37)*(7+i%4)+Math.cos(x*.022-i*.29)*13;
    if(j===0)view.moveTo(x,y2);else view.lineTo(x,y2);
   }
   view.stroke();view.restore();
  }
  view.restore();
  ellipse(64,-24,31,31,light(64,-24,32,'#e4c49190','#e4c49100'),true);
  ellipse(64,-24,4,4,gold,true);
 }
 function tissue(progress) {
  // Looking down a capillary: distant rings draw first, near cells move past the camera.
  const travel=progress*145;
  for(let i=22;i>=0;i--){
   const z=175+i*30-travel, k=245/z;
   const x=Math.sin(z*.008)*32,y=Math.cos(z*.005)*18;
   const rx=92*k,ry=66*k;
   if(i===22)ellipse(x,y,rx,ry,'#08161f',true);
   ellipse(x,y,rx,ry,i%3===0?'#7097a792':'#365966aa');
   for(let j=0;j<8;j++){
    const a=j*Math.PI/4+i*.38;
    const xx=x+Math.cos(a)*rx,yy=y+Math.sin(a)*ry;
    const r=11*k;
    ellipse(xx,yy,r*1.5,r,light(xx,yy,r*1.5,'#88b0bf','#233c4b'),true);
   }
   if(i%3===0){
    const a=i*2.399,xx=x+Math.cos(a)*rx*.53,yy=y+Math.sin(a)*ry*.56;
    const r=12*k;
    view.save();view.translate(xx,yy);view.rotate(a+progress);
    ellipse(0,0,r*1.54,r*.82,light(0,0,r*1.55,'#dba18e','#603942'),true);
    ellipse(0,0,r*.70,r*.32,'#45283288',true);
    view.restore();
   }
  }
 }
 function cell(progress) {
  view.save();view.translate(6,-1);view.rotate(-.20+progress*.16);view.scale(1,.67);
  const r=135;
  ellipse(0,0,r,r,light(-16,-12,153,'#a2bfca','#172c3b'),true);
  view.save();view.beginPath();view.arc(0,0,r,0,Math.PI*2);view.clip();
  const points=[];
  const yaw=progress*.9-.32;
  for(let i=0;i<96;i++){
   const z=1-2*(i+.5)/96,ring=Math.sqrt(1-z*z),a=i*2.39996;
   const x=Math.cos(a)*ring,y=Math.sin(a)*ring;
   const depth=z*Math.cos(yaw)-x*Math.sin(yaw);
   if(depth<-.14)continue;
   const xx=(x*Math.cos(yaw)+z*Math.sin(yaw))*126,yy=y*126;
   points.push({xx,yy,depth,i});
  }
  points.sort((a,b)=>a.depth-b.depth);
  const sceneAlpha=view.globalAlpha;
  ellipse(-34,8,51,45,light(-34,8,55,'#c1d4de','#486478'),true);
  for(const {xx,yy,depth,i} of points){
   view.globalAlpha=sceneAlpha*(.30+.50*depth);
   const size=2.4+depth*4.3+(i%4)*.7;
   ellipse(xx,yy,size,size*.7,light(xx,yy,size,'#d7eaf1','#456c7e'),true);
  }
  view.restore();
  view.lineWidth=1.7;ellipse(0,0,r,r,'#bad7e1b0');ellipse(0,0,r-4,r-4,'#88b6c64a');
  view.restore();
 }
 const scenes=[brain,tissue,cell];
 const names=['Brain','Brain tissue · capillary','Endothelial cell','Cell membrane'];

 function handoff() {
  if(handedOff)return;
  handedOff=true;
  if(!motion.matches&&playing)seek(2.65);
  introHolding=false;
 }
 function end() {
  if (overlay.hidden) return;
  cancelAnimationFrame(frameId);
  const focusedSkip=document.activeElement===skip;
  overlay.hidden=true;
  document.removeEventListener('keydown', onKey);
  motion.removeEventListener('change', end);
  if(focusedSkip) play.focus({preventScroll:true});
  handoff();
 }
 function onKey(event) {
  if(event.key==='Escape') end();
 }
 function render(now) {
  const elapsed=Math.max(0,now-start);
  if(elapsed>=duration){end();return;}
  const w=surface.clientWidth,h=surface.clientHeight;
  const pixelRatio=Math.min(2,devicePixelRatio||1);
  if(surface.width!==Math.round(w*pixelRatio)||surface.height!==Math.round(h*pixelRatio)){
   surface.width=Math.round(w*pixelRatio);surface.height=Math.round(h*pixelRatio);
  }
  view.setTransform(pixelRatio,0,0,pixelRatio,0,0);view.clearRect(0,0,w,h);
  const scale=Math.min(w/430,h/250);
  const timeline=elapsed/1250;
  const index=Math.min(2,Math.floor(timeline));
  const progress=clamp(timeline-index);
  const blend=index<2?ease((progress-.54)/.46):0;
  const membraneMix=ease((elapsed-handoffTime)/(duration-handoffTime));
  if(elapsed>=handoffTime){
   handoff();
   // Reuse the already-rendering hero so the last intro frame is the live view.
   view.drawImage(canvas,0,0,w,h);
  }
  const next=elapsed>=3950?3:index;
  if(stage!==next){stage=next;label.textContent=names[next];}
  controls.style.opacity=String(1-ease((elapsed-4600)/500));
  view.save();
  view.globalAlpha=1-membraneMix;
  const backdrop=view.createRadialGradient(w*.49,h*.44,0,w*.49,h*.44,Math.max(w,h)*.64);
  backdrop.addColorStop(0,'#23384582');backdrop.addColorStop(.70,'#101b2460');backdrop.addColorStop(1,'#0d171f70');
  view.fillStyle=backdrop;view.fillRect(0,0,w,h);
  for(let i=1;i<=58;i++){
   const x=(i*151.89)%w,y=(i*137.43)%h;
   const drift=Math.sin(elapsed*.003+i)*4;
   ellipse(x+drift,y,1+i%4*.38,1+i%4*.38,'#b6d3df27',true);
  }
  const paint=(scene,zoom,alpha,part)=>{
   view.save();view.globalAlpha*=alpha;view.translate(w/2,h*.47);view.scale(scale*zoom,scale*zoom);scene(part);view.restore();
  };
  const approach=index===2?ease((elapsed-3300)/1800)*.75:0;
  paint(scenes[index],.86+ease(progress)*.64+approach,1-blend,progress);
  if(blend>0) paint(scenes[index+1],.72+.19*blend,blend,0);
  view.restore();
  frameId=requestAnimationFrame(render);
 }
 skip.addEventListener('click',end,{once:true});
 document.addEventListener('keydown',onKey);
 motion.addEventListener('change',end,{once:true});
 introHolding=true;
 overlay.hidden=false;
 frameId=requestAnimationFrame(render);
})();
