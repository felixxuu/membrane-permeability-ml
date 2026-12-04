const chapters = [
 ['Solution–diffusion',[
  ['Membrane/water partitioning (K)','Partitioning between water and lipids affects the fraction of molecules in the membrane.','compare','Less partitioning','More partitioning'],
  ['Membrane diffusivity (D)','The trajectories illustrate differences in displacement over the same period.','diffuse','Slower diffusion','Faster diffusion'],
  ['Effective membrane thickness (h)','With other conditions fixed, a thicker membrane increases the effective diffusion distance.','thick','Thin membrane','Thick membrane'],
  ['Desolvation','A solute can lose some of its hydration interactions as it enters the hydrophobic environment.','hydrate','Hydration shell','Partial desolvation'],
  ['Permeability P and logBB','Permeability describes transport across the membrane. logBB is the log ratio of brain to blood concentrations, which can also reflect processes such as active transport.','flow','Permeability P','Brain-to-blood ratio logBB']
 ]],
 ['Physicochemical descriptors',[
  ['MW · Molecular weight','Compare smaller and larger molecules. Large natural products and antibiotic scaffolds are examples worth investigating in the error analysis.','size','Smaller molecule','Larger molecule'],
  ['MR · Molar refractivity','Deformation of the electron cloud illustrates polarizability. Molar refractivity also relates to molecular volume.','polarize','Weaker polarization','Stronger polarization'],
  ['logP · Lipophilicity','logP describes how a neutral species partitions between octanol and water and can serve as a proxy for membrane partitioning.','compare','Water preference','Lipid preference'],
  ['TPSA · Polar surface area','Blue regions mark polar surfaces. Hydration interactions affect the cost of entering a hydrophobic region.','hydrate','Less polar surface','More polar surface'],
  ['HBD · Hydrogen-bond donor','The dashed line shows a transient hydrogen bond between the solute donor hydrogen and the water oxygen.','bond','Solute donor O–H','Water acceptor O'],
  ['HBA · Hydrogen-bond acceptor','The dashed line shows a transient hydrogen bond between a water donor hydrogen and the solute acceptor.','bond','Solute acceptor O','Water donor O–H'],
  ['Rotatable bonds · Conformation','Rotation around a single bond lets the same molecule adopt different conformations.','rotate','Central rotatable bond','Changing conformation']
 ]],
 ['Physical prior and residuals',[
  ['LFER linear prior','A weighted sum of seven RDKit proxy descriptors gives a linear prediction of logBB.','flow','RDKit descriptors × weights','Linear prior f(x)'],
  ['Collinearity and ridge regression','MW and MR are highly correlated in the dataset. Ridge regularization produced a small reported improvement.','correlation','MW / MR · r ≈ 0.98','R² 0.217 → 0.218'],
  ['Random forest residuals','During training, subtract the prior prediction from the observed value to form a residual target. Fit that target using Morgan fingerprints.','flow','Observation y − prior f(x)','Morgan fingerprints → RF residual'],
  ['Hybrid prediction and results','The hybrid prediction is f(x) + g(z). The reported R² increased from 0.471 for the RF baseline to 0.512 for the hybrid, while RMSE fell from 0.548 to 0.526.','bars','RF baseline · R² 0.471','Hybrid · R² 0.512']
 ]],
 ['Potential failure mechanisms',[
  ['Ionization and pKa','Charge state depends on pH, pKa, and functional groups. It affects hydration and membrane partitioning. The proposed explanations for the amidine and imidazolium cases still need verification.','charge','Neutral state','Charged and hydrated'],
  ['Uptake and efflux','Opposing arrows illustrate possible transport directions. Transporter involvement for the specific compounds remains unverified.','transport','Uptake direction','Efflux direction'],
  ['Extreme molecular size','Large scaffolds may challenge linear additivity. 4-Fluoropaclitaxel is an example of a large scaffold considered in the model error analysis.','size','Smaller scaffold','Large scaffold']
 ]],
 ['Proposed experiments',[
  ['Charge, pKa, and logD','logD describes overall partitioning across ionization states at a given pH. Neutral and charged particles illustrate changing state fractions.','distribution','Ionization by pH','Overall partitioning logD'],
  ['Membrane composition and state','Changing lipid composition and packing order can test whether the model generalizes to new membrane conditions.','lipids','Composition A · More ordered','Composition B · Less ordered'],
  ['Passive transport and PAMPA','Follow molecules from the donor side through an artificial membrane to the acceptor side. Controlled bilayer experiments can also probe the effects of membrane conditions.','pampa','Donor phase','Acceptor phase'],
  ['Molecular graphs and constraints','A graph neural network passes messages along bonds. The proposed work compares it with descriptor baselines and adds physical constraints where justified.','graph','Atoms and bonds','Aggregation along bonds']
 ]]
];
const colors={silver:'#d4e0e5',steel:'#849faf',gold:'#e4c491',blue:'#87b6d0',muted:'#a8b9c6'};
const study=document.querySelector('#physical-chapters');
const panel=study.querySelector('#chapter-tabs'), selections=study.querySelector('#scene-tabs');
const field=study.querySelector('canvas'), pen=field.getContext('2d');
const title=study.querySelector('h3'), description=study.querySelector('#scene-description');
const toggle=study.querySelector('#study-play');
let activeChapter=0, activeScene=0, elapsed=0, previous=0;
let running=!matchMedia('(prefers-reduced-motion: reduce)').matches;

function buttons(container,labels,active,callback){
 container.replaceChildren(...labels.map((label,i)=>{
  const button=document.createElement('button');
  button.textContent=label;
  button.setAttribute('aria-pressed',String(i===active));
  button.onclick=()=>callback(i);
  return button;
 }));
}
function updateScene(i){
 activeScene=i;elapsed=0;
 const [name,notes]=chapters[activeChapter][1][i];
 title.textContent=name;
 description.textContent=notes;
 field.setAttribute('aria-label',name+' animation');
 [...selections.children].forEach((button,index)=>button.setAttribute('aria-pressed',String(i===index)));
 drawScene();
}
function updateChapter(i){
 activeChapter=i;
 [...panel.children].forEach((button,index)=>button.setAttribute('aria-pressed',String(i===index)));
 buttons(selections,chapters[i][1].map(scene=>scene[0]),0,updateScene);
 updateScene(0);
}
function circle(x,y,r,color){
 pen.fillStyle=color;pen.beginPath();pen.arc(x,y,r,0,Math.PI*2);pen.fill();
}
function line(x,y,xx,yy,color,width=2){
 pen.strokeStyle=color;pen.lineWidth=width;pen.beginPath();pen.moveTo(x,y);pen.lineTo(xx,yy);pen.stroke();
}
function text(x,y,value,color=colors.muted,size=15){
 pen.font=size+'px system-ui,sans-serif';pen.textAlign='center';pen.fillStyle=color;pen.fillText(value,x,y,290);
}
function atom(x,y,r,color){
 const g=pen.createRadialGradient(x-r*.28,y-r*.32,r*.07,x,y,r);
 g.addColorStop(0,'#f7f5ef');g.addColorStop(.4,color);g.addColorStop(1,'#233a47');
 circle(x,y,r,g);
}
function molecule(x,y,r,angle,color=colors.gold){
 for(let j=0;j<3;j++){
  const a=angle+j*Math.PI*2/3;
  const xx=x+Math.cos(a)*r*1.5,yy=y+Math.sin(a)*r*1.25;
  line(x,y,xx,yy,color,3);atom(xx,yy,r*.49,color);
 }
 atom(x,y,r*.78,color);
}
function membrane(x1,x2,y,half,t,loose=false){
 for(let i=0;i<=Math.floor((x2-x1)/17);i++){
  const x=x1+i*17;
  for(const side of [-1,1]){
   const drift=Math.sin(i*.7+t*3)*(loose?7:2);
   const head=y+side*half+drift;
   line(x-2,head,x-4+drift,y+side*3,colors.steel,1.5);
   line(x+2,head,x+4+drift,y+side*3,colors.steel,1.5);
   atom(x,head,4.7,loose&&i%3===0?colors.gold:colors.silver);
  }
 }
}
function arrow(x,y,xx,yy,color){
 const a=Math.atan2(yy-y,xx-x);
 line(x,y,xx,yy,color,2);
 for(const dir of [-1,1])line(xx,yy,xx-Math.cos(a+dir*.55)*10,yy-Math.sin(a+dir*.55)*10,color,2);
}
function hydrate(x,y,r,t,count){
 for(let i=0;i<count;i++){
  const a=i*Math.PI*2/count+t*.85;
  const xx=x+Math.cos(a)*r,yy=y+Math.sin(a)*r;
  atom(xx,yy,4.2,colors.blue);
  circle(xx+4,yy-4,1.8,colors.silver);circle(xx-4,yy-4,1.8,colors.silver);
 }
}
function drawScene(){
 if(!field.width||!field.height)return;
 const [name,,kind,left,right]=chapters[activeChapter][1][activeScene];
 const s=Math.min(field.width/640,field.height/300);
 pen.setTransform(1,0,0,1,0,0);pen.clearRect(0,0,field.width,field.height);
 pen.setTransform(s,0,0,s,(field.width-640*s)/2,(field.height-300*s)/2);
 const t=elapsed, p=(t%4)/4, a=t*2, wave=(1+Math.sin(a))*.5;
 for(let x=20;x<640;x+=20)for(let y=20;y<300;y+=20)circle(x,y,1,'#acc5d020');
 text(160,35,left);text(480,35,right);
 if(kind==='compare'){
  for(const center of [160,480]){
   membrane(center-105,center+105,155,33,t);
   for(let i=0;i<14;i++){
    const inside=i<(center===160?3:10);
    const x=center-90+(i*29)%180+Math.sin(a+i)*6;
    const y=inside?145+i%4*7:(i%2?84:222)+Math.cos(a+i)*10;
    atom(x,y,inside?5.7:4.7,colors.gold);
   }
  }
 }else if(kind==='pampa'){
  membrane(142,500,155,27,t);
  for(let i=0;i<13;i++){
   const progress=(p+i*.075)%1;
   atom(163+i*26+Math.sin(a+i)*4,74+progress*155,6,colors.gold);
  }
  text(320,64,'Donor phase');text(320,255,'Acceptor phase');
 }else if(['thick','lipids','transport'].includes(kind)){
  membrane(119,306,150,kind==='thick'?16:29,t);
  membrane(337,527,150,kind==='thick'?48:29,t,kind==='lipids');
  const top=65,bottom=237;
  if(kind==='transport'){
   for(const x of [225,440]){
    pen.fillStyle='#627b89';pen.beginPath();pen.roundRect(x-15,112,30,76,13);pen.fill();
   }
   arrow(183,85,183,218,colors.gold);arrow(482,218,482,85,colors.blue);
  }
  molecule(225,top+(bottom-top)*p,10,a);
  const second=kind==='transport'?bottom-(bottom-top)*p:top+(bottom-top)*(kind==='thick'?p*.75:p);
  molecule(440,second,10,-a,colors.silver);
 }else if(kind==='diffuse'){
  line(320,60,320,246,'#3e535e');
  for(const [center,range] of [[160,28],[480,100]]){
   for(let i=25;i>0;i--){
    const b=a-i*.15;
    circle(center+Math.sin(b*1.7)*range,150+Math.cos(b*2.3)*range*.54,1+i*.04,'rgba(132,159,175,'+(.4-i*.013)+')');
   }
   molecule(center+Math.sin(a*1.7)*range,150+Math.cos(a*2.3)*range*.54,10,a);
  }
 }else if(['hydrate','charge','size','polarize'].includes(kind)){
  for(const x of [160,480]){
   const rightSide=x===480,r=kind==='size'&&rightSide?36:23;
   if(kind==='polarize'||(kind==='hydrate'&&name.startsWith('TPSA'))){
    pen.save();pen.translate(x+wave*(rightSide?12:3),142);pen.scale(1+wave*(rightSide?.38:.09),.82);circle(0,0,rightSide?55:43,'#87b6d042');pen.restore();
   }
   if(kind==='hydrate'||(kind==='charge'&&rightSide)){
    const count=kind==='charge'?11:name.startsWith('TPSA')?(rightSide?12:5):(rightSide?Math.max(0,8-Math.floor(p*10)):11);
    hydrate(x,142,54+Math.sin(a)*5,t,count);
   }
   molecule(x,142,r,a);
   if(kind==='charge')text(x,226,rightSide?'+':'0',colors.silver,27);
  }
 }else if(kind==='bond'){
  const donorX=name.startsWith('HBD')?160:480;
  const hydrogenX=donorX===160?203:437;
  const acceptorX=donorX===160?433-wave*112:207+wave*112;
  line(donorX,145,hydrogenX,145,colors.silver,5);atom(donorX,145,21,colors.blue);atom(hydrogenX,145,9,colors.gold);
  atom(acceptorX,145,21,colors.steel);
  if(wave>.33){
   pen.setLineDash([5,7]);line(hydrogenX,145,acceptorX,145,colors.gold,2);pen.setLineDash([]);
   text(320,208,'Transient hydrogen bond',colors.gold);
  }
 }else if(kind==='rotate'||kind==='graph'){
  const nodes=kind==='rotate'?[[150,150],[255,150],[370,150],[460,150+Math.sin(a)*65],[504,150-Math.sin(a)*51]]:[[140,150],[235,96],[235,205],[340,150],[455,92],[500,205]];
  const edges=kind==='rotate'?[[0,1],[1,2],[2,3],[2,4]]:[[0,1],[0,2],[1,3],[2,3],[3,4],[3,5]];
  for(const [i,j] of edges){
   line(...nodes[i],...nodes[j],i===1&&kind==='rotate'?colors.gold:colors.steel,4);
   if(kind==='graph')circle(nodes[i][0]+(nodes[j][0]-nodes[i][0])*p,nodes[i][1]+(nodes[j][1]-nodes[i][1])*p,5,colors.gold);
  }
  nodes.forEach(([x,y],i)=>atom(x,y,12,i%2?colors.silver:colors.blue));
 }else if(kind==='correlation'){
  line(80,223,548,223,colors.muted);line(80,223,80,65,colors.muted);
  for(let i=0;i<36;i++){
   const x=92+i*12,y=215-i*3.8+Math.sin(i*7)*9;
   circle(x,y,3+Math.max(0,1-Math.abs(i/36-p)*9)*3,i/36<p?colors.silver:colors.steel);
  }
 }else if(kind==='bars'){
  const values=[.471,.512];
  values.forEach((value,i)=>{
   const width=390*value/.6*Math.min(1,p*2.5);
   pen.fillStyle=i?colors.silver:colors.steel;pen.fillRect(115,95+i*68,width,22);
   text(495,112+i*68,i?'Hybrid .512':'RF .471',i?colors.silver:colors.steel);
  });
  text(320,250,'RMSE  0.548 → 0.526',colors.gold);
 }else if(kind==='distribution'){
  for(let i=0;i<24;i++){
   const group=i<12?0:1,j=i%12;
   const charged=j<(group?2+wave*7:9-wave*7);
   const x=110+group*274+j%4*39+Math.sin(a+j)*4,y=95+Math.floor(j/4)*42+Math.cos(a+j)*4;
   atom(x,y,9,charged?colors.blue:colors.gold);
   if(charged)text(x,y+4,'+', '#111b23',10);
  }
  text(320,250,'Gold: neutral    Blue: charged',colors.silver);
 }else{
  const labels=activeChapter===0?['Water','Lipid bilayer','Water on far side']:name.startsWith('LFER')?['Seven descriptors','Multiply by weights','Sum → f(x)']:['Compute e = y − f(x)','Encode fingerprints','Fit g(z)'];
  const centers=[113,320,527];
  const index=Math.min(2,Math.floor(p*3));
  centers.forEach((x,i)=>{
   pen.fillStyle=i===index?'#384650':'#1c2a35';
   pen.strokeStyle=i===index?colors.silver:'#597384';
   pen.lineWidth=1.5;pen.beginPath();pen.roundRect(x-84,99,168,93,14);pen.fill();pen.stroke();
   text(x,151,labels[i],i===index?colors.silver:colors.muted,15);
   if(i<2)arrow(x+87,146,x+119,146,colors.steel);
  });
  circle(113+p*414,218,5,colors.gold);
  text(320,255,activeChapter===0?'P and logBB describe different quantities':name.startsWith('LFER')?'logBB ≈ β₀ + Σ βⱼxⱼ':'Training target: residual from the physical prior',colors.silver);

 }
}
function resizeStudy(){
 const rect=field.getBoundingClientRect(),dpr=Math.min(2,devicePixelRatio||1);
 field.width=Math.max(1,Math.round(rect.width*dpr));
 field.height=Math.max(1,Math.round(rect.height*dpr));
 drawScene();
}
function animateStudy(now){
 if(running&&previous){elapsed=(elapsed+Math.min(.05,(now-previous)/1000))%24;drawScene()}
 previous=now;requestAnimationFrame(animateStudy);
}
toggle.onclick=()=>{running=!running;toggle.textContent=running?'Pause':'Play'};
study.querySelector('#study-replay').onclick=()=>{elapsed=0;drawScene()};
toggle.textContent=running?'Pause':'Play';
buttons(panel,chapters.map(chapter=>chapter[0]),0,updateChapter);
updateChapter(0);
new ResizeObserver(resizeStudy).observe(field);
requestAnimationFrame(animateStudy);
