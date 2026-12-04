const chapters = [
 ['溶解–扩散','PPT 2–3',[
  ['膜 / 水分配 K','水相与脂质相之间的分配影响膜内分子比例。','compare','分配较少','分配较多'],
  ['膜内扩散 D','轨迹展示同一时间内位移范围的差异。','diffuse','扩散较慢','扩散较快'],
  ['有效膜厚 h','其他条件相同时，膜越厚，有效扩散路径越长。','thick','薄膜','厚膜'],
  ['脱溶剂化','进入疏水环境时，溶质需要失去部分水合相互作用。','hydrate','水合外壳','部分脱水'],
  ['P 与 logBB','P 描述跨膜通量能力，logBB 描述脑与血的浓度比。分布终点还可能受到转运等因素影响。','flow','跨膜通量 P','脑 / 血浓度比 logBB']
 ]],
 ['物理化学描述符','PPT 7–8',[
  ['MW · 分子量','比较小分子与大分子。PPT 将大型天然产物和抗生素骨架列为值得检查的误差案例。','size','较小分子','较大分子'],
  ['MR · 摩尔折射率','外层电子云的形变示意可极化性。MR 也与分子体积相关。','polarize','较弱极化','较强极化'],
  ['logP · 亲脂性','logP 是中性物种在辛醇与水之间分配的指标，可作为膜分配的代理。','compare','水相偏好','脂相偏好'],
  ['TPSA · 极性表面积','蓝色区域标记极性表面。水合相互作用影响进入疏水区域的代价。','hydrate','较小极性表面','较大极性表面'],
  ['HBD · 氢键供体','虚线表示供体氢与水分子受体之间暂时形成的氢键。','bond','溶质供体 O–H','水分子受体 O'],
  ['HBA · 氢键受体','虚线表示水分子的供体氢与溶质受体之间暂时形成的氢键。','bond','溶质受体 O','水分子供体 O–H'],
  ['可旋转键 · 构象','绕中心单键转动时，同一分子可访问不同构象。','rotate','中心可旋转键','构象变化']
 ]],
 ['物理先验与残差','PPT 8–11',[
  ['LFER 线性先验','描述符加权求和得到 logBB 的线性预测。七项是 RDKit 代理描述符。','flow','RDKit 描述符 × 系数','线性先验 f(x)'],
  ['共线性与 Ridge','MW 与 MR 在数据中高度相关，正则化只带来很小的报告增益。','correlation','MW / MR · r ≈ 0.98','R² 0.217 → 0.218'],
  ['随机森林残差','训练时从观测值扣除先验形成残差目标，再用 Morgan 指纹学习这一项。','flow','观测 y − 先验 f(x)','Morgan 指纹 → RF 残差'],
  ['合成预测与结果','混合预测是 f(x) + g(z)。报告的 R² 从纯 RF 的 0.471 到混合模型的 0.512，RMSE 从 0.548 到 0.526。','bars','纯 RF · R² 0.471','混合 · R² 0.512']
 ]],
 ['失效机制','PPT 12 · 待验证假设',[
  ['电离与 pKa','电荷状态随 pH、pKa 和官能团而变化，并改变水合与膜分配。PPT 提到脒和咪唑鎓案例，具体误差归因待验证。','charge','中性示意','带电与水合'],
  ['摄取与外排','两条方向相反的动画箭头代表可能的转运过程。PPT 的具体化合物是否涉及转运仍待验证。','transport','摄取方向','外排方向'],
  ['极端尺寸','大型骨架可能挑战线性可加性。PPT 以 4-氟紫杉醇为例，报告 MW 约 872。','size','较小骨架','大型骨架示意']
 ]],
 ['下一步实验','PPT 13–15 · 研究设想',[
  ['电荷、pKa 与 logD','logD 对应给定 pH 下各电离状态的总体分配。动画用中性与带电粒子示意状态比例变化。','distribution','不同 pH 下的状态比例','总体分配 logD'],
  ['膜组成与膜状态','改变脂质种类与排列有序度，可以检验模型能否泛化到新的膜条件。','lipids','组成 A · 更有序','组成 B · 更松散'],
  ['被动转运与 PAMPA','让示意分子跨过人工膜，从供体侧进入受体侧。受控双层实验也可用于检验膜条件的作用。','pampa','供体水相','受体水相'],
  ['分子图与物理约束','图神经网络沿键传递信息。PPT 提议比较描述符基线，并在依据充分时加入物理约束。','graph','原子与化学键','沿键聚合信息']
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
 const [name,notes]=chapters[activeChapter][2][i];
 title.textContent=name;
 description.textContent=notes;
 field.setAttribute('aria-label',name+'动画');
 [...selections.children].forEach((button,index)=>button.setAttribute('aria-pressed',String(i===index)));
 drawScene();
}
function updateChapter(i){
 activeChapter=i;
 [...panel.children].forEach((button,index)=>button.setAttribute('aria-pressed',String(i===index)));
 study.querySelector('#slide-ref').textContent=chapters[i][1];
 buttons(selections,chapters[i][2].map(scene=>scene[0]),0,updateScene);
 updateScene(0);
}
function circle(x,y,r,color){
 pen.fillStyle=color;pen.beginPath();pen.arc(x,y,r,0,Math.PI*2);pen.fill();
}
function line(x,y,xx,yy,color,width=2){
 pen.strokeStyle=color;pen.lineWidth=width;pen.beginPath();pen.moveTo(x,y);pen.lineTo(xx,yy);pen.stroke();
}
function text(x,y,value,color=colors.muted,size=15){
 pen.font=size+'px system-ui,sans-serif';pen.textAlign='center';pen.fillStyle=color;pen.fillText(value,x,y);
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
 const [name,,kind,left,right]=chapters[activeChapter][2][activeScene];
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
  text(320,64,'供体水相');text(320,255,'受体水相');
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
   text(320,208,'短暂氢键',colors.gold);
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
   text(495,112+i*68,i?'混合 .512':'RF .471',i?colors.silver:colors.steel);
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
  text(320,250,'金色：中性　蓝色：带电',colors.silver);
 }else{
  const labels=activeChapter===0?['水相','脂质膜','另一侧水相']:name.startsWith('LFER')?['7 项描述符','乘以拟合系数','求和 → f(x)']:['计算 e = y − f(x)','编码 Morgan 指纹','拟合 g(z)'];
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
  text(320,255,activeChapter===0?'P 与 logBB 描述不同物理量':name.startsWith('LFER')?'logBB ≈ β₀ + Σ βⱼxⱼ':'训练目标：先验未解释的部分',colors.silver);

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
toggle.onclick=()=>{running=!running;toggle.textContent=running?'暂停':'播放'};
study.querySelector('#study-replay').onclick=()=>{elapsed=0;drawScene()};
toggle.textContent=running?'暂停':'播放';
buttons(panel,chapters.map(chapter=>chapter[0]),0,updateChapter);
updateChapter(0);
new ResizeObserver(resizeStudy).observe(field);
requestAnimationFrame(animateStudy);
