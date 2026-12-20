const S=require('../analysis.js');
// A person facing the camera (their right is picture-left, x negative; front is z negative; y is down).
function pose(mod){ const w=[]; for(let i=0;i<33;i++) w.push({x:0,y:0,z:0,visibility:1});
 const set=(j,x,y,z)=>{w[j]={x,y,z,visibility:1}};
 set(11,.2,-.5,0);set(12,-.2,-.5,0);set(23,.12,0,0);set(24,-.12,0,0);set(7,.07,-.72,0);set(8,-.07,-.72,0);set(0,0,-.7,-.1);
 set(25,.12,.45,0);set(26,-.12,.45,0);set(27,.12,.9,0);set(28,-.12,.9,0);set(29,.12,.95,.05);set(30,-.12,.95,.05);set(31,.12,.97,-.2);set(32,-.12,.97,-.2);
 // arms: upper arm down, forearm forward (elbow 90), palms down
 set(13,.2,-.2,0);set(15,.2,-.2,-.25); set(14,-.2,-.2,0);set(16,-.2,-.2,-.25);
 // right hand palm down: index toward midline (+x), pinky outward; left: index toward midline (-x)
 set(20,-.2+.04,-.2,-.33);set(18,-.2-.04,-.2,-.33); set(19,.2-.04,-.2,-.33);set(17,.2+.04,-.2,-.33);
 mod&&mod(set,w); return w; }
function run(name,mod,keys){ const world=[],fr=[],times=[]; for(let i=0;i<10;i++){world.push(pose(mod)); fr.push(world[i].map(()=>({x:.5,y:.5,visibility:1}))); times.push(i/30);} 
 const tr=S._buildTrack(fr,times,100,100,world), L=S._jointSeries(tr); console.log(name.padEnd(34), keys.map(k=>k+'='+Math.round(L.find(s=>s.key===k).values[5])).join('  ')); }
const K=['rightPron','leftPron','rightWristFlex','leftWristFlex','rightWristDev','leftWristDev'];
run('palms down (expect pron +90)',null,K);
run('palms up (expect pron -90)',s=>{s(20,-.24,-.2,-.33);s(18,-.16,-.2,-.33);s(19,.24,-.2,-.33);s(17,.16,-.2,-.33)},K);
run('thumbs up (expect pron 0)',s=>{s(20,-.2,-.24,-.33);s(18,-.2,-.16,-.33);s(19,.2,-.24,-.33);s(17,.2,-.16,-.33)},K);
run('palms down, hands drop (flex +)',s=>{s(20,-.16,-.14,-.31);s(18,-.24,-.14,-.31);s(19,.16,-.14,-.31);s(17,.24,-.14,-.31)},K);
run('palms down, hands lift (ext -)',s=>{s(20,-.16,-.26,-.31);s(18,-.24,-.26,-.31);s(19,.16,-.26,-.31);s(17,.24,-.26,-.31)},K);
const B=['trunkFlex','trunkSide','twist','neckFlex','rightShFlex','rightShAbd','leftShAbd','rightElbow','rightShRot','leftShRot','rightHipFlex','rightKnee','rightAnkle','leftHipAbd'];
run('neutral stand',null,B);
run('bend forward 30',(s,w)=>{for(const j of [11,12,7,8,0,13,14,15,16,17,18,19,20]){const p=w[j]; const y=p.y, z=p.z; const a=30*Math.PI/180; p.y=y*Math.cos(a)-0; p.z=z+y*Math.sin(a);} },['trunkFlex','trunkSide','rightHipFlex']);
run('right arm out to side',s=>{s(14,-.5,-.5,0);s(16,-.75,-.5,0);s(20,-.83,-.5,-.04);s(18,-.83,-.5,.04)},['rightShAbd','rightShFlex','rightElbow']);
run('right arm forward',s=>{s(14,-.2,-.5,-.3);s(16,-.2,-.5,-.55)},['rightShFlex','rightShAbd']);
run('forearms across belly (int rot +)',s=>{s(16,.05,-.2,0);s(15,-.05,-.2,0)},['rightShRot','leftShRot']);
run('forearms out to side (ext rot -)',s=>{s(16,-.45,-.2,0);s(15,.45,-.2,0)},['rightShRot','leftShRot']);
run('right knee bent 90, thigh fwd',s=>{s(26,-.12,0.02,-.45);s(28,-.12,.45,-.45);s(30,-.12,.5,-.4);s(32,-.12,.52,-.65)},['rightHipFlex','rightKnee','rightAnkle']);
run('toes pointed (plantar -)',s=>{s(32,-.12,1.15,-.1);s(31,.12,1.15,-.1)},['rightAnkle','leftAnkle']);
run('shoulders turned 40',(s,w)=>{const a=40*Math.PI/180;for(const j of [11,12]){const p=w[j];const x=p.x,z=p.z;p.x=x*Math.cos(a)-z*Math.sin(a);p.z=x*Math.sin(a)+z*Math.cos(a);}},['twist']);
