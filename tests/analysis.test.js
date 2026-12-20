const S=require('../analysis.js');
const show=r=>{ if(r.error||!r.swings.length) return console.log('ERR',r.error||r.reason);
 for(const s of r.swings){console.log(s.name,'t:'+Object.values(s.phases).map(i=>r.track.times[i].toFixed(2)).join(',')); for(const m of s.metrics) console.log('  ',m.group,'|',m.label,'=',m.display,'['+m.status+']'); s.tips.forEach(t=>console.log('   *',t.slice(0,70)));}};
console.log('--golf 3D'); show(S.analyze({...S.synthGolf(),sport:'golf',hand:'right',view:'face'}));
console.log('--golf example flaws'); show(S.analyze({...S.synthGolf({ back: 0.72, down: 0.3, turn: 70, sway: 0.21 }),sport:'golf',hand:'right',view:'face'}));
const g=S.synthGolf({fps:30}); delete g.world; console.log('--golf 2D only dtl'); show(S.analyze({...g,sport:'golf',hand:'right',view:'dtl'}));
console.log('--pickle 30'); show(S.analyze({...S.synthPickle({fps:30}),sport:'pickleball',hand:'right'}));
// direct twist test: forearm fixed along x, hand rotates 90deg about it; then forearm also swings 90deg in the plane with no twist
const mk=(roll,sw)=>{const w=[];for(let i=0;i<33;i++)w.push({x:0,y:0,z:0,visibility:1});const a=sw*Math.PI/180,r=roll*Math.PI/180;const d=[Math.cos(a),Math.sin(a),0],e1=[0,0,1],e2=[-Math.sin(a),Math.cos(a),0];
 w[14]={x:0,y:0,z:0,visibility:1};w[16]={x:d[0]*.25,y:d[1]*.25,z:0,visibility:1};const lat=[0,1,2].map(k=>e1[k]*Math.cos(r)+e2[k]*Math.sin(r));
 w[20]={x:w[16].x+lat[0]*.04,y:w[16].y+lat[1]*.04,z:lat[2]*.04,visibility:1};w[18]={x:w[16].x-lat[0]*.04,y:w[16].y-lat[1]*.04,z:-lat[2]*.04,visibility:1};return w;};
for(const [name,fn] of [['roll90',i=>mk(i*3,0)],['swing only',i=>mk(0,i*3)],['both',i=>mk(i*3,i*3)]]){const world=[],fr=[],times=[];for(let i=0;i<=30;i++){world.push(fn(i));fr.push(world[i].map(p=>({x:.5,y:.5,visibility:1})));times.push(i/30);}
 const tr=S._buildTrack(fr,times,100,100,world); console.log(name, S._forearmRoll(tr,S.ARM.right,2,28).toFixed(1),'expect', name==='swing only'?0:78);}
