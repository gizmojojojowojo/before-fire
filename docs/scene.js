/* Lidar neighbourhood viewer. Plain WebGL2, no libraries.
   Point record (10 bytes): x,y,z,home as uint16, class,height as uint8.
   Pass 1 draws points to a texture with depth. Pass 2 adds eye-dome lighting, so form comes from depth alone. */
const VS = `#version 300 es
precision highp float; precision highp int;
layout(location=0) in uvec4 a; layout(location=1) in uvec2 b;
uniform mat4 uVP; uniform vec3 uC; uniform vec2 uHalf; uniform float uAfter,uPx,uMode; uniform int uSel,uHov;
uniform sampler2D uHomes; uniform vec3 uPal[14];
out vec3 vCol;
void main(){
  vec3 p=vec3(float(a.x)*.02-uHalf.x,float(a.y)*.02-uHalf.y,float(a.z)*.01); int h=int(a.w); uint c=b.x; float t=float(b.y)/8.;
  vec3 before,after; float size=1.;
  if(c==1u){before=uPal[0];after=uPal[7];size=1.35;}
  else if(c==2u){before=mix(uPal[0],uPal[1],.55);after=mix(uPal[7],uPal[8],.4);size=1.15;}
  else if(c==3u){float k=clamp(t/16.,0.,1.);before=mix(uPal[1],uPal[2],k);after=mix(uPal[7],uPal[8],.45+.55*k);size=1.2;}
  else {before=uPal[3];after=uPal[9];}
  float go=uAfter;
  if(c==4u&&h>0&&h<65535){
    vec4 m=texelFetch(uHomes,ivec2(h%512,h/512),0);
    go=smoothstep(0.,1.,clamp(uAfter*1.6-m.w*.6,0.,1.));
    float kind=floor(m.y*.5+.01),lost=m.y-2.*kind; bool home=kind<.5||kind>2.5; size=1.25;   // 0 home, 1 other with a record, 2 no record, 3 units disagree
    before=home?mix(uPal[4],mix(uPal[5],uPal[6],m.z),uMode):uPal[3];
    after=kind>1.5?uPal[9]:lost>.5?uPal[10]:uPal[11];
    if(lost>.5) p.z=mix(p.z,m.x+.25+fract(p.z*7.)*.5,go);
    if(h==uSel||h==uHov){before=uPal[12];after=uPal[12];size=1.5;}
  }
  vCol=mix(before,after,go);
  gl_Position=uVP*vec4(p-uC,1.); gl_PointSize=clamp(size*uPx/gl_Position.w,1.,22.);
}`;
const FS = `#version 300 es
precision highp float; in vec3 vCol; out vec4 o;
void main(){vec2 q=gl_PointCoord-.5; if(dot(q,q)>.25) discard; o=vec4(vCol,1.);}`;
const VQ = `#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(p*2.-1.,0.,1.);}`;
const FQ = `#version 300 es
precision highp float; uniform sampler2D uT,uD; uniform vec2 uNF; uniform float uS,uR; out vec4 o;
float L(float d){return log2(2.*uNF.x*uNF.y/(uNF.y+uNF.x-(2.*d-1.)*(uNF.y-uNF.x)));}
void main(){ivec2 p=ivec2(gl_FragCoord.xy),s=textureSize(uD,0); float d=texelFetch(uD,p,0).r; vec4 c=texelFetch(uT,p,0);
  if(d>=1.){o=vec4(0.);return;}
  float z=L(d),e=0.; int r=int(uR);
  ivec2 n[8]=ivec2[8](ivec2(r,0),ivec2(-r,0),ivec2(0,r),ivec2(0,-r),ivec2(r,r),ivec2(-r,r),ivec2(r,-r),ivec2(-r,-r));
  for(int i=0;i<8;i++){float q=texelFetch(uD,clamp(p+n[i],ivec2(0),s-1),0).r; if(q<1.) e+=max(0.,z-L(q));}
  float k=exp(-e*uS); o=vec4(c.rgb*mix(vec3(.10,.05,.32),vec3(1.),k),1.);}`;

const mul=(a,b)=>{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o};
const rgb=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)/255);

export class Scene{
  constructor(canvas,palette,{onHover,onSelect,onView}={}){
    this.cv=canvas;this.on={onHover,onSelect,onView};this.after=0;this.mode=0;this.sel=0;this.hov=0;this.n=0;this.homes=null;
    this.cam={yaw:-.6,pitch:.62,dist:900,x:0,y:0,z:20};this.still=matchMedia('(prefers-reduced-motion:reduce)').matches;
    const gl=this.gl=canvas.getContext('webgl2',{alpha:true,antialias:false,premultipliedAlpha:true,powerPreference:'high-performance'});
    if(!gl) throw new Error('no-webgl2');
    this.p1=this.prog(VS,FS);this.p2=this.prog(VQ,FQ);this.pal=palette.flatMap(rgb);this.vao=gl.createVertexArray();this.buf=gl.createBuffer();this.ht=gl.createTexture();this.empty=gl.createVertexArray();
    this.ro=new ResizeObserver(()=>this.size());this.ro.observe(canvas);this.size();this.bind();
    canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();this.dead=true});
  }
  prog(v,f){const gl=this.gl,p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){const h=gl.createShader(t);gl.shaderSource(h,s);gl.compileShader(h);if(!gl.getShaderParameter(h,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(h));gl.attachShader(p,h)}gl.linkProgram(p);const u={};for(let i=0,n=gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i<n;i++){const a=gl.getActiveUniform(p,i).name.replace('[0]','');u[a]=gl.getUniformLocation(p,a)}return{p,u}}
  size(){const gl=this.gl,d=Math.min(devicePixelRatio||1,2),w=Math.max(2,Math.round(this.cv.clientWidth*d)),h=Math.max(2,Math.round(this.cv.clientHeight*d));if(w===this.w&&h===this.h)return;this.w=this.cv.width=w;this.h=this.cv.height=h;this.d=d;
    for(const k of['tc','td'])if(this[k])gl.deleteTexture(this[k]);this.fb??=gl.createFramebuffer();
    const T=(i,f,t)=>{const x=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,x);gl.texImage2D(gl.TEXTURE_2D,0,i,w,h,0,f,t,null);for(const q of[gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,q,gl.NEAREST);for(const q of[gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,q,gl.CLAMP_TO_EDGE);return x};
    this.tc=T(gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE);this.td=T(gl.DEPTH_COMPONENT24,gl.DEPTH_COMPONENT,gl.UNSIGNED_INT);
    gl.bindFramebuffer(gl.FRAMEBUFFER,this.fb);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,this.tc,0);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,this.td,0);this.draw()}
  /* meta: {W,H,n}; homes: [{x,y,g,lost,kind,v}], index = building id - 1. Points are in random order, so a partial download is a sparse but complete neighbourhood. */
  begin(meta,homes){const gl=this.gl;this.meta=meta;this.homes=homes;this.sel=this.hov=0;this.n=0;this.cap=Math.min(meta.n,(Math.min(innerWidth,innerHeight)<520||(navigator.hardwareConcurrency||8)<4)?600000:1400000);this.fed=0;this.rest=null;
    gl.bindVertexArray(this.vao);gl.bindBuffer(gl.ARRAY_BUFFER,this.buf);gl.bufferData(gl.ARRAY_BUFFER,this.cap*10,gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.vertexAttribIPointer(0,4,gl.UNSIGNED_SHORT,10,0);gl.enableVertexAttribArray(1);gl.vertexAttribIPointer(1,2,gl.UNSIGNED_BYTE,10,8);gl.bindVertexArray(null);
    this.values();const zs=homes.map(h=>h.g).sort((a,b)=>a-b);this.cam.z=zs[zs.length>>1]||10;this.cam.x=this.cam.y=0;this.paint1()}
  feed(u8){const gl=this.gl,room=this.cap*10-this.fed;if(room<=0)return false;if(u8.length>room)u8=u8.subarray(0,room);gl.bindBuffer(gl.ARRAY_BUFFER,this.buf);gl.bufferSubData(gl.ARRAY_BUFFER,this.fed,u8);this.fed+=u8.length;this.n=Math.floor(this.fed/10);this.draw();return this.fed<this.cap*10}
  paint1(){this.gl.bindFramebuffer(this.gl.FRAMEBUFFER,null);this.gl.clearColor(0,0,0,0);this.gl.clear(this.gl.COLOR_BUFFER_BIT)}
  values(){const gl=this.gl,a=new Float32Array(512*16*4),W=this.meta.W;this.homes.forEach((h,i)=>{const k=(i+1)*4;a[k]=h.g;a[k+1]=h.lost+2*(h.kind||0);a[k+2]=h.v||0;a[k+3]=h.x/W});gl.bindTexture(gl.TEXTURE_2D,this.ht);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,512,16,0,gl.RGBA,gl.FLOAT,a);for(const q of[gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,q,gl.NEAREST);this.draw()}
  mats(){const c=this.cam,cp=Math.cos(c.pitch),sp=Math.sin(c.pitch),cy=Math.cos(c.yaw),sy=Math.sin(c.yaw),e=[c.dist*cp*sy,-c.dist*cp*cy,c.dist*sp],near=Math.max(2,c.dist*.08),far=c.dist*4+2500,f=1/Math.tan(.36),as=this.w/this.h;
    const z=[cp*sy,-cp*cy,sp],x=[cy,sy,0],y=[-sp*sy,sp*cy,cp],V=new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,0,0,-c.dist,1]),s=as<1?as**.72:1,P=new Float32Array([f*s/as,0,0,0,0,f*s,0,0,0,0,(far+near)/(near-far),-1,0,0,2*far*near/(near-far),0]);
    this.nf=[near,far];this.fpx=f*s*this.h/2;P[8]=-(this.shift?.[0]||0);P[9]=-(this.shift?.[1]||0);return this.vp=mul(P,V)}
  draw(){if(this.q||this.dead)return;this.q=requestAnimationFrame(()=>{this.q=0;this.paint()})}
  paint(){const gl=this.gl;if(!this.n)return;const M=this.mats(),a=this.p1.u,b=this.p2.u,c=this.cam;
    gl.bindFramebuffer(gl.FRAMEBUFFER,this.fb);gl.viewport(0,0,this.w,this.h);gl.clearColor(0,0,0,0);gl.enable(gl.DEPTH_TEST);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(this.p1.p);gl.uniformMatrix4fv(a.uVP,false,M);gl.uniform3f(a.uC,c.x,c.y,c.z);gl.uniform2f(a.uHalf,this.meta.W/2,this.meta.H/2);gl.uniform1f(a.uAfter,this.after);gl.uniform1f(a.uMode,this.mode);gl.uniform1i(a.uSel,this.sel);gl.uniform1i(a.uHov,this.hov);gl.uniform3fv(a.uPal,this.pal);
    gl.uniform1f(a.uPx,this.fpx*1.12*Math.min(1.7,Math.sqrt(1100000/Math.max(this.n,1))));gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.ht);gl.uniform1i(a.uHomes,0);gl.bindVertexArray(this.vao);gl.drawArrays(gl.POINTS,0,this.n);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,this.w,this.h);gl.disable(gl.DEPTH_TEST);gl.clear(gl.COLOR_BUFFER_BIT);gl.useProgram(this.p2.p);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.tc);gl.uniform1i(b.uT,0);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,this.td);gl.uniform1i(b.uD,1);gl.uniform2f(b.uNF,...this.nf);gl.uniform1f(b.uS,9);gl.uniform1f(b.uR,Math.max(1,Math.round(this.d)));gl.bindVertexArray(this.empty);gl.drawArrays(gl.TRIANGLES,0,3);this.on.onView?.(this)}
  project(h,up=6){const M=this.vp||this.mats(),x=h.x-this.meta.W/2-this.cam.x,y=h.y-this.meta.H/2-this.cam.y,z=h.g+up-this.cam.z,w=M[3]*x+M[7]*y+M[11]*z+M[15];if(w<=0)return null;return[(( M[0]*x+M[4]*y+M[8]*z+M[12])/w*.5+.5)*this.cv.clientWidth,(.5-(M[1]*x+M[5]*y+M[9]*z+M[13])/w*.5)*this.cv.clientHeight,w]}
  pick(px,py){if(!this.homes)return 0;let best=0,bd=1e9;this.homes.forEach((h,i)=>{const p=this.project(h,this.after>.5&&h.lost?1:3);if(!p)return;const d=Math.hypot(p[0]-px,p[1]-py),r=Math.max(13,7*this.fpx/this.d/p[2]);if(d<r&&d<bd){bd=d;best=i+1}});return best}
  tween(to,ms=900){if(this.still){Object.entries(to).forEach(([k,v])=>k in this.cam?this.cam[k]=v:this[k]=v);this.draw();return Promise.resolve()}
    const id=this.tw=(this.tw||0)+1,fr={},t0=performance.now();for(const k in to)fr[k]=k in this.cam?this.cam[k]:this[k];
    return new Promise(res=>{const st=t=>{if(id!==this.tw)return res();const u=Math.min(1,(t-t0)/ms),e=u<.5?4*u**3:1-(-2*u+2)**3/2;for(const k in to){const v=fr[k]+(to[k]-fr[k])*e;if(k in this.cam)this.cam[k]=v;else this[k]=v}this.draw();u<1?requestAnimationFrame(st):res()};requestAnimationFrame(st)})}
  zoom(f){this.cam.dist=Math.min(1700,Math.max(70,this.cam.dist*f));this.draw()}
  orbit(dx,dy){this.tw=(this.tw||0)+1;this.cam.yaw-=dx*.005;this.cam.pitch=Math.min(1.5,Math.max(.16,this.cam.pitch+dy*.004));this.draw()}
  pan(dx,dy){this.tw=(this.tw||0)+1;const c=this.cam,k=c.dist/(this.fpx/this.d),s=Math.sin(c.yaw),q=Math.cos(c.yaw),v=dy*k/Math.max(.35,Math.sin(c.pitch));c.x=Math.max(-700,Math.min(700,c.x-dx*k*q-v*s));c.y=Math.max(-600,Math.min(600,c.y-dx*k*s+v*q));this.draw()}
  bind(){const c=this.cv,P=new Map();let moved=0,pd=0;const xy=e=>{const r=c.getBoundingClientRect();return[e.clientX-r.left,e.clientY-r.top]};
    c.addEventListener('pointerdown',e=>{P.set(e.pointerId,xy(e));moved=0;if(e.pointerType!=='touch')c.setPointerCapture(e.pointerId);if(P.size===2){const[a,b]=[...P.values()];pd=Math.hypot(a[0]-b[0],a[1]-b[1])}});
    c.addEventListener('pointermove',e=>{const p=xy(e),o=P.get(e.pointerId);if(!o){if(e.pointerType==='mouse'){const h=this.pick(...p);if(h!==this.hov){this.hov=h;this.draw()}this.on.onHover?.(h,p)}return}
      const dx=p[0]-o[0],dy=p[1]-o[1];moved+=Math.abs(dx)+Math.abs(dy);P.set(e.pointerId,p);if(moved<5)return;
      if(P.size===2){const[a,b]=[...P.values()],q=Math.hypot(a[0]-b[0],a[1]-b[1]);if(pd)this.zoom(pd/q);pd=q;this.pan(dx/2,dy/2)}else if(e.buttons===2||e.shiftKey)this.pan(dx,dy);else this.orbit(dx,dy);this.on.onHover?.(0)});
    const up=e=>{if(P.has(e.pointerId)&&moved<6&&e.type==='pointerup'&&e.button===0){const h=this.pick(...xy(e));this.select(h)}P.delete(e.pointerId);pd=0};
    c.addEventListener('pointerup',up);c.addEventListener('pointercancel',up);c.addEventListener('pointerleave',()=>{if(this.hov){this.hov=0;this.draw()}this.on.onHover?.(0)});c.addEventListener('contextmenu',e=>e.preventDefault());
    c.addEventListener('wheel',e=>{if(!(this.free||e.ctrlKey||e.metaKey))return;e.preventDefault();this.zoom(Math.exp(e.deltaY*(e.ctrlKey?.008:.0012)))},{passive:false});
    c.addEventListener('keydown',e=>{const k={ArrowLeft:()=>this.orbit(-24,0),ArrowRight:()=>this.orbit(24,0),ArrowUp:()=>this.orbit(0,-20),ArrowDown:()=>this.orbit(0,20),'+':()=>this.zoom(.85),'=':()=>this.zoom(.85),'-':()=>this.zoom(1.18)}[e.key];if(k){e.preventDefault();k()}})}
  select(i){this.sel=i;this.draw();this.on.onSelect?.(i)}
}
