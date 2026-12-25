import { makeFigure, drawStrings, nodeAt } from './harmonics-art.mjs';

// Both voices are the same isolated Sound recording. Only the visitor determines
// when a string is played. The frequency ratio is also the geometry's p:q.
function sampler(status) {
  let context, buffer;
  const notes = new Set();
  const data = fetch(new URL('./assets/pluck.wav', import.meta.url))
    .then(response => response.ok ? response.arrayBuffer() : null)
    .catch(() => null);

  function release(note) {
    note.gain.gain.setTargetAtTime(0, context.currentTime, .025);
    for (const source of note.sources) source.stop(context.currentTime + .13);
    notes.delete(note);
  }

  async function play(p, q, harmonic = 1) {
    const Audio = window.AudioContext || window.webkitAudioContext;
    if (!Audio) {
      status.textContent = '当前浏览器不支持音频，仍可拨弦查看曲线。';
      return;
    }
    const requested = performance.now();
    try {
      context ??= new Audio();
      if (context.state !== 'running') await context.resume();
      buffer ??= data.then(raw => context.decodeAudioData(raw));
      const sample = await buffer;
      if (document.hidden || performance.now() - requested > 750) return;
      status.textContent = '';

      // Allow a complete sweep to ring out. Fade only the oldest pair.
      if (notes.size >= 6) release(notes.values().next().value);
      const gain = context.createGain();
      gain.gain.value = (p === q ? .32 : .2) / Math.sqrt(harmonic);
      gain.connect(context.destination);
      const note = { gain, sources: new Set() };
      notes.add(note);
      const start = context.currentTime + .005;
      for (const rate of p === q ? [1] : [1, p/q]) {
        const source = context.createBufferSource();
        source.buffer = sample;
        source.playbackRate.value = rate * harmonic;
        source.connect(gain);
        note.sources.add(source);
        source.onended = () => {
          source.disconnect();
          note.sources.delete(source);
          if (!note.sources.size) {
            gain.disconnect();
            notes.delete(note);
          }
        };
        source.start(start);
      }
    } catch {
      status.textContent = '暂时无法播放声音，仍可拨弦查看曲线。';
    }
  }
  return { play, stop: () => notes.forEach(release) };
}

function setup(root) {
  const canvas = root.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const orbit = root.querySelector('.orbit');
  const tracer = orbit.querySelector('.tracer');
  const bank = root.querySelector('.strings');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const sound = sampler(root.querySelector('figcaption'));
  const home = {yaw:.28, pitch:-.18};
  const view = {...home};
  const offsets = [Math.PI/2, .36, .07, .15, .94, .05];
  const phaseAt = (i, x) => offsets[i] + (x-.5)*1.66;
  const strings = Array.from(bank.children, button => {
    const [p,q] = button.textContent.split(':').map(Number);
    return { button,p,q,draw:makeFigure(p,q),position:.43,when:-Infinity };
  });

  let selected = 3, hover = -1, previous = null, unlocked = false;
  let phase = offsets[selected], target = phase, time = 0, lastFrame = 0;
  let lightTime = 0, lastHover = null;
  let layout, follow, animation, pointer = .5, dirty = true;
  strings[selected].button.setAttribute('aria-current','true');

  function render(now) {
    animation = 0;
    if (document.hidden || !layout) return;
    const elapsed = Math.min(80, now - lastFrame);
    if (elapsed < 15 && lastFrame && !motion.matches) {
      animation = requestAnimationFrame(render);
      return;
    }
    lastFrame = now;
    if (!motion.matches) lightTime += elapsed/1000;

    if (dirty) {
      if (!motion.matches) time += elapsed/1000;
      const s = strings[selected];
      const age = motion.matches ? Infinity : Math.max(0, (now - s.when)/1000);
      phase += (target-phase)*(motion.matches ? 1 : 1-Math.exp(-elapsed/155));
      const {width, height} = layout;
      ctx.clearRect(0, 0, width, root.clientHeight);
      const mix = previous ? Math.min(1, age/.3) : 1;
      if (mix<1) previous.draw(ctx,width,height,view,phase,Infinity,time,.76*(1-mix));
      follow = s.draw(ctx,width,height,view,phase,age,time,mix*(.82+.18*Math.exp(-.92*age)));
      drawStrings(ctx,layout,strings,selected,hover,pointer,motion.matches ? Infinity : now);
      dirty = !motion.matches && (age<3.9 || Math.abs(target-phase)>.001);
    }
    follow(tracer,lightTime);
    if (!motion.matches) animation = requestAnimationFrame(render);
  }
  function request() {
    dirty = true;
    if (!animation) animation = requestAnimationFrame(render);
  }
  function resize() {
    const width=root.clientWidth, height=root.clientHeight;
    const dpr=Math.max(1.5, Math.min(3, devicePixelRatio));
    canvas.width=Math.round(width*dpr);
    canvas.height=Math.round(height*dpr);
    ctx.setTransform(canvas.width/width,0,0,canvas.height/height,0,0);
    const b=bank.getBoundingClientRect(), r=root.getBoundingClientRect();
    layout={width, height:b.top-r.top, start:b.left-r.left+38, end:b.right-r.left-6, spacing:b.height/6};
    request();
  }
  const clamp = (n,a,b) => Math.max(a,Math.min(b,n));
  function pluck(i, x, gesture=true) {
    const now = performance.now();
    // A click just after crossing a string should not double the attack.
    if (gesture && lastHover?.i === i && now - lastHover.at < 110 &&
        Math.abs(x - lastHover.x) * (layout.end - layout.start) < 6) {
      lastHover = null;
      return;
    }
    lastHover = !gesture && unlocked ? { i, x, at: now } : null;
    if (i!==selected) {
      previous=strings[selected];
      previous.button.removeAttribute('aria-current');
    } else previous=null;
    const s = strings[i];
    selected=i;
    s.button.setAttribute('aria-current','true');
    const node = nodeAt(x, layout.end-layout.start);
    s.position = node ? node[0] : clamp(x, .055, .945);
    s.mode = node?.[1];
    s.when = motion.matches ? -Infinity : now;
    target = phaseAt(i, x);
    if (gesture) unlocked=true;
    if (unlocked) sound.play(s.p,s.q,s.mode);
    request();
  }

  let sweep, drag;
  function position(e) {
    const rect=root.getBoundingClientRect();
    const x=clamp((e.clientX-rect.left-layout.start)/(layout.end-layout.start),0,1);
    const y=(e.clientY-rect.top-layout.height)/layout.spacing;
    return {x,y,i:Math.floor(y)};
  }
  bank.addEventListener('pointerdown',e=>{
    if (!e.isPrimary || e.button!==0) return;
    const {i,x}=position(e);
    if (!strings[i]) return;
    bank.setPointerCapture(e.pointerId);
    sweep={i};
    hover=i;
    pointer=x;
    pluck(i,x);
  });
  bank.addEventListener('pointermove',e=>{
    if (!e.isPrimary || (!sweep && e.pointerType!=='mouse')) return;
    const {i,x}=position(e);
    const from=sweep?.i ?? hover;
    pointer=x;
    hover=strings[i]?i:-1;
    if (from!==i && strings[i]) {
      const step=Math.sign(i-from);
      const first=from<0 || from>=strings.length ? i : from+step;
      for(let j=first; j!==i+step; j+=step) pluck(j,x,Boolean(sweep));
    }
    if (sweep) sweep.i=i;
    if (hover===selected) target = phaseAt(hover, x);
    request();
  });
  bank.addEventListener('lostpointercapture',e=>{
    sweep = null;
    if (e.pointerType !== 'mouse') hover = -1;
    request();
  });
  bank.addEventListener('pointerleave',()=>{hover=-1;request()});
  bank.addEventListener('click',e=>{
    const i = strings.findIndex(s=>s.button===e.target);
    if (e.detail===0 && i>=0) pluck(i,.43);
  });

  orbit.addEventListener('pointerdown',e=>{
    if (!e.isPrimary || e.button!==0) return;
    orbit.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,...view,moved:false};
  });
  orbit.addEventListener('pointermove',e=>{
    if(!drag || !e.isPrimary) return;
    const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
    if (Math.hypot(dx,dy)>4) drag.moved=true;
    view.yaw=drag.yaw+dx*5/layout.width;
    view.pitch=clamp(drag.pitch+dy*4/layout.width,-1.34,1.34);
    request();
  });
  orbit.addEventListener('pointerup',e=>{
    if (drag && !drag.moved && e.isPrimary) pluck(selected,.43);
  });
  orbit.addEventListener('lostpointercapture',()=>{drag=null});
  orbit.addEventListener('click',e=>{if (!e.detail) pluck(selected,.43)});
  document.addEventListener('keydown',e=>{
    if (e.ctrlKey || e.altKey || e.metaKey || e.repeat) return;
    if (/^[1-6]$/.test(e.key)) pluck(Number(e.key)-1,.43);
    else if (root.contains(e.target)) {
      switch(e.key){
        case 'ArrowLeft': view.yaw-=.16; break;
        case 'ArrowRight': view.yaw+=.16; break;
        case 'ArrowUp': view.pitch-=.12; break;
        case 'ArrowDown': view.pitch+=.12; break;
        case 'Home': Object.assign(view,home); break;
        default: return;
      }
      e.preventDefault();
      request();
    }
  });
  document.addEventListener('visibilitychange',()=>{
    if (document.hidden) sound.stop();
    else request();
  });
  motion.addEventListener('change',request);
  new ResizeObserver(resize).observe(root);
  resize();
}

setup(document.querySelector('.harmonics'));
