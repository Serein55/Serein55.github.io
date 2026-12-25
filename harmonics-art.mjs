// A family of projected Lissajous curves. The central strand has exactly
// the same p:q frequency ratio as the pair heard when its string is plucked.
const tau = 2 * Math.PI;
const { sin, cos, exp } = Math;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

function bead(ctx, x, y, size, highlighted) {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(size, size);
  const light = ctx.createRadialGradient(-.32, -.4, .05, 0, 0, 1);
  light.addColorStop(0, '#ffffff');
  light.addColorStop(.42, highlighted ? '#edceff' : '#e6defb');
  light.addColorStop(.82, highlighted ? '#9954d1' : '#8d80b3');
  light.addColorStop(1, highlighted ? '#672cad' : '#514474');
  ctx.fillStyle = light;
  ctx.beginPath();
  ctx.arc(0, 0, 1, 0, tau);
  ctx.fill();
  ctx.restore();
}

function glow(ctx, x, y, size, opacity) {
  const light = ctx.createRadialGradient(x, y, 0, x, y, size);
  light.addColorStop(0, 'rgba(207,149,255,' + opacity + ')');
  light.addColorStop(1, 'rgba(207,149,255,0)');
  ctx.fillStyle = light;
  ctx.fillRect(x-size, y-size, size*2, size*2);
}

export function makeFigure(p, q) {
  const steps = 128 * p;
  const points = new Float32Array((steps + 1) * 6);
  const lines = 54;
  // Precompute the harmonics. The phase of each filament can then change
  // without evaluating three trigonometric functions at every sample.
  for (let i = 0; i <= steps; i++) {
    const t = tau * i / steps;
    const z = Math.max(1, p-q) * t + .65;
    points.set([sin(q*t), cos(q*t), sin(p*t), cos(p*t), sin(z), cos(z)], i*6);
  }
  const coords = new Float32Array((steps+1)*2);
  return function draw(ctx, w, h, view, phase, age, time, opacity) {
    const energy = exp(-age * 1.34);
    const sway = sin(time * .48);
    const yaw = view.yaw + .07*sway;
    const pitch = view.pitch + .05*cos(time*.62);
    const a = cos(yaw), b = sin(yaw), c = cos(pitch), d = sin(pitch);
    const roll = -.13;
    const cr = cos(roll), sr = sin(roll);
    const m00 = cr*a - sr*d*b, m01 = -sr*c, m02 = cr*b + sr*d*a;
    const m10 = sr*a + cr*d*b, m11 = cr*c, m12 = sr*b - cr*d*a;

    function project(u) {
      // Narrow the ribbon as the number of crossings grows.
      const width = Math.min(.46, 1.06/p) * (1 + .38*energy);
      const phi = phase + .11*sin(time*.71) + u*width;
      const sx = 1.52 * (1 - .05*u*u);
      const sy = .89 * (1 + .07*u);
      const ax = sx*cos(-.055*u), bx = sx*sin(-.055*u);
      const ay = sy*cos(phi), by = sy*sin(phi);
      const az = .73*cos(.42*u), bz = .73*sin(.42*u);
      for (let j=0, k=0; j<points.length; j+=6) {
        const x = ax*points[j] + bx*points[j+1];
        const y = ay*points[j+2] + by*points[j+3];
        const z = az*points[j+4] + bz*points[j+5];
        const depth = -b*c*x + d*y + a*c*z;
        const lens = 6.8 / (6.8-depth);
        coords[k++] = (m00*x + m01*y + m02*z)*lens;
        coords[k++] = (m10*x + m11*y + m12*z)*lens;
      }
    }

    let left=Infinity, right=-Infinity, top=Infinity, bottom=-Infinity;
    for (const u of [-1,-.5,0,.5,1]) {
      project(u);
      for(let i=0; i<coords.length; i+=2) {
        left = Math.min(left,coords[i]);
        right = Math.max(right,coords[i]);
        top = Math.min(top,coords[i+1]);
        bottom = Math.max(bottom,coords[i+1]);
      }
    }
    const scale = Math.min(w*.86/(right-left), h*.825/(bottom-top),w*.295);
    const midX = w*.5 - (left+right)*scale/2;
    const midY = h*.482 - (top+bottom)*scale/2;
    const stroke = clamp(w/720,.66,1.14);
    const silk = ctx.createLinearGradient(w*.08-midX, h*.86-midY, w*.93-midX, h*.18-midY);
    silk.addColorStop(0,'#afa6f5');
    silk.addColorStop(.21,'#7763d3');
    silk.addColorStop(.53,'#563398');
    silk.addColorStop(.76,'#a359cf');
    silk.addColorStop(1,'#e2adef');
    ctx.save();
    ctx.translate(midX,midY);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    function trace(u, color, weight, alpha) {
      project(u);
      ctx.globalAlpha = opacity*alpha;
      ctx.strokeStyle = color;
      ctx.lineWidth = stroke*weight;
      ctx.beginPath();
      ctx.moveTo(coords[0]*scale,coords[1]*scale);
      for (let j=2; j<coords.length; j+=2) ctx.lineTo(coords[j]*scale,coords[j+1]*scale);
      ctx.closePath();
      ctx.stroke();
    }
    for(let i=0; i<=lines; i++) {
      const u = 2*i / lines - 1;
      const density = (1-u*u)*(.78+.22*cos(11*u+time*.82));
      trace(u, silk, .79, .14+.39*density+.12*energy);
    }
    trace(-.99,'#9a7bf0',.85,.42);
    trace(.99,'#592097',.9,.52);
    trace(.72,'#fffbff',1.4,.78);
    trace(.745,'#bf66cf',1.05,.86);
    trace(-.34,'#8b8bef',.85,.88);
    trace(0,'#58369e',1.03,.87);
    ctx.restore();

    // The last trace is the central orbit. Reuse it to move a single light
    // once the instrument settles, without repainting the whole canvas.
    return function follow(tracer, t) {
      const index = ((t * .115 / p + .158) % 1) * steps;
      const j = Math.floor(index)*2, f = index%1;
      const x = midX + (coords[j]*(1-f) + coords[j+2]*f)*scale;
      const y = midY + (coords[j+1]*(1-f) + coords[j+3]*f)*scale;
      tracer.style.transform = 'translate3d(' + x + 'px,' + y + 'px,0) scale(' + stroke*(1+.48*energy) + ')';
      tracer.style.opacity = Math.min(1, opacity*1.4);
    };
  };
}

// Lightly touching one of these nodes isolates a harmonic of the string.
const nodes = [[1/4,4], [1/3,3], [1/2,2], [2/3,3], [3/4,4]];
export function nodeAt(x, length) {
  return nodes.find(([u]) => Math.abs(x-u)*length < Math.min(9, length*.038));
}

// Fixed ends, triangular initial displacement. Damping is stronger for the
// high modes. Motion is slowed to make the transverse wave visible.
export function drawStrings(ctx, layout, strings, selected, hover, pointer, now) {
  const { start, end, height, spacing } = layout;
  const length = end - start;
  const modes = new Float32Array(13);
  for (let i=0; i<strings.length; i++) {
    const s = strings[i];
    const y = height + spacing*(i+.5);
    const age = Math.max(0, (now - s.when)/1000);
    const active = i===selected;
    const emphasis = i===hover || active;
    const energy = exp(-1.48*age);
    const strength = spacing*.39*energy;
    const freq = 3.1*s.p/s.q;
    const u = s.position;
    if (energy>.004 && !s.mode) {
      for (let n=1; n<modes.length; n++) {
        const k = n*Math.PI;
        modes[n] = 2*sin(k*u)/(u*(1-u)*k*k) * cos(tau*freq*age*n) * exp(-.087*n*n*age);
      }
    }
    function displacement(x) {
      if (energy<=.004) return 0;
      if (s.mode) {
        return strength * cos(tau*freq*age*s.mode) * sin(s.mode*Math.PI*x);
      }
      let sum = 0;
      for(let n=1; n<modes.length; n++) sum += modes[n]*sin(n*Math.PI*x);
      return strength*sum;
    }
    ctx.save();
    ctx.translate(start,y);
    const metal = ctx.createLinearGradient(0,0,length,0);
    const colors = emphasis
      ? ['#6937ac','#cf92f3','#8641c2','#c788eb','#6937ac']
      : ['#afa2ce','#d3c9e9','#8877ac','#cdc3e2','#afa2ce'];
    colors.forEach((color,j)=>metal.addColorStop(j/4,color));
    ctx.beginPath();
    ctx.moveTo(0,0);
    if (energy>.004) {
      for (let j=1; j<180; j++) ctx.lineTo(length*j/180,displacement(j/180));
    }
    ctx.lineTo(length,0);
    ctx.lineWidth = 1.34 - i*.105 + (emphasis ? .34 : 0);
    ctx.strokeStyle = metal;
    ctx.stroke();
    for (const side of [0,length]) {
      bead(ctx,side,0,emphasis?3.35:2.48,emphasis);
    }
    if (emphasis) {
      const snap = i===hover && nodeAt(pointer,length);
      for (const [node] of nodes) {
        const near = snap && node===snap[0];
        const x = length*node, dy = displacement(node);
        const radius = near ? 4.3 : 2.6;
        ctx.beginPath();
        ctx.moveTo(x-radius,dy);
        ctx.lineTo(x,dy-radius);
        ctx.lineTo(x+radius,dy);
        ctx.lineTo(x,dy+radius);
        ctx.closePath();
        ctx.fillStyle = '#f8f5ff';
        ctx.fill();
        ctx.lineWidth = .95;
        ctx.strokeStyle = near ? '#6c2ea1' : '#a159d1';
        ctx.stroke();
      }
      if (energy>.025 || i===hover) {
        const contact = snap ? snap[0] : i===hover ? pointer : u;
        const x = length*contact, dy = displacement(contact);
        glow(ctx,x,dy,18,.28+energy*.4);
        bead(ctx,x,dy,snap ? 4 : 3.2,true);
      }
    }
    ctx.restore();
  }
}
