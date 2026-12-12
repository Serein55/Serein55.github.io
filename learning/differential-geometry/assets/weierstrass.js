// Meshes for the Weierstrass examples. Each vertex stores X, the Gauss map and K.
// Coordinates are mathematical (z up) until the renderer applies a rigid rotation.
const WeierstrassMeshes = (() => {
  const {PI, cos, sin, sqrt, abs, max, hypot} = Math;
  const tau = 2*PI;

  function mesh() {
    return { points: [], indices: [], grid: [], rim: [] };
  }

  // Each end gets one sector of the w-plane. A Möbius coordinate q places
  // the puncture at q=0; the outer arc is shared exactly with its neighbours.
  function noid(n, cutoff) {
    const out = mesh(), m = 96, h = 32;
    const roots = Array.from({length:n}, (_,i) => [cos(tau*i/n),sin(tau*i/n)]);
    const factor = 2/(n*n);
    function sample(x,y) {
      let X=0, Y=0, Z=0;
      // Real part of the partial fraction primitive. All residues are real,
      // so the logarithmic terms only involve log|w-a|.
      for (const [c,s] of roots) {
        const u=x-c, v=y-s, d=u*u+v*v;
        const p=(c*v-s*u)/d, q=.5*(n-1)*Math.log(d);
        X-=s*p+c*q;
        Y-=c*p-s*q;
        Z-=(c*u+s*v)/d;
      }
      const r=hypot(x,y), angle=Math.atan2(y,x);
      const g=r**(n-1), k=(n-1)*angle, denom=1+g*g;
      const modulus=hypot(r*g*cos(n*angle)-1,r*g*sin(n*angle));
      const K=-4*(n-1)**2*r**(2*n-4)*(modulus/denom)**4;
      return [factor*X,factor*Y,factor*Z,2*g*cos(k)/denom,2*g*sin(k)/denom,(g*g-1)/denom,K];
    }
    for(const [c,s] of roots) {
      for(let i=0;i<=m;i++) {
        const t=tau*i/m, b=abs(sin(t))/Math.tan(PI/n);
        const outer=1/(sqrt(1+b*b)+b), inner=cutoff*Math.tan(PI/(2*n));
        for(let j=0;j<=h;j++) {
          const r=inner*(outer/inner)**(j/h);
          const den=(1-r*cos(t))**2+(r*sin(t))**2;
          const u=(1-r*r)/den, v=2*r*sin(t)/den;
          const a=out.points.length;
          out.points.push(den<1e-16 ? [0,0,0,0,0,1,n===2?-4:0] : sample(c*u-s*v,s*u+c*v));
          if(i && j) out.indices.push(a,a-1,a-h-2,a,a-h-2,a-h-1);
          if(i && !j) out.rim.push(a-h-1,a);
          if(i && j%4===0) out.grid.push(a-h-1,a);
          if(j && i%8===0) out.grid.push(a-1,a);
        }
      }
    }
    // Translate the symmetry plane to z=0. At w=0 and infinity the
    // unshifted heights are 2/n and 0, respectively.
    for(const vertex of out.points)vertex[2]-=1/n;
    return out;
  }

  // Use w=exp(iπ/4)ζ and rotate the output by -π/4 around z. The normal
  // (s,t,-1)/|(s,t,-1)| covers one face of a spherical cube. The four
  // corners are square-root branch points. Integrate along a radial segment
  // with parameter 1-(1-u)^2 to cancel the singularity at its endpoint.
  const quadrature=[];
  const order=40;
  for(let i=0;i<order/2;i++) {
    let a=cos(PI*(i+.75)/(order+.5)), dp;
    for(let j=0;j<7;j++) {
      let p=1,q=a;
      for(let n=2;n<=order;n++) [p,q]=[q,((2*n-1)*a*q-(n-1)*p)/n];
      dp=order*(a*q-p)/(a*a-1);
      a-=q/dp;
    }
    for (const sign of [-1,1]) {
      const u=(1+sign*a)/2;
      quadrature.push([1-u*u,2*u/((1-a*a)*dp*dp)]);
    }
  }
  function polynomial(x,y) {
    const a=x*x-y*y, b=2*x*y, c=a*a-b*b, d=2*a*b;
    return [1+c*(14+c)-d*d,(14+2*c)*d];
  }
  function integrate(s,t) {
    const l=hypot(s,t,1), x=s/(1+l), y=t/(1+l);
    const real=[0,0,0],imag=[0,0,0];
    for(const [u,weight] of quadrature) {
      const a=u*x,b=u*y,c=a*a-b*b,d=2*a*b;
      const [p,q]=polynomial(a,b),r=hypot(p,q);
      const re=sqrt((r+p)/2),im=q/(2*re);
      const U=(x*re+y*im)*weight/r,V=(y*re-x*im)*weight/r;
      // Differential is (i(1-ζ²), -(1+ζ²), 2iζ) dζ / sqrt(1+14ζ⁴+ζ⁸).
      real[0]+=d*U-(1-c)*V; imag[0]+=d*V+(1-c)*U;
      real[1]-=(1+c)*U-d*V; imag[1]-=(1+c)*V+d*U;
      real[2]-=2*(b*U+a*V); imag[2]+=2*(a*U-b*V);
    }
    return {real,imag,normal:[s/l,t/l,-1/l],K:-4*hypot(...polynomial(x,y))/(1+x*x+y*y)**4};
  }
  const corner=integrate(1,-1);
  const A=corner.real[0], B=corner.imag[0];
  const angle=Math.atan2(A,B);
  const phases={D:0,G:angle,P:PI/2};
  const resolution=24;
  let base;
  function fundamental(kind) {
    if(!base) {
      base=[];
      const coord=i=>sin(PI*(i/resolution-.5));
      for(let i=0;i<=resolution;i++)for(let j=0;j<=resolution;j++) {
        base.push(integrate(coord(i),coord(j)));
      }
    }
    const theta=phases[kind], C=cos(theta), S=sin(theta);
    const unit=max(A*C,B*S);
    return base.map(({real,imag,normal,K})=>[
      ...real.map((x,d)=>(x*C-imag[d]*S)/unit),...normal,K
    ]);
  }

  // A half-turn about the surface normal at an edge midpoint gives the
  // neighbouring patch. Signed permutation matrices keep the lattice exact.
  const axes=[0,1,2];
  function placements(kind,size,center) {
    const a=kind==='P'?0:1, b=kind==='D'?0:1;
    const edges=[[1,0],[-1,0],[0,1],[0,-1]].map(([x,y])=>{
      const n=[x,y,-1];
      return {
        delta:[-x*b-2*a*y,y*b-2*a*x,(y*y-x*x)*b],
        rot:n.map((u,i)=>n.map((v,j)=>u*v-Number(i===j)))
      };
    });
    const queue=[], seen=new Set();
    function visit(p,R) {
      if(p.some((x,d)=>abs(x-center[d])>size+5))return;
      const key=p.concat(R.map(row=>row[2])).join();
      if(seen.has(key))return;
      seen.add(key);
      queue.push({p,R});
    }
    visit([0,0,0],[[1,0,0],[0,1,0],[0,0,1]]);
    for(const {p,R} of queue) {
      for(const {delta,rot} of edges) {
        const q=R.map((row,i)=>p[i]+row[0]*delta[0]+row[1]*delta[1]+row[2]*delta[2]);
        const L=R.map(row=>axes.map(d=>row[0]*rot[0][d]+row[1]*rot[1][d]+row[2]*rot[2][d]));
        visit(q,L);
      }
    }
    return queue.filter(({p})=>p.every((x,d)=>abs(x-center[d])<=size+a+b+.01));
  }

  function periodic(kind,span) {
    const out=mesh(), n=resolution;
    const center={P:[2,0,1],D:[.65,.65,.65],G:[0,0,-2]}[kind];
    const size=span*(kind==='P'?2:4);
    const patch=fundamental(kind);
    const inside=p=>abs(p[0])<=size && abs(p[1])<=size && abs(p[2])<=size;
    // Weld adjoining patches before drawing a boundary. Only edges of the
    // viewing cube should appear as rims; interior seams are not boundaries.
    const map=new Map();
    function index(v) {
      const key=axes.map(d=>Math.round(v[d]*1e6)).join();
      if(!map.has(key)) {
        map.set(key,out.points.length);
        out.points.push(v);
      }
      return map.get(key);
    }
    function clip(poly,loop) {
      for(const d of axes)for(const sign of [-1,1]) {
        if(!poly.length)return [];
        const next=[];
        let a=loop?poly[poly.length-1]:poly[0];
        for(const b of poly) {
          const s=a[d]*sign-size,t=b[d]*sign-size;
          if((s>0)!==(t>0))next.push(a.map((x,j)=>x+s/(s-t)*(b[j]-x)));
          if(t<=0)next.push(b);
          a=b;
        }
        poly=next;
      }
      return poly.map(index);
    }
    for(const {p,R} of placements(kind,size,center)) {
      const points=patch.map(v=>[
        ...R.map((r,i)=>p[i]-center[i]+r[0]*v[0]+r[1]*v[1]+r[2]*v[2]),
        ...R.map(r=>r[0]*v[3]+r[1]*v[4]+r[2]*v[5]),v[6]
      ]);
      const ids=points.map(v=>inside(v)?index(v):-1);
      function tri(a,b,c) {
        if(ids[a]>=0&&ids[b]>=0&&ids[c]>=0)out.indices.push(ids[a],ids[b],ids[c]);
        else {
          const poly=clip([points[a],points[b],points[c]],true);
          for(let j=2;j<poly.length;j++) {
            const x=poly[0],y=poly[j-1],z=poly[j];
            if(x!==y&&x!==z&&y!==z)out.indices.push(x,y,z);
          }
        }
      }
      function line(a,b) {
        const seg=clip([points[a],points[b]],false);
        if(seg.length===2)out.grid.push(...seg);
      }
      for(let i=0;i<=n;i++)for(let j=0;j<=n;j++) {
        const a=i*(n+1)+j;
        if(i&&j){tri(a,a-1,a-n-2);tri(a,a-n-2,a-n-1);}
        if(i&&j%6===0)line(a-n-1,a);
        if(j&&i%6===0)line(a-1,a);
      }
    }
    // A clipped segment lies on a face of the cube.
    for(let i=0;i<out.indices.length;i+=3)for(let j=0;j<3;j++) {
      const a=out.indices[i+j], b=out.indices[i+(j+1)%3];
      if(axes.some(d=>abs(abs(out.points[a][d]+out.points[b][d])-2*size)<1e-8))out.rim.push(a,b);
    }
    return out;
  }
  return {noid,periodic,angle};
})();
