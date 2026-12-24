// Research 页的 3D 动画为无声视频。画面独立播放，原有拨弦声跟随视频进度。
export const chords = [
  { name: 'Em', notes: [40, 47, 52, 55, 59, 64] },
  { name: 'C', notes: [48, 52, 55, 60, 64] },
  { name: 'G', notes: [43, 47, 50, 55, 59, 67] },
  { name: 'Dm', notes: [50, 57, 62, 65] },
];

export function createPluckSamples(sampleRate, midi) {
  const frequency = 440 * 2 ** ((midi - 69) / 12);
  // The averaging filter adds half a sample of delay; compensate to keep the string in tune.
  const delay = sampleRate / frequency - .5;
  const seedLength = Math.ceil(delay) + 1;
  const samples = new Float32Array(Math.ceil(sampleRate * 3.2));
  let mean = 0;
  for (let i = 0; i < seedLength; i++) {
    samples[i] = Math.random() * 2 - 1;
    mean += samples[i];
  }
  mean /= seedLength;
  for (let i = 0; i < seedLength; i++) samples[i] -= mean;
  for (let i = seedLength; i < samples.length; i++) {
    const position = i - delay;
    const index = Math.floor(position);
    const fraction = position - index;
    const current = samples[index] * (1 - fraction) + samples[index + 1] * fraction;
    const previous = samples[index - 1] * (1 - fraction) + samples[index] * fraction;
    samples[i] = .998 * (current + previous) / 2;
  }
  // Gentle attack and release avoid clicks, including at the end of the buffer.
  for (let i = 0; i < samples.length; i++) {
    const time = i / sampleRate;
    const attack = Math.sin(Math.min(1, time / .018) * Math.PI / 2) ** 2;
    const release = Math.min(1, (samples.length - 1 - i) / (sampleRate * .08));
    samples[i] *= attack * release * Math.exp(-time / 2.4);
  }
  return samples;
}

export function setupGuitarAudio(root) {
  const video = root.querySelector('video.motion-art');
  const button = root.querySelector('.motion-study');
  const status = root.querySelector('#guitar-status');
  const Context = window.AudioContext || window.webkitAudioContext;
  if (!button || !video) return;

  let context;
  let output;
  const buffers = new Map();
  const voices = new Set();

  function stopVoices() {
    if (!context) return;
    const now = context.currentTime;
    for (const voice of voices) {
      voice.gain.gain.cancelScheduledValues(now);
      voice.gain.gain.setTargetAtTime(0, now, .025);
      voice.source.stop(now + .15);
    }
    voices.clear();
  }

  function playChord(chord) {
    stopVoices();
    const start = context.currentTime + .015;
    chord.notes.forEach((midi, index) => {
      if (!buffers.has(midi)) {
        const samples = createPluckSamples(context.sampleRate, midi);
        const buffer = context.createBuffer(1, samples.length, context.sampleRate);
        buffer.copyToChannel(samples, 0);
        buffers.set(midi, buffer);
      }
      const source = context.createBufferSource();
      source.buffer = buffers.get(midi);
      const gain = context.createGain();
      gain.gain.value = .16;
      source.connect(gain).connect(output);
      const voice = { source, gain };
      voices.add(voice);
      source.onended = () => {
        source.disconnect();
        gain.disconnect();
        voices.delete(voice);
      };
      source.start(start + index * .13);
    });
  }

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let lastBeat = -1;
  let frame;

  async function ensureContext() {
    if (context) return context.resume();
    context = new Context();
    // Round off the bright pluck transient for a softer, fingerpicked timbre.
    output = context.createBiquadFilter();
    output.type = 'lowpass';
    output.frequency.value = 1700;
    output.Q.value = .5;
    const compressor = context.createDynamicsCompressor();
    compressor.threshold.value = -18;
    compressor.knee.value = 18;
    compressor.ratio.value = 4;
    output.connect(compressor).connect(context.destination);
    return context.resume();
  }

  function tick() {
    if (video.paused || document.hidden) return;
    frame = requestAnimationFrame(tick);
    if (context?.state !== 'running' || !Number.isFinite(video.duration)) return;
    const beat = Math.floor(video.currentTime / video.duration * chords.length);
    if (beat === lastBeat || beat >= chords.length) return;
    lastBeat = beat;
    playChord(chords[beat]);
    video.dataset.chord = chords[beat].name;
  }

  function start(loop) {
    if (document.hidden) return;
    video.loop = loop;
    status.textContent = '';
    // 悬停时浏览器可能一直挂起音频，不能让视频等待 resume()。
    if (Context) ensureContext().catch(() => {});
    video.play().catch(error => {
      if (error.name !== 'AbortError') status.textContent = '动画暂时无法播放。';
    });
  }

  video.addEventListener('playing', () => {
    if (video.paused) return;
    button.setAttribute('aria-pressed', 'true');
    cancelAnimationFrame(frame);
    tick();
  });
  video.addEventListener('pause', () => {
    cancelAnimationFrame(frame);
    stopVoices();
    button.setAttribute('aria-pressed', 'false');
  });
  video.addEventListener('ended', () => {
    lastBeat = -1;
    video.currentTime = 0;
  });

  // 移出时取消循环，由视频自然播到结尾。触屏和键盘通过按钮播放一轮。
  button.addEventListener('pointerenter', event => {
    if (event.pointerType === 'mouse' && !reducedMotion.matches) start(true);
  });
  button.addEventListener('pointerleave', event => {
    if (event.pointerType === 'mouse') video.loop = false;
  });
  button.addEventListener('click', () => {
    if (video.paused) {
      start(false);
    } else if (video.loop && context?.state === 'suspended') {
      // 首次点击解锁被浏览器拦下的声音，从第一帧对齐。
      video.currentTime = 0;
      lastBeat = -1;
      start(false);
    } else {
      video.pause();
    }
  });
  button.addEventListener('blur', () => video.pause());
  document.addEventListener('visibilitychange', () => { if (document.hidden) video.pause(); });
}

const studies = document.querySelector('.motion-studies');
if (studies) setupGuitarAudio(studies);
