/* The feelings' glows and the step wave's light: additive sprites drawn at the measured positions on the decoration layer. */
import * as THREE from './vendor/three/three.webgpu.js';
import { float, instancedBufferAttribute, pow, smoothstep, uniform, uv, vec2 } from './vendor/three/three.tsl.js';

const softEdge = () => pow(float(1).sub(smoothstep(0, 1, uv().sub(0.5).mul(2).length())), 2);

/* RMS distance of the points from their centroid. */
function rmsRadius(positions) {
  const n = positions.length / 3;
  const centre = [0, 0, 0];
  for (let i = 0; i < n; i += 1) for (let k = 0; k < 3; k += 1) centre[k] += positions[3 * i + k] / n;
  let sum = 0;
  for (let i = 0; i < n; i += 1) sum += (positions[3 * i] - centre[0]) ** 2 + (positions[3 * i + 1] - centre[1]) ** 2 + (positions[3 * i + 2] - centre[2]) ** 2;
  return Math.sqrt(sum / n);
}

/* One glow per training, base or tuned line that carries a feeling, in that feeling's hue; where lines gather the glows add up to a cloud. */
export function buildGlows({ positions, feeling, colours, firstChecked, noFeeling, rule, register, depth, level }) {
  const lines = [];
  for (let i = 0; i < firstChecked; i += 1) if (feeling[i] !== noFeeling) lines.push(i);
  const at = new Float32Array(3 * lines.length);
  const hue = new Float32Array(3 * lines.length);
  lines.forEach((i, n) => {
    at.set(positions.subarray(3 * i, 3 * i + 3), 3 * n);
    const c = colours[Math.min(feeling[i], colours.length - 1)];
    hue.set([c.r, c.g, c.b], 3 * n);
  });
  register({ attribute: 'glowPosition', channel: 'glow position', field: 'positions.f32' });
  register({ attribute: 'glowColour', channel: 'glow hue', field: 'attr_feeling.u8' });
  const material = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  material.positionNode = instancedBufferAttribute(new THREE.InstancedBufferAttribute(at, 3));
  material.colorNode = instancedBufferAttribute(new THREE.InstancedBufferAttribute(hue, 3));
  material.scaleNode = vec2(2 * rule.glow_radius_fraction * rmsRadius(positions));
  material.opacityNode = softEdge().mul(rule.glow_gain).mul(depth.light()).mul(level);
  const sprite = new THREE.Sprite(material);
  sprite.count = lines.length;
  sprite.frustumCulled = false;
  return { sprite, lines: lines.length };
}

/* The 300 moving lines' own light: it lifts while the playhead moves between steps, by that step's share of the largest move. */
export function buildWaveLight({ positions, colours, rule, register, depth, level }) {
  const position = new THREE.InstancedBufferAttribute(positions, 3);
  const colour = new THREE.InstancedBufferAttribute(colours, 3);
  position.setUsage(THREE.DynamicDrawUsage);
  colour.setUsage(THREE.DynamicDrawUsage);
  register({ attribute: 'waveLightPosition', channel: 'wave light position', field: 'positions.f32' });
  register({ attribute: 'waveLightColour', channel: 'wave light hue', field: 'attr_feeling.u8' });
  const lift = uniform(0);
  const material = new THREE.PointsNodeMaterial({ transparent: true, depthWrite: false, sizeAttenuation: false, blending: THREE.AdditiveBlending });
  material.positionNode = instancedBufferAttribute(position);
  material.colorNode = instancedBufferAttribute(colour);
  material.sizeNode = float(rule.size_px);
  material.opacityNode = softEdge().mul(lift).mul(depth.light()).mul(level);
  const sprite = new THREE.Sprite(material);
  sprite.count = positions.length / 3;
  sprite.frustumCulled = false;
  return {
    sprite,
    setLift(value) { lift.value = value; },
    positionsChanged() { position.needsUpdate = true; },
    coloursChanged() { colour.needsUpdate = true; },
  };
}
