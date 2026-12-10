/* The one place the page reads its data from: ./data/ files, or the payload a staged data.js sets. */

const EXTRA_FILES = ['palette.json', 'encoding.json', 'numbers.json'];
/* The export files the page reads: the positions, the per-line attributes, the item ids and the eval lines' texts for the pair reading. */
const drawn = (name) => name === 'positions.f32' || name.startsWith('attr_') || name === 'ids.json' || name === 'text_eval.json';
const TYPED = { f32: Float32Array, u8: Uint8Array, u16: Uint16Array };

function decodeBase64(text) {
  const raw = atob(text);
  const out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i += 1) out[i] = raw.charCodeAt(i);
  return out.buffer;
}

function extension(name) {
  return name.slice(name.lastIndexOf('.') + 1);
}

function decode(name, bytes) {
  const ext = extension(name);
  if (ext === 'json') return JSON.parse(new TextDecoder().decode(bytes));
  return new TYPED[ext](bytes);
}

async function fetchBytes(name) {
  const response = await fetch(`./data/${name}`);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return response.arrayBuffer();
}

function inlineBytes(payload, name) {
  const item = payload[name];
  if (!item) throw new Error(`${name}: not in the inline payload`);
  return item.enc === 'text' ? new TextEncoder().encode(item.data).buffer : decodeBase64(item.data);
}

export async function loadData() {
  const payload = globalThis.__spaceData;
  const bytesOf = payload ? (name) => Promise.resolve(inlineBytes(payload, name)) : fetchBytes;
  const schema = decode('schema.json', await bytesOf('schema.json'));
  const names = [...Object.keys(schema.files).filter(drawn), ...EXTRA_FILES];
  const loaded = await Promise.all(names.map(async (name) => [name, decode(name, await bytesOf(name))]));
  const files = Object.fromEntries(loaded);
  const attrs = {};
  for (const name of names) {
    if (name.startsWith('attr_')) attrs[name.slice(5, name.lastIndexOf('.'))] = files[name];
  }
  return {
    schema,
    positions: files['positions.f32'],
    attrs,
    ids: files['ids.json'],
    texts: { eval: files['text_eval.json'].lines },
    palette: files['palette.json'],
    encoding: files['encoding.json'],
    numbers: files['numbers.json'],
  };
}
