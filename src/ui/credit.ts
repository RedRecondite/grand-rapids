/**
 * Who the map comes from. The OpenStreetMap licence asks for its name wherever the map is shown, and CC BY 4.0, that of the building outlines, for the name, a link
 * to the licence and a word that the data was changed. The rest is in the public domain and named out of courtesy. docs/RUNNING.md has the terms.
 */
const PARTS: [text: string, href?: string][] = [
  ['Map: '], ['© OpenStreetMap contributors', 'https://www.openstreetmap.org/copyright'],
  ['. Buildings: also FEMA / ORNL USA Structures, '], ['CC BY 4.0', 'https://creativecommons.org/licenses/by/4.0/'], [', adapted. Junctions: Michigan DOT. Heights and photos: USGS, USDA'],
];

export function credit(parent: HTMLElement): HTMLElement {
  const p = document.createElement('p'); p.className = 'credit';
  for (const [text, href] of PARTS) {
    if (!href) { p.append(text); continue; }
    const a = document.createElement('a'); a.textContent = text; a.href = href; a.target = '_blank'; a.rel = 'noopener'; p.append(a);
  }
  // The map underneath takes every press for the start of a drag, and the link would never open.
  p.addEventListener('pointerdown', e => e.stopPropagation());
  parent.append(p); return p;
}
