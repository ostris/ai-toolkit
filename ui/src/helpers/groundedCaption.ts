// Grounded caption files (toolkit/caption_grounding.py):
//   {"caption": "A blue bird flying over two people",
//    "masks": [[[1, 2], [410, 80, 620, 260]], [[5, 6], [50, 600, 480, 980], [520, 610, 940, 990]]]}
// A mask is a word range [first, last] (positions of the caption's words split on
// whitespace, from 0, both included) followed by its boxes [x1, y1, x2, y2], 0-1000.
import type { EditableBox } from '@/components/BoundingBoxOverlay';

export type GroundedBox = [number, number, number, number];

export interface GroundedMask {
  first: number;
  last: number;
  boxes: GroundedBox[];
}

export interface GroundedCaption {
  caption: string;
  masks: GroundedMask[];
  // the parsed file, so keys this editor does not know survive an edit
  raw: Record<string, any>;
}

const isInt = (v: any) => typeof v === 'number' && Number.isFinite(v);
const isRange = (v: any) => Array.isArray(v) && v.length === 2 && v.every(isInt);
const isBox = (v: any) => Array.isArray(v) && v.length === 4 && v.every(isInt);

// Same split as Python's str.split(): the positions in the masks index this list.
export function captionWords(caption: string): string[] {
  return caption.split(/\s+/).filter(Boolean);
}

// null unless the text is a grounded caption. Malformed masks are left out.
export function parseGroundedCaption(text: string): GroundedCaption | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith('{')) return null;
  let data: any;
  try {
    data = JSON.parse(trimmed);
  } catch {
    return null;
  }
  if (!data || typeof data !== 'object' || Array.isArray(data)) return null;
  if (typeof data.caption !== 'string' || !Array.isArray(data.masks)) return null;
  const masks: GroundedMask[] = [];
  for (const entry of data.masks) {
    if (!Array.isArray(entry) || !isRange(entry[0])) continue;
    const boxes = entry.slice(1).filter(isBox).map((box: number[]) => [...box] as GroundedBox);
    if (boxes.length) masks.push({ first: entry[0][0], last: entry[0][1], boxes });
  }
  return { caption: data.caption, masks, raw: data };
}

export function isGroundedCaption(text: string): boolean {
  return parseGroundedCaption(text) !== null;
}

// Compact, like the captioner writes it.
export function serializeGroundedCaption(grounded: GroundedCaption): string {
  return JSON.stringify({
    ...grounded.raw,
    caption: grounded.caption,
    masks: grounded.masks.map(mask => [[mask.first, mask.last], ...mask.boxes]),
  });
}

// Boxes for the image editor. elementIndex counts boxes across all masks, in
// order; colorIndex is the mask, so the boxes of one range share a color.
export function groundedEditableBoxes(grounded: GroundedCaption | null): EditableBox[] {
  if (!grounded) return [];
  const words = captionWords(grounded.caption);
  const boxes: EditableBox[] = [];
  grounded.masks.forEach((mask, maskIndex) => {
    const label = words.slice(mask.first, mask.last + 1).join(' ');
    for (const [x1, y1, x2, y2] of mask.boxes) {
      boxes.push({ x1, y1, x2, y2, label, type: 'obj', elementIndex: boxes.length, colorIndex: maskIndex });
    }
  });
  return boxes;
}

// Which mask and which of its boxes a flat box index (elementIndex) is.
export function locateGroundedBox(grounded: GroundedCaption, flatIndex: number): { mask: number; box: number } | null {
  let seen = 0;
  for (let mask = 0; mask < grounded.masks.length; mask++) {
    const count = grounded.masks[mask].boxes.length;
    if (flatIndex < seen + count) return flatIndex >= seen ? { mask, box: flatIndex - seen } : null;
    seen += count;
  }
  return null;
}

// Add a box for a word range (to the range's mask if there is one). Returns the
// new box's flat index, or null when the range is not inside the caption.
export function addGroundedBox(grounded: GroundedCaption, first: number, last: number, box: GroundedBox): number | null {
  if (first < 0 || last < first || last >= captionWords(grounded.caption).length) return null;
  let maskIndex = grounded.masks.findIndex(mask => mask.first === first && mask.last === last);
  if (maskIndex < 0) {
    grounded.masks.push({ first, last, boxes: [] });
    maskIndex = grounded.masks.length - 1;
  }
  grounded.masks[maskIndex].boxes.push(box);
  let flat = 0;
  for (let i = 0; i <= maskIndex; i++) flat += grounded.masks[i].boxes.length;
  return flat - 1;
}

// Remove one box; a mask left without boxes goes with it.
export function removeGroundedBox(grounded: GroundedCaption, flatIndex: number): void {
  const at = locateGroundedBox(grounded, flatIndex);
  if (!at) return;
  grounded.masks[at.mask].boxes.splice(at.box, 1);
  if (!grounded.masks[at.mask].boxes.length) grounded.masks.splice(at.mask, 1);
}

// The masks after the caption's text was edited: words before the edit keep their
// positions, words after it shift, a range touching the edit follows its edges. A
// range whose words were all removed is dropped.
export function remapMasks(oldWords: string[], newWords: string[], masks: GroundedMask[]): GroundedMask[] {
  const shortest = Math.min(oldWords.length, newWords.length);
  let prefix = 0;
  while (prefix < shortest && oldWords[prefix] === newWords[prefix]) prefix++;
  let suffix = 0;
  while (
    suffix < shortest - prefix &&
    oldWords[oldWords.length - 1 - suffix] === newWords[newWords.length - 1 - suffix]
  ) {
    suffix++;
  }
  const delta = newWords.length - oldWords.length;
  const oldTail = oldWords.length - suffix;
  const remapped: GroundedMask[] = [];
  for (const mask of masks) {
    const first = mask.first < prefix ? mask.first : mask.first >= oldTail ? mask.first + delta : prefix;
    const last =
      mask.last >= oldTail ? mask.last + delta : mask.last < prefix ? mask.last : newWords.length - suffix - 1;
    if (first >= 0 && first <= last && last < newWords.length) remapped.push({ ...mask, first, last });
  }
  return remapped;
}
