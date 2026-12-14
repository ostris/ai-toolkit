// Grounded captions (toolkit/caption_grounding.py). In the editors and in a sample
// prompt a caption and its masks are one string:
//   {"caption": "A blue bird flying over two people",
//    "masks": [[[1, 2], [410, 80, 620, 260]], [[5, 6], [50, 600, 480, 980], [520, 610, 940, 990]]]}
// A mask is a word range [first, last] (positions of the caption's words split on
// whitespace, from 0, both included) followed by its shapes, 0-1000: four numbers
// are a box [x1, y1, x2, y2], six or more a polygon [x1, y1, x2, y2, x3, y3, ...].
// In a dataset the caption file stays plain text and the masks are in a boxes file
// next to it (image.txt + image.boxes.txt), one mask per line, only the lists:
//   [1, 2], [410, 80, 620, 260]
import type { EditableBox } from '@/components/BoundingBoxOverlay';

// a box or a polygon
export type GroundedShape = number[];

export interface GroundedMask {
  first: number;
  last: number;
  boxes: GroundedShape[];
}

export interface GroundedCaption {
  caption: string;
  masks: GroundedMask[];
  // the parsed file, so keys this editor does not know survive an edit
  raw: Record<string, any>;
}

const isInt = (v: any) => typeof v === 'number' && Number.isFinite(v);
const isRange = (v: any) => Array.isArray(v) && v.length === 2 && v.every(isInt);
const isBox = (v: any) =>
  Array.isArray(v) && (v.length === 4 || (v.length >= 6 && v.length % 2 === 0)) && v.every(isInt);

export const isPolygon = (shape: GroundedShape) => shape.length > 4;

// [x1, y1, x2, y2] around a box or a polygon
export function shapeBounds(shape: GroundedShape): [number, number, number, number] {
  const xs = shape.filter((_, i) => i % 2 === 0);
  const ys = shape.filter((_, i) => i % 2 === 1);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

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
    const boxes = entry.slice(1).filter(isBox).map((box: number[]) => [...box]);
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
    for (const shape of mask.boxes) {
      const [x1, y1, x2, y2] = shapeBounds(shape);
      boxes.push({
        x1,
        y1,
        x2,
        y2,
        label,
        type: 'obj',
        elementIndex: boxes.length,
        colorIndex: maskIndex,
        ...(isPolygon(shape) ? { points: [...shape] } : {}),
      });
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
export function addGroundedBox(grounded: GroundedCaption, first: number, last: number, box: GroundedShape): number | null {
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

// The boxes file of a caption file: its extension for the caption routes.
export function boxesExt(captionExt: string): string {
  return `boxes.${(captionExt || 'txt').replace(/^\.+/, '').trim() || 'txt'}`;
}

// The masks of a boxes file. Read as number lists in the order written, whatever
// the line breaks and brackets around them: a list of two starts a word range, and
// every shape after it is that range's.
export function parseBoxesFile(text: string): GroundedMask[] {
  const masks: GroundedMask[] = [];
  for (const match of (text || '').matchAll(/\[([^\[\]]*)\]/g)) {
    const numbers = (match[1].match(/-?\d+(?:\.\d+)?/g) || []).map(Number);
    if (numbers.length === 2) masks.push({ first: numbers[0], last: numbers[1], boxes: [] });
    else if (masks.length && isBox(numbers)) masks[masks.length - 1].boxes.push(numbers);
  }
  return masks.filter(mask => mask.boxes.length > 0);
}

// The content of a boxes file: one mask per line.
export function formatBoxesFile(masks: GroundedMask[]): string {
  return masks
    .map(mask => [[mask.first, mask.last], ...mask.boxes].map(list => `[${list.join(', ')}]`).join(', '))
    .join('\n');
}

// A caption file's text and its boxes file's text as the one string the editors
// work on. Without masks it is the caption file's text as it is.
export function joinCaptionAndBoxes(captionText: string, boxesText: string): string {
  const masks = parseBoxesFile(boxesText);
  if (!masks.length) return captionText;
  // a caption file from before the boxes file holds the whole grounded string
  const caption = parseGroundedCaption(captionText)?.caption ?? captionText.trim();
  return serializeGroundedCaption({ caption, masks, raw: {} });
}
