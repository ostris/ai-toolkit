import { useRef, useState } from 'react';
import classNames from 'classnames';

// Per-box color so multiple boxes are individually distinguishable (not all one
// color). Hue is spread by the golden-angle so adjacent indices look distinct;
// stable per index so the same box keeps its color across the editor/overlay and
// matches its #n chip in the sidebar.
export function boxColor(index: number): string {
  const hue = (index * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, 80%, 60%)`;
}

// Same hue as boxColor but with an alpha, for tinting backgrounds (e.g. the
// sidebar element cards) so they visually match their box on the image.
export function boxColorAlpha(index: number, alpha: number): string {
  const hue = (index * 137.508) % 360;
  return `hsla(${hue.toFixed(1)}, 80%, 60%, ${alpha})`;
}

// A single bbox parsed from an Ideogram-style caption/prompt. Stored coords are
// normalized 0-1000 in [y1, x1, y2, x2] order (top-left origin).
export interface OverlayBox {
  y1: number;
  x1: number;
  y2: number;
  x2: number;
  label: string;
  type: 'obj' | 'text';
  // color to draw with when it is not the box's own (boxes that share a color)
  colorIndex?: number;
  // a polygon, flat [x1, y1, x2, y2, x3, y3, ...] in x, y order; x1..y2 above are then its bounds
  points?: number[];
}

export type DrawShape = 'box' | 'polygon';

// Same as OverlayBox but carries the element's index in the caption's element
// array, so edits can be written back to the right element.
export interface EditableBox extends OverlayBox {
  elementIndex: number;
}

// Returns the list of boxes if the text is an Ideogram bbox-JSON caption/prompt
// with at least one bbox, otherwise null (normal captions/prompts get no overlay).
export function parseBoundingBoxes(text: string): OverlayBox[] | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith('{')) return null;
  let data: any;
  try {
    data = JSON.parse(trimmed);
  } catch {
    return null;
  }
  const elements = data?.compositional_deconstruction?.elements;
  if (!Array.isArray(elements)) return null;
  const boxes: OverlayBox[] = [];
  for (const el of elements) {
    const bb = el?.bbox;
    if (Array.isArray(bb) && bb.length === 4 && bb.every((n: any) => typeof n === 'number')) {
      const isText = el.type === 'text';
      const label = (isText ? el.text : el.desc) ?? '';
      boxes.push({ y1: bb[0], x1: bb[1], y2: bb[2], x2: bb[3], label: `${label}`, type: isText ? 'text' : 'obj' });
    }
  }
  return boxes.length > 0 ? boxes : null;
}

// Build editable boxes (tagged with their element index) from an already-parsed
// caption object. Returns [] if the object has no usable elements/boxes.
export function extractBoxes(data: any): EditableBox[] {
  const elements = data?.compositional_deconstruction?.elements;
  if (!Array.isArray(elements)) return [];
  const boxes: EditableBox[] = [];
  elements.forEach((el: any, idx: number) => {
    const bb = el?.bbox;
    if (Array.isArray(bb) && bb.length === 4 && bb.every((n: any) => typeof n === 'number')) {
      const isText = el.type === 'text';
      const label = (isText ? el.text : el.desc) ?? '';
      boxes.push({
        y1: bb[0],
        x1: bb[1],
        y2: bb[2],
        x2: bb[3],
        label: `${label}`,
        type: isText ? 'text' : 'obj',
        elementIndex: idx,
      });
    }
  });
  return boxes;
}

// Parse the caption for EDITING: returns the parsed object plus its boxes. null if
// the text is not an Ideogram bbox-JSON with at least one box.
export function parseCaptionForEditing(text: string): { data: any; boxes: EditableBox[] } | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith('{')) return null;
  let data: any;
  try {
    data = JSON.parse(trimmed);
  } catch {
    return null;
  }
  const boxes = extractBoxes(data);
  return boxes.length > 0 ? { data, boxes } : null;
}

export interface BoxCoords {
  y1: number;
  x1: number;
  y2: number;
  x2: number;
}

// Clamp/round/normalize coords to integer 0-1000 with y1<y2, x1<x2.
function normalizeBox(b: { x1: number; y1: number; x2: number; y2: number }): BoxCoords {
  const cl = (v: number) => Math.max(0, Math.min(1000, Math.round(v)));
  const x1 = cl(Math.min(b.x1, b.x2));
  const x2 = cl(Math.max(b.x1, b.x2));
  const y1 = cl(Math.min(b.y1, b.y2));
  const y2 = cl(Math.max(b.y1, b.y2));
  return { y1, x1, y2, x2 };
}

type DragMode = 'move' | 'nw' | 'ne' | 'sw' | 'se';
const MIN_SIZE = 8; // minimum normalized box span so boxes can't collapse
const MAX_POLYGON_POINTS = 48;
// how far (0-1000) a drawn outline may run from the polygon kept for it
const POLYGON_TOLERANCE = 4;

const clamp1000 = (v: number) => Math.max(0, Math.min(1000, v));

// Flat polygon points as an SVG points attribute.
function svgPoints(points: number[]): string {
  const pairs: string[] = [];
  for (let i = 0; i + 1 < points.length; i += 2) pairs.push(`${points[i]},${points[i + 1]}`);
  return pairs.join(' ');
}

function pointsBounds(points: number[]): BoxCoords {
  const xs = points.filter((_, i) => i % 2 === 0);
  const ys = points.filter((_, i) => i % 2 === 1);
  return { x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) };
}

// A hand-drawn outline as a polygon of few points (Douglas-Peucker), loosened
// until it has no more than MAX_POLYGON_POINTS.
function simplifyOutline(path: [number, number][]): [number, number][] {
  const reduce = (pts: [number, number][], tolerance: number): [number, number][] => {
    if (pts.length < 3) return pts;
    const [ax, ay] = pts[0];
    const [bx, by] = pts[pts.length - 1];
    const length = Math.hypot(bx - ax, by - ay);
    let far = 0;
    let at = 0;
    for (let i = 1; i < pts.length - 1; i++) {
      const [px, py] = pts[i];
      const distance = length
        ? Math.abs((bx - ax) * (ay - py) - (ax - px) * (by - ay)) / length
        : Math.hypot(px - ax, py - ay);
      if (distance > far) {
        far = distance;
        at = i;
      }
    }
    if (far <= tolerance) return [pts[0], pts[pts.length - 1]];
    return [...reduce(pts.slice(0, at + 1), tolerance).slice(0, -1), ...reduce(pts.slice(at), tolerance)];
  };
  let tolerance = POLYGON_TOLERANCE;
  let out = reduce(path, tolerance);
  while (out.length > MAX_POLYGON_POINTS) {
    tolerance *= 1.5;
    out = reduce(path, tolerance);
  }
  // the outline closes itself: an end drawn back onto the start is the same point
  const [first, last] = [out[0], out[out.length - 1]];
  if (out.length > 3 && Math.hypot(first[0] - last[0], first[1] - last[1]) <= tolerance * 2) out = out.slice(0, -1);
  return out;
}

// Editable overlay: click to select, drag a box body to move, drag a corner
// handle to resize, ✕ to delete. A polygon moves by its body and reshapes by its
// points (double-click a point to remove it). With `drawing` on, drag on empty
// space to create a new box, or with drawShape 'polygon' to draw an outline by
// hand. All geometry commits fire on pointer-up; a polygon comes with its points
// as the last argument. Place inside the same `relative` image-wrapping container
// as BoundingBoxOverlay; coordinate math uses this layer's own rect, so it's
// correct at any zoom.
export function BoundingBoxEditor({
  boxes,
  selectedIndex,
  drawing,
  drawShape = 'box',
  onSelect,
  onChangeBox,
  onCreateBox,
}: {
  boxes: EditableBox[];
  selectedIndex: number | null;
  drawing: boolean;
  drawShape?: DrawShape;
  onSelect: (elementIndex: number | null) => void;
  onChangeBox: (elementIndex: number, box: BoxCoords, points?: number[]) => void;
  onCreateBox: (box: BoxCoords, points?: number[]) => void;
}) {
  const rootRef = useRef<HTMLDivElement>(null);
  const [draft, setDraft] = useState<{ index: number; box: OverlayBox } | null>(null);
  const [drawDraft, setDrawDraft] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(null);
  const [outlineDraft, setOutlineDraft] = useState<[number, number][] | null>(null);

  const toNorm = (clientX: number, clientY: number) => {
    const rect = rootRef.current!.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1000, ((clientX - rect.left) / rect.width) * 1000)),
      y: Math.max(0, Math.min(1000, ((clientY - rect.top) / rect.height) * 1000)),
    };
  };

  const startDrag = (e: React.PointerEvent, box: EditableBox, mode: DragMode) => {
    // Stop the event from reaching the zoom/pan wrapper so dragging never pans.
    e.preventDefault();
    e.stopPropagation();
    onSelect(box.elementIndex);
    const root = rootRef.current;
    if (!root) return;
    const startX = e.clientX;
    const startY = e.clientY;
    const start: OverlayBox = { ...box };
    let current: OverlayBox = { ...box };

    const move = (ev: PointerEvent) => {
      const rect = root.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const dx = ((ev.clientX - startX) / rect.width) * 1000;
      const dy = ((ev.clientY - startY) / rect.height) * 1000;
      let { x1, y1, x2, y2 } = start;
      if (mode === 'move') {
        const w = x2 - x1;
        const h = y2 - y1;
        const nx1 = Math.max(0, Math.min(1000 - w, x1 + dx));
        const ny1 = Math.max(0, Math.min(1000 - h, y1 + dy));
        x1 = nx1;
        y1 = ny1;
        x2 = nx1 + w;
        y2 = ny1 + h;
      } else {
        if (mode.includes('w')) x1 = Math.max(0, Math.min(x2 - MIN_SIZE, x1 + dx));
        if (mode.includes('e')) x2 = Math.min(1000, Math.max(x1 + MIN_SIZE, x2 + dx));
        if (mode.includes('n')) y1 = Math.max(0, Math.min(y2 - MIN_SIZE, y1 + dy));
        if (mode.includes('s')) y2 = Math.min(1000, Math.max(y1 + MIN_SIZE, y2 + dy));
      }
      current = { ...start, x1, y1, x2, y2 };
      setDraft({ index: box.elementIndex, box: current });
    };

    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      setDraft(null);
      onChangeBox(box.elementIndex, normalizeBox(current));
    };

    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  };

  // Drag a polygon by its body (vertex null) or one of its points.
  const startPolygonDrag = (e: React.PointerEvent, box: EditableBox, vertex: number | null) => {
    e.preventDefault();
    e.stopPropagation();
    onSelect(box.elementIndex);
    const root = rootRef.current;
    const start = box.points;
    if (!root || !start) return;
    const startX = e.clientX;
    const startY = e.clientY;
    const bounds = pointsBounds(start);
    let current = start;

    const move = (ev: PointerEvent) => {
      const rect = root.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      let dx = ((ev.clientX - startX) / rect.width) * 1000;
      let dy = ((ev.clientY - startY) / rect.height) * 1000;
      if (vertex == null) {
        // the whole polygon stays inside the image
        dx = Math.max(-bounds.x1, Math.min(1000 - bounds.x2, dx));
        dy = Math.max(-bounds.y1, Math.min(1000 - bounds.y2, dy));
        current = start.map((v, i) => v + (i % 2 ? dy : dx));
      } else {
        current = start.map((v, i) =>
          i === vertex * 2 ? clamp1000(v + dx) : i === vertex * 2 + 1 ? clamp1000(v + dy) : v,
        );
      }
      setDraft({ index: box.elementIndex, box: { ...box, ...pointsBounds(current), points: current } });
    };

    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      setDraft(null);
      if (current === start) return;
      const points = current.map(v => clamp1000(Math.round(v)));
      onChangeBox(box.elementIndex, pointsBounds(points), points);
    };

    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  };

  const removeVertex = (box: EditableBox, vertex: number) => {
    // a polygon keeps three points
    if (!box.points || box.points.length <= 6) return;
    const points = box.points.filter((_, i) => i !== vertex * 2 && i !== vertex * 2 + 1);
    onChangeBox(box.elementIndex, pointsBounds(points), points);
  };

  // Draw an outline by hand: every pointer move adds to it, release closes it.
  const drawOutline = (e: React.PointerEvent) => {
    const p0 = toNorm(e.clientX, e.clientY);
    let path: [number, number][] = [[p0.x, p0.y]];
    setOutlineDraft(path);

    const move = (ev: PointerEvent) => {
      const p = toNorm(ev.clientX, ev.clientY);
      const last = path[path.length - 1];
      if (Math.hypot(p.x - last[0], p.y - last[1]) < 2) return;
      path = [...path, [p.x, p.y]];
      setOutlineDraft(path);
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      setOutlineDraft(null);
      const points = simplifyOutline(path).flatMap(([x, y]) => [Math.round(x), Math.round(y)]);
      const bounds = pointsBounds(points);
      if (points.length >= 6 && bounds.x2 - bounds.x1 >= MIN_SIZE && bounds.y2 - bounds.y1 >= MIN_SIZE) {
        onCreateBox(bounds, points);
      }
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  };

  // Pointer-down on the empty root: draw a new box or outline (drawing mode) or deselect.
  const onRootPointerDown = (e: React.PointerEvent) => {
    if (!drawing) {
      onSelect(null);
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    if (!rootRef.current) return;
    if (drawShape === 'polygon') {
      drawOutline(e);
      return;
    }
    const p0 = toNorm(e.clientX, e.clientY);
    let cur = { x1: p0.x, y1: p0.y, x2: p0.x, y2: p0.y };
    setDrawDraft(cur);

    const move = (ev: PointerEvent) => {
      const p = toNorm(ev.clientX, ev.clientY);
      cur = { x1: p0.x, y1: p0.y, x2: p.x, y2: p.y };
      setDrawDraft({ ...cur });
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      setDrawDraft(null);
      const nb = normalizeBox(cur);
      if (nb.x2 - nb.x1 >= MIN_SIZE && nb.y2 - nb.y1 >= MIN_SIZE) onCreateBox(nb);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  };

  const handles: { mode: DragMode; cls: string }[] = [
    { mode: 'nw', cls: 'top-0 left-0 -translate-x-1/2 -translate-y-1/2 cursor-nwse-resize' },
    { mode: 'ne', cls: 'top-0 right-0 translate-x-1/2 -translate-y-1/2 cursor-nesw-resize' },
    { mode: 'sw', cls: 'bottom-0 left-0 -translate-x-1/2 translate-y-1/2 cursor-nesw-resize' },
    { mode: 'se', cls: 'bottom-0 right-0 translate-x-1/2 translate-y-1/2 cursor-nwse-resize' },
  ];

  return (
    <div
      ref={rootRef}
      onPointerDown={onRootPointerDown}
      className={classNames('absolute inset-0', drawing ? 'cursor-crosshair' : '')}
    >
      {/* polygons: one svg under the boxes, in the same 0-1000 space */}
      <svg
        className="absolute inset-0 w-full h-full pointer-events-none"
        viewBox="0 0 1000 1000"
        preserveAspectRatio="none"
      >
        {boxes.map(box => {
          const pos = draft && draft.index === box.elementIndex ? draft.box : box;
          if (!pos.points) return null;
          const colorIndex = box.colorIndex ?? box.elementIndex;
          const showSelected = selectedIndex === box.elementIndex && !drawing;
          return (
            <polygon
              key={box.elementIndex}
              points={svgPoints(pos.points)}
              fill={boxColorAlpha(colorIndex, showSelected ? 0.25 : 0.12)}
              stroke={showSelected ? '#ffffff' : boxColor(colorIndex)}
              strokeWidth={2}
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
              onPointerDown={drawing ? undefined : e => startPolygonDrag(e, { ...box, points: pos.points }, null)}
              style={{ pointerEvents: drawing ? 'none' : 'auto', cursor: 'move', touchAction: 'none' }}
            />
          );
        })}
        {outlineDraft && (
          <polygon
            points={svgPoints(outlineDraft.flat())}
            fill="rgba(255, 255, 255, 0.1)"
            stroke="#ffffff"
            strokeWidth={2}
            strokeDasharray="6 4"
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
          />
        )}
      </svg>
      {boxes.map(box => {
        const pos = draft && draft.index === box.elementIndex ? draft.box : box;
        const selected = selectedIndex === box.elementIndex;
        const showSelected = selected && !drawing;
        const color = boxColor(box.colorIndex ?? box.elementIndex);
        if (pos.points) {
          const points = pos.points;
          return (
            <div key={box.elementIndex} className="absolute inset-0 pointer-events-none">
              {box.label && (
                <span
                  title={box.label}
                  className="absolute px-1 py-0.5 text-[9px] leading-tight font-medium whitespace-pre-line break-words line-clamp-2 text-gray-900"
                  style={{
                    left: `${pos.x1 / 10}%`,
                    top: `${pos.y1 / 10}%`,
                    maxWidth: `${(pos.x2 - pos.x1) / 10}%`,
                    backgroundColor: color,
                  }}
                >
                  {box.label}
                </span>
              )}
              {showSelected &&
                points.map(
                  (_, i) =>
                    i % 2 === 0 && (
                      <div
                        key={i}
                        title="Drag to move this point, double-click to remove it"
                        onPointerDown={e => startPolygonDrag(e, { ...box, points }, i / 2)}
                        onDoubleClick={() => removeVertex({ ...box, points }, i / 2)}
                        className="absolute w-3 h-3 -translate-x-1/2 -translate-y-1/2 rounded-full border border-gray-900 bg-white touch-none cursor-grab pointer-events-auto"
                        style={{ left: `${points[i] / 10}%`, top: `${points[i + 1] / 10}%` }}
                      />
                    ),
                )}
            </div>
          );
        }
        return (
          <div
            key={box.elementIndex}
            onPointerDown={drawing ? undefined : e => startDrag(e, box, 'move')}
            className={classNames('absolute border-2', {
              'pointer-events-none': drawing,
              'cursor-move touch-none': !drawing,
              'ring-2 ring-blue-400': showSelected,
            })}
            style={{
              left: `${pos.x1 / 10}%`,
              top: `${pos.y1 / 10}%`,
              width: `${(pos.x2 - pos.x1) / 10}%`,
              height: `${(pos.y2 - pos.y1) / 10}%`,
              borderColor: showSelected ? '#ffffff' : color,
            }}
          >
            {box.label && (
              <span
                title={box.label}
                className="absolute top-0 left-0 max-w-full px-1 py-0.5 text-[9px] leading-tight font-medium whitespace-pre-line break-words line-clamp-2 text-gray-900 pointer-events-none"
                style={{ backgroundColor: color }}
              >
                {box.label}
              </span>
            )}
            {selected &&
              !drawing &&
              handles.map(h => (
                <div
                  key={h.mode}
                  onPointerDown={e => startDrag(e, { ...box, ...pos }, h.mode)}
                  className={classNames(
                    'absolute w-3 h-3 rounded-sm border border-gray-900 bg-white touch-none',
                    h.cls,
                  )}
                />
              ))}
          </div>
        );
      })}
      {drawDraft && (
        <div
          className="absolute border-2 border-dashed border-white bg-white/10 pointer-events-none"
          style={{
            left: `${Math.min(drawDraft.x1, drawDraft.x2) / 10}%`,
            top: `${Math.min(drawDraft.y1, drawDraft.y2) / 10}%`,
            width: `${Math.abs(drawDraft.x2 - drawDraft.x1) / 10}%`,
            height: `${Math.abs(drawDraft.y2 - drawDraft.y1) / 10}%`,
          }}
        />
      )}
    </div>
  );
}

// Absolute overlay layer of boxes. Place inside a `relative` container that wraps
// the image (e.g. inside react-zoom-pan-pinch's TransformComponent) so boxes
// track the image during zoom/pan. Coords are percentages of the frame, so this
// is resolution-independent. pointer-events-none keeps zoom/pan working through it.
export default function BoundingBoxOverlay({ boxes }: { boxes: OverlayBox[] }) {
  return (
    <div className="absolute inset-0 pointer-events-none">
      <svg className="absolute inset-0 w-full h-full" viewBox="0 0 1000 1000" preserveAspectRatio="none">
        {boxes.map(
          (b, i) =>
            b.points && (
              <polygon
                key={i}
                points={svgPoints(b.points)}
                fill={boxColorAlpha(b.colorIndex ?? i, 0.12)}
                stroke={boxColor(b.colorIndex ?? i)}
                strokeWidth={2}
                strokeLinejoin="round"
                vectorEffect="non-scaling-stroke"
              />
            ),
        )}
      </svg>
      {boxes.map((b, i) => {
        const color = boxColor(b.colorIndex ?? i);
        if (b.points) {
          return b.label ? (
            <span
              key={i}
              title={b.label}
              className="absolute px-1 py-0.5 text-[9px] leading-tight font-medium whitespace-pre-line break-words line-clamp-3 text-gray-900"
              style={{
                left: `${b.x1 / 10}%`,
                top: `${b.y1 / 10}%`,
                maxWidth: `${(b.x2 - b.x1) / 10}%`,
                backgroundColor: color,
              }}
            >
              {b.label}
            </span>
          ) : null;
        }
        return (
          <div
            key={i}
            className="absolute border-2"
            style={{
              left: `${b.x1 / 10}%`,
              top: `${b.y1 / 10}%`,
              width: `${(b.x2 - b.x1) / 10}%`,
              height: `${(b.y2 - b.y1) / 10}%`,
              borderColor: color,
            }}
          >
            {b.label && (
              <span
                title={b.label}
                className="absolute top-0 left-0 max-w-full px-1 py-0.5 text-[9px] leading-tight font-medium whitespace-pre-line break-words line-clamp-3 text-gray-900"
                style={{ backgroundColor: color }}
              >
                {b.label}
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}
