'use client';
import { useMemo, useState } from 'react';
import classNames from 'classnames';
import { Trash2, X, SquareDashed, Lasso } from 'lucide-react';
import { boxColor, boxColorAlpha, DrawShape } from './BoundingBoxOverlay';
import {
  GroundedCaption,
  captionWords,
  isPolygon,
  parseGroundedCaption,
  remapMasks,
  serializeGroundedCaption,
} from '@/helpers/groundedCaption';

const clamp1000 = (n: number) => Math.max(0, Math.min(1000, Math.round(isNaN(n) ? 0 : n)));

// The word under a screen point, from the data-word attribute of the word strip.
function wordAt(x: number, y: number): number | null {
  const el = document.elementFromPoint(x, y)?.closest('[data-word]') as HTMLElement | null;
  const index = el ? parseInt(el.dataset.word || '', 10) : NaN;
  return isNaN(index) ? null : index;
}

interface Props {
  caption: string;
  onChange: (next: string) => void;
  // flat box index: boxes counted across all masks, the image editor's elementIndex
  selectedBoxIndex: number | null;
  onSelectBoxIndex: (i: number | null) => void;
  // the words the next drawn box is for
  wordSelection: [number, number] | null;
  onWordSelection: (selection: [number, number] | null) => void;
  canDraw: boolean;
  isDrawing: boolean;
  // what a drag on the image draws while isDrawing
  drawShape: DrawShape;
  // start drawing a box or a polygon; null stops
  onDraw: (shape: DrawShape | null) => void;
  onSave: () => void;
  isDirty: boolean;
  // remove the grounding and go back to the plain caption; no button without it
  onReset?: () => void;
}

export default function GroundedCaptionSidebar({
  caption,
  onChange,
  selectedBoxIndex,
  onSelectBoxIndex,
  wordSelection,
  onWordSelection,
  canDraw,
  isDrawing,
  drawShape,
  onDraw,
  onSave,
  isDirty,
  onReset,
}: Props) {
  const [showRaw, setShowRaw] = useState(false);
  const grounded = useMemo(() => parseGroundedCaption(caption), [caption]);
  const words = useMemo(() => captionWords(grounded?.caption ?? ''), [grounded]);

  if (!grounded) return null;
  const masks = grounded.masks;

  // Parse fresh, mutate, and emit the JSON so the string stays the single source
  // of truth (shared with the image editor).
  const update = (mutator: (g: GroundedCaption) => void) => {
    const g = parseGroundedCaption(caption);
    if (!g) return;
    mutator(g);
    onChange(serializeGroundedCaption(g));
  };

  // flat index of each mask's first box
  const offsets: number[] = [];
  let boxCount = 0;
  for (const mask of masks) {
    offsets.push(boxCount);
    boxCount += mask.boxes.length;
  }
  const selectedMask =
    selectedBoxIndex == null
      ? -1
      : masks.findIndex((mask, i) => selectedBoxIndex >= offsets[i] && selectedBoxIndex < offsets[i] + mask.boxes.length);

  // each word shows the narrowest mask that covers it
  const wordMask = words.map((_, index) => {
    let best = -1;
    masks.forEach((mask, i) => {
      if (index < mask.first || index > mask.last) return;
      if (best < 0 || mask.last - mask.first < masks[best].last - masks[best].first) best = i;
    });
    return best;
  });

  const selection = wordSelection && wordSelection[0] >= 0 && wordSelection[1] < words.length ? wordSelection : null;
  const selectionText = selection ? words.slice(selection[0], selection[1] + 1).join(' ') : '';

  // Press on a word and drag across others to select a run of words. Shift-click
  // extends the current selection.
  const onWordsPointerDown = (e: React.PointerEvent) => {
    const index = wordAt(e.clientX, e.clientY);
    if (index == null) return;
    e.preventDefault();
    const anchor = e.shiftKey && selection ? (index < selection[0] ? selection[1] : selection[0]) : index;
    onWordSelection([Math.min(anchor, index), Math.max(anchor, index)]);
    const move = (ev: PointerEvent) => {
      const at = wordAt(ev.clientX, ev.clientY);
      if (at != null) onWordSelection([Math.min(anchor, at), Math.max(anchor, at)]);
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  };

  const setCaptionText = (next: string) => {
    update(g => {
      g.masks = remapMasks(captionWords(g.caption), captionWords(next), g.masks);
      g.caption = next;
    });
    onWordSelection(null);
    onSelectBoxIndex(null);
  };

  const removeBox = (maskIndex: number, boxIndex: number) => {
    update(g => {
      g.masks[maskIndex].boxes.splice(boxIndex, 1);
      if (!g.masks[maskIndex].boxes.length) g.masks.splice(maskIndex, 1);
    });
    onSelectBoxIndex(null);
  };

  const removeMask = (maskIndex: number) => {
    update(g => {
      g.masks.splice(maskIndex, 1);
    });
    onSelectBoxIndex(null);
  };

  return (
    <div className="flex flex-col gap-4 text-sm">
      {/* Header — stays pinned while the form scrolls */}
      <div className="sticky -top-3 z-20 -mx-3 -mt-3 px-3 pt-3 pb-2 bg-gray-950/95 backdrop-blur border-b border-gray-800 flex items-center gap-2">
        <span className="text-xs font-semibold text-gray-200">Grounded Caption</span>
        {isDirty && (
          <span
            className="w-2 h-2 rounded-full bg-blue-500 shadow-[0_0_6px] shadow-blue-500/60"
            title="Unsaved changes"
          />
        )}
        <button
          type="button"
          onClick={onSave}
          disabled={!isDirty}
          className={classNames('ml-auto px-4 py-1.5 rounded-md border text-xs font-medium transition-colors', {
            'bg-green-600 border-green-500 text-white hover:bg-green-500 shadow-sm': isDirty,
            'border-gray-700 text-gray-500 cursor-default': !isDirty,
          })}
        >
          {isDirty ? 'Save' : 'Saved'}
        </button>
      </div>

      <label className="flex flex-col gap-0.5">
        <span className="text-[10px] text-gray-400">Caption</span>
        <textarea
          value={grounded.caption}
          onChange={e => setCaptionText(e.target.value)}
          rows={6}
          placeholder="Write the caption, then select its words below to box them..."
          className="bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100 outline-none focus:border-blue-500 resize-none"
        />
      </label>

      <div className="flex flex-col gap-2 rounded-lg border border-gray-800 bg-gray-900/40 p-2.5">
        <div className="text-[11px] font-semibold uppercase tracking-wide text-gray-400">Words</div>
        {words.length === 0 ? (
          <div className="text-[11px] text-gray-500">The caption is empty.</div>
        ) : (
          <div
            onPointerDown={onWordsPointerDown}
            className="flex flex-wrap gap-x-1 gap-y-1 select-none cursor-pointer text-xs leading-snug"
          >
            {words.map((word, index) => {
              const mask = wordMask[index];
              const picked = selection != null && index >= selection[0] && index <= selection[1];
              const lit = selectedMask >= 0 && index >= masks[selectedMask].first && index <= masks[selectedMask].last;
              return (
                <span
                  key={index}
                  data-word={index}
                  title={`word ${index}`}
                  className={classNames('px-1 py-0.5 rounded border', {
                    'border-white text-white': picked,
                    'border-transparent': !picked,
                    'text-gray-100': !picked && mask >= 0,
                    'text-gray-400 hover:text-gray-200': !picked && mask < 0,
                  })}
                  style={{
                    backgroundColor: picked
                      ? 'rgba(59, 130, 246, 0.55)'
                      : mask >= 0
                        ? boxColorAlpha(mask, lit ? 0.55 : 0.28)
                        : undefined,
                  }}
                >
                  {word}
                </span>
              );
            })}
          </div>
        )}
        <div className="text-[10px] text-gray-500">
          {selection
            ? `Selected ${selection[0]}–${selection[1]}: ${selectionText}`
            : 'Drag across words to select them (shift-click extends), then draw their box or polygon on the image.'}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {(['box', 'polygon'] as DrawShape[]).map(shape => {
            const active = isDrawing && drawShape === shape;
            const Icon = shape === 'box' ? SquareDashed : Lasso;
            return (
              <button
                key={shape}
                type="button"
                onClick={() => onDraw(active ? null : shape)}
                disabled={!canDraw || (!selection && !active)}
                title={
                  !canDraw
                    ? 'Shapes can only be drawn on images'
                    : shape === 'box'
                      ? 'Drag a box on the image for the selected words'
                      : 'Draw an outline by hand on the image for the selected words'
                }
                className={classNames(
                  'flex items-center gap-1.5 px-3 py-1.5 rounded-md border text-xs transition-colors',
                  {
                    'bg-blue-600 border-blue-500 text-white': active,
                    'border-gray-600 text-gray-300 hover:bg-gray-800': !active && canDraw && selection,
                    'border-gray-800 text-gray-600 cursor-default': !active && (!canDraw || !selection),
                  },
                )}
              >
                <Icon className="w-3.5 h-3.5" />
                {active ? 'Drawing… click to cancel' : shape === 'box' ? 'Draw box' : 'Draw polygon'}
              </button>
            );
          })}
          {selection && (
            <button
              type="button"
              onClick={() => onWordSelection(null)}
              className="text-[11px] text-gray-500 hover:text-gray-300"
            >
              clear
            </button>
          )}
        </div>
      </div>

      <div className="flex flex-col gap-2 rounded-lg border border-gray-800 bg-gray-900/40 p-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="text-[11px] font-semibold uppercase tracking-wide text-gray-400">Masks ({masks.length})</div>
          {onReset && (
            <button
              type="button"
              onClick={onReset}
              title="Delete this caption's boxes file and go back to the plain caption"
              className="flex items-center gap-1 text-[11px] text-gray-500 hover:text-rose-400 transition-colors"
            >
              <Trash2 className="w-3 h-3" /> Reset grounding
            </button>
          )}
        </div>
        {masks.length === 0 && <div className="text-[11px] text-gray-500">No words are boxed yet.</div>}
        {masks.map((mask, i) => {
          const active = selectedMask === i;
          return (
            <div
              key={i}
              className={classNames('rounded-md border p-2.5 flex flex-col gap-2 transition-colors', {
                'ring-1 ring-blue-500/40': active,
              })}
              style={{
                backgroundColor: boxColorAlpha(i, active ? 0.22 : 0.12),
                borderColor: active ? boxColor(i) : boxColorAlpha(i, 0.4),
              }}
            >
              <div className="flex items-start gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    onWordSelection([mask.first, mask.last]);
                    onSelectBoxIndex(offsets[i]);
                  }}
                  className={classNames(
                    'flex items-center gap-1.5 text-[11px] font-semibold px-2.5 py-1 rounded-md transition-colors shrink-0',
                    {
                      'bg-blue-600 text-white': active,
                      'bg-gray-800 text-gray-400 hover:text-gray-200': !active,
                    },
                  )}
                  title="Select these words and their first shape"
                >
                  <span
                    className="w-2.5 h-2.5 rounded-sm border border-black/30"
                    style={{ backgroundColor: boxColor(i) }}
                  />
                  #{i + 1}
                </button>
                <div className="min-w-0 flex-1">
                  <div className="text-xs text-gray-100 break-words">
                    {words.slice(mask.first, mask.last + 1).join(' ') || '(outside the caption)'}
                  </div>
                  <div className="text-[10px] text-gray-500">
                    words {mask.first}–{mask.last}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => removeMask(i)}
                  className="text-gray-500 hover:text-rose-400 transition-colors shrink-0"
                  title="Delete these words' shapes"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>

              {mask.boxes.map((box, k) => {
                const flat = offsets[i] + k;
                return (
                  <div
                    key={k}
                    onClick={() => onSelectBoxIndex(flat)}
                    className={classNames('flex items-end gap-1 rounded p-1 border', {
                      'border-white/70': selectedBoxIndex === flat,
                      'border-transparent': selectedBoxIndex !== flat,
                    })}
                  >
                    {isPolygon(box) ? (
                      <div className="flex-1 text-[11px] text-gray-300 py-1">
                        Polygon, {box.length / 2} points
                        <span className="text-gray-500"> · drag its points on the image</span>
                      </div>
                    ) : (
                      <div className="grid grid-cols-4 gap-1 flex-1">
                        {['x1', 'y1', 'x2', 'y2'].map((label, c) => (
                          <label key={c} className="flex flex-col">
                            <span className="text-[9px] text-gray-500">{label}</span>
                            <input
                              type="number"
                              min={0}
                              max={1000}
                              value={box[c]}
                              onChange={e =>
                                update(g => {
                                  g.masks[i].boxes[k][c] = clamp1000(parseInt(e.target.value, 10));
                                })
                              }
                              className="bg-gray-800 border border-gray-700 rounded px-1 py-0.5 text-[11px] text-gray-100 outline-none focus:border-blue-500"
                            />
                          </label>
                        ))}
                      </div>
                    )}
                    <button
                      type="button"
                      onClick={e => {
                        e.stopPropagation();
                        removeBox(i, k);
                      }}
                      className="text-gray-500 hover:text-rose-400 pb-1"
                      title={isPolygon(box) ? 'Remove this polygon' : 'Remove this box'}
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                );
              })}

              {canDraw && (
                <div className="flex gap-3">
                  {(['box', 'polygon'] as DrawShape[]).map(shape => (
                    <button
                      key={shape}
                      type="button"
                      onClick={() => {
                        onWordSelection([mask.first, mask.last]);
                        onDraw(shape);
                      }}
                      className="text-[10px] text-blue-400 hover:text-blue-300"
                    >
                      + draw another {shape}
                    </button>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Advanced raw-JSON escape hatch */}
      <div className="border-t border-gray-800 pt-2">
        <button
          type="button"
          onClick={() => setShowRaw(s => !s)}
          className="text-[11px] text-gray-500 hover:text-gray-300"
        >
          {showRaw ? '▾ Hide raw JSON' : '▸ Raw JSON'}
        </button>
        {showRaw && (
          <textarea
            value={caption}
            onChange={e => onChange(e.target.value)}
            rows={10}
            spellCheck={false}
            className="mt-1 w-full bg-gray-800 border border-gray-700 rounded p-2 text-[11px] font-mono text-gray-100 outline-none resize-none"
          />
        )}
      </div>
    </div>
  );
}
