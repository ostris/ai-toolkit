'use client';

import { useState } from 'react';
import { Job } from '@prisma/client';
import { apiClient } from '@/utils/api';
import usePollLoop from '@/hooks/usePollLoop';
import { LuChevronDown, LuChevronRight, LuActivity } from 'react-icons/lu';

interface NoiseData {
  coverage: { bin: number; n: number }[];
  heatmap: { sb: number; band: number; v: number; n: number }[];
  min_step: number | null;
  max_step: number | null;
  heatmap_bins: number;
}

const BAND_LABELS = ['80-100', '60-80', '40-60', '20-40', '0-20']; // top row = high noise
const COVERAGE_BINS = 20;

// rel_loss color scale: <=0.5 green (easier than typical at that noise
// level), 1.0 yellow (typical), >=1.5 red (much harder)
function cellColor(v: number | null): string {
  if (v === null) return 'transparent';
  const hue = Math.max(0, Math.min(120, 180 - v * 120));
  return `hsl(${hue}, 65%, 42%)`;
}

interface Props {
  job: Job;
  isTraining: boolean;
}

// Run-level noise insight, aggregated on demand from the per-step rows the
// live_learning_monitor already stores — no extra data collection.
export default function NoisePanel({ job, isTraining }: Props) {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<NoiseData | null>(null);

  usePollLoop(
    async () => {
      if (!open) return;
      try {
        const res = await apiClient.get(`/api/jobs/${job.id}/file_loss`, { params: { view: 'noise' } });
        setData(res.data as NoiseData);
      } catch {
        // ignore; keep whatever we had
      }
    },
    open ? (isTraining ? 30000 : null) : null,
    [job.id, open, isTraining],
  );

  const totalSamples = data?.coverage.reduce((s, c) => s + c.n, 0) ?? 0;
  const maxN = Math.max(1, ...(data?.coverage.map(c => c.n) ?? [1]));

  // grid lookup: [band][stepBin]
  const grid: (NoiseData['heatmap'][number] | undefined)[][] = Array.from({ length: 5 }, () => []);
  if (data) for (const cell of data.heatmap) grid[cell.band][cell.sb] = cell;
  const bins = data?.heatmap_bins ?? 40;

  return (
    <div className="bg-gray-900 rounded-xl border border-gray-800 shrink-0">
      <button
        type="button"
        onClick={() => setOpen(o => !o)}
        className="w-full px-4 py-2.5 flex items-center gap-2 text-left hover:bg-gray-800/40 rounded-xl"
      >
        {open ? <LuChevronDown className="w-4 h-4 text-gray-400" /> : <LuChevronRight className="w-4 h-4 text-gray-400" />}
        <LuActivity className="w-4 h-4 text-gray-400" />
        <span className="text-gray-100 text-sm font-medium">Noise insight</span>
        {totalSamples > 0 && <span className="text-xs text-gray-500">{totalSamples.toLocaleString()} samples</span>}
        <span className="text-xs text-gray-600 ml-auto hidden md:block">
          which noise levels were trained, and how each band&apos;s difficulty evolved
        </span>
      </button>

      {open && (
        <div className="px-4 pb-4 pt-1 flex flex-col lg:flex-row gap-6">
          {!data || data.min_step === null ? (
            <div className="text-xs text-gray-500 py-4">
              No per-step data yet — this fills in while the job trains (needs the loss log).
            </div>
          ) : (
            <>
              <div className="shrink-0">
                <div className="text-[11px] text-gray-500 mb-1.5">Timestep coverage</div>
                <div className="flex items-end gap-[2px] h-16 w-64" title="how many samples were trained at each timestep (0 = clean, 1000 = pure noise)">
                  {Array.from({ length: COVERAGE_BINS }, (_, bin) => {
                    const n = data.coverage.find(c => c.bin === bin)?.n ?? 0;
                    return (
                      <div
                        key={bin}
                        title={`t ${bin * 50}-${bin * 50 + 49}: ${n.toLocaleString()} samples`}
                        className="flex-1 bg-blue-500/70 rounded-sm min-h-[1px]"
                        style={{ height: `${Math.max(1, (n / maxN) * 100)}%` }}
                      />
                    );
                  })}
                </div>
                <div className="flex justify-between w-64 text-[10px] text-gray-600 mt-1">
                  <span>t 0</span>
                  <span>t 1000</span>
                </div>
              </div>

              <div className="min-w-0 flex-1">
                <div className="text-[11px] text-gray-500 mb-1.5">
                  Noise-adjusted loss per band over the run{' '}
                  <span className="text-gray-600">(green easier than typical · yellow typical · red harder)</span>
                </div>
                <div className="flex gap-2">
                  <div className="flex flex-col justify-between text-[10px] text-gray-600 shrink-0 h-20">
                    {BAND_LABELS.map(l => (
                      <span key={l}>{l}</span>
                    ))}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="grid gap-[2px] h-20" style={{ gridTemplateColumns: `repeat(${bins}, minmax(0, 1fr))` }}>
                      {Array.from({ length: 5 }, (_, band) =>
                        Array.from({ length: bins }, (_, sb) => {
                          const cell = grid[band][sb];
                          const stepLo = data.min_step! + Math.round(((hi() - data.min_step!) * sb) / bins);
                          const stepHi = data.min_step! + Math.round(((hi() - data.min_step!) * (sb + 1)) / bins);
                          return (
                            <div
                              key={`${band}-${sb}`}
                              title={
                                cell
                                  ? `steps ${stepLo}-${stepHi} · band ${BAND_LABELS[band]} · avg adj. loss ${cell.v.toFixed(2)} (${cell.n} samples)`
                                  : `steps ${stepLo}-${stepHi} · band ${BAND_LABELS[band]} · no samples`
                              }
                              className="rounded-[2px] h-full"
                              style={{ backgroundColor: cell ? cellColor(cell.v) : 'rgba(255,255,255,0.04)' }}
                            />
                          );
                        }),
                      )}
                    </div>
                    <div className="flex justify-between text-[10px] text-gray-600 mt-1">
                      <span>step {data.min_step.toLocaleString()}</span>
                      <span>step {hi().toLocaleString()}</span>
                    </div>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );

  function hi() {
    return data?.max_step ?? 0;
  }
}
