'use client';

import { useEffect, useState } from 'react';
import { apiClient } from '@/utils/api';
import usePollLoop from '@/hooks/usePollLoop';

export interface StepHistoryItem {
  path: string;
  loss: number | null;
  rel_loss: number | null;
  timestep: number | null;
  train_width: number | null;
  train_height: number | null;
  // the file's usual noise-adjusted loss up to this step
  difficulty: number | null;
}

export interface StepHistoryData {
  step: number;
  wall_time: number | null;
  items: StepHistoryItem[];
  metrics: Record<string, number | string>;
}

export interface StepHistoryRange {
  min_step: number | null;
  max_step: number | null;
}

// The step range recorded in file_losses. Cheap (MIN/MAX over an indexed
// column); poll it a bit slower than the live batch itself.
export function useStepHistoryRange(jobID: string, intervalMs: number | null = 5000): StepHistoryRange {
  const [range, setRange] = useState<StepHistoryRange>({ min_step: null, max_step: null });
  usePollLoop(
    async () => {
      try {
        const res = await apiClient.get(`/api/jobs/${jobID}/step_history`);
        setRange({ min_step: res.data?.min_step ?? null, max_step: res.data?.max_step ?? null });
      } catch {
        // no loss_log.db / no file_losses table yet
      }
    },
    intervalMs,
    [jobID],
  );
  return range;
}

// Everything that happened at one past step. Fetched on demand as the
// scrubber moves; the backend reads only already-stored rows.
export function useStepHistory(jobID: string, step: number | null) {
  const [data, setData] = useState<StepHistoryData | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (step === null || !jobID) {
      setData(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    apiClient
      .get(`/api/jobs/${jobID}/step_history`, { params: { step } })
      .then(res => {
        if (!cancelled) setData(res.data as StepHistoryData);
      })
      .catch(err => {
        if (!cancelled) {
          console.error('Error fetching step history:', err);
          setData(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [jobID, step]);

  return { data, loading };
}
