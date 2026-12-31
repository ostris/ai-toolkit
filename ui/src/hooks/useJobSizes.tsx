'use client';

import { useState } from 'react';
import { apiClient } from '@/utils/api';
import usePollLoop from '@/hooks/usePollLoop';

// job id -> folder size in bytes, null = no folder, missing = not known yet
export type JobSizes = Record<string, number | null>;

export default function useJobSizes(enabled = true, reloadInterval = 5000) {
  const [sizes, setSizes] = useState<JobSizes>({});

  const refreshSizes = async () => {
    if (!enabled) return;
    const res = await apiClient.get('/api/jobs/sizes');
    if (res.data?.sizes) setSizes(res.data.sizes);
  };
  usePollLoop(refreshSizes, enabled ? reloadInterval : null, [enabled]);

  return { sizes, refreshSizes };
}
