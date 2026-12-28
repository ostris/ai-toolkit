import { useMemo, useState } from 'react';
import useJobsList from '@/hooks/useJobsList';
import Link from 'next/link';
import UniversalTable, { TableColumn } from '@/components/UniversalTable';
import { GpuInfo } from '@/types';
import JobActionBar from './JobActionBar';
import { Job, Queue } from '@prisma/client';
import useQueueList from '@/hooks/useQueueList';
import classNames from 'classnames';
import { startQueue, stopQueue } from '@/utils/queue';
import { CgSpinner } from 'react-icons/cg';
import useGPUInfo from '@/hooks/useGPUInfo';
import { openConfirm } from '@/components/ConfirmModal';
import {
  deleteJob,
  getAvaliableJobActions,
  getTotalSteps,
  isJobUnfinished,
  markJobAsStopped,
  startJob,
  stopJob,
} from '@/utils/jobs';
import { Pause, Play, RotateCcw, Trash2, X } from 'lucide-react';

interface JobsTableProps {
  autoStartQueue?: boolean;
  onlyActive?: boolean;
  job_type?: string | null;
}

export default function JobsTable({ onlyActive = false, job_type = null }: JobsTableProps) {
  const { jobs, status, refreshJobs } = useJobsList({ onlyActive, reloadInterval: 5000, job_type });
  const { queues, status: queueStatus, refreshQueues } = useQueueList();
  const { gpuList, isGPUInfoLoaded } = useGPUInfo();
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [bulkProgress, setBulkProgress] = useState<{ label: string; done: number; total: number } | null>(null);

  const refresh = () => {
    refreshJobs();
    refreshQueues();
  };

  const isBusy = bulkProgress !== null;

  const selectedJobs = useMemo(() => jobs.filter(job => selectedIds.has(job.id)), [jobs, selectedIds]);
  const selectedRequeueable = useMemo(
    () => selectedJobs.filter(job => getAvaliableJobActions(job).canStart),
    [selectedJobs],
  );
  const selectedQueued = useMemo(() => selectedJobs.filter(job => job.status === 'queued'), [selectedJobs]);
  const selectedStoppable = useMemo(
    () => selectedJobs.filter(job => getAvaliableJobActions(job).canStop),
    [selectedJobs],
  );

  const toggleRow = (id: string) => {
    setSelectedIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  const toggleSection = (sectionJobs: Job[]) => {
    const sectionAllSelected = sectionJobs.length > 0 && sectionJobs.every(job => selectedIds.has(job.id));
    setSelectedIds(prev => {
      const next = new Set(prev);
      if (sectionAllSelected) {
        sectionJobs.forEach(job => next.delete(job.id));
      } else {
        sectionJobs.forEach(job => next.add(job.id));
      }
      return next;
    });
  };

  const runBulkAction = async (label: string, targetJobs: Job[], actionFn: (job: Job) => Promise<void>) => {
    if (targetJobs.length === 0) return;
    setBulkProgress({ label, done: 0, total: targetJobs.length });
    for (let i = 0; i < targetJobs.length; i++) {
      const job = targetJobs[i];
      try {
        await actionFn(job);
        setSelectedIds(prev => {
          const next = new Set(prev);
          next.delete(job.id);
          return next;
        });
      } catch (e) {
        console.error(`Error during "${label}" for job:`, job.name, e);
      }
      setBulkProgress({ label, done: i + 1, total: targetJobs.length });
      refreshJobs();
    }
    setBulkProgress(null);
    refresh();
  };

  const onRequeueJobs = (targetJobs: Job[], title = 'Requeue Jobs') => {
    const queueable = targetJobs.filter(job => getAvaliableJobActions(job).canStart);
    if (queueable.length === 0) return;
    openConfirm({
      title,
      message: `Are you sure you want to requeue ${queueable.length} job${
        queueable.length === 1 ? '' : 's'
      }? They will be added to their respective GPU queues.`,
      type: 'info',
      confirmText: 'Requeue',
      onConfirm: () => runBulkAction('Requeuing', queueable, job => startJob(job.id)),
    });
  };

  const onRemoveFromQueue = (targetJobs: Job[], title = 'Remove from Queue', queueLabel?: string) => {
    const queued = targetJobs.filter(job => job.status === 'queued');
    if (queued.length === 0) return;
    openConfirm({
      title,
      message: `Are you sure you want to remove ${queued.length} queued job${queued.length === 1 ? '' : 's'}${
        queueLabel ? ` from ${queueLabel}` : ''
      }? They will be moved to Idle (not deleted).`,
      type: 'info',
      confirmText: 'Remove from Queue',
      onConfirm: () => runBulkAction('Removing from queue', queued, job => markJobAsStopped(job.id)),
    });
  };

  const onStopJobs = (targetJobs: Job[]) => {
    const stoppable = targetJobs.filter(job => getAvaliableJobActions(job).canStop);
    if (stoppable.length === 0) return;
    openConfirm({
      title: 'Stop Jobs',
      message: `Are you sure you want to stop ${stoppable.length} running job${
        stoppable.length === 1 ? '' : 's'
      }? You CAN resume them later.`,
      type: 'info',
      confirmText: 'Stop',
      onConfirm: () => runBulkAction('Stopping', stoppable, job => stopJob(job.id)),
    });
  };

  const onDeleteJobs = (targetJobs: Job[], title = 'Delete Jobs') => {
    if (targetJobs.length === 0) return;
    const runningCount = targetJobs.filter(job => job.status === 'running').length;
    let message = `Are you sure you want to delete ${targetJobs.length} job${
      targetJobs.length === 1 ? '' : 's'
    }? This will also permanently remove them from your disk.`;
    if (runningCount > 0) {
      message += ` WARNING: ${runningCount} of them ${
        runningCount === 1 ? 'is' : 'are'
      } currently running and will be stopped first.`;
    }
    openConfirm({
      title,
      message,
      type: 'warning',
      confirmText: 'Delete',
      onConfirm: () =>
        runBulkAction('Deleting', targetJobs, async job => {
          if (job.status === 'running') {
            try {
              await stopJob(job.id);
            } catch (e) {
              console.error('Error stopping job before deleting:', e);
            }
          }
          await deleteJob(job.id);
        }),
    });
  };

  const getColumns = (sectionJobs: Job[]): TableColumn[] => {
    const sectionAllSelected = sectionJobs.length > 0 && sectionJobs.every(job => selectedIds.has(job.id));
    return [
      {
        title: (
          <input
            type="checkbox"
            checked={sectionAllSelected}
            onChange={() => toggleSection(sectionJobs)}
            disabled={isBusy}
            className="cursor-pointer accent-blue-500"
          />
        ),
        key: 'select',
        className: 'w-8',
        render: row => (
          <input
            type="checkbox"
            checked={selectedIds.has(row.id)}
            onChange={() => toggleRow(row.id)}
            disabled={isBusy}
            className="cursor-pointer accent-blue-500"
          />
        ),
      },
    {
      title: 'Name',
      key: 'name',
      render: row => {
        let title = row.name;
        let href = `/jobs/${row.id}`;
        // if (row.job_type === 'train') title = `Train: ${title}`;
        if (row.job_type === 'inference') {
          href = `/generate?job=${row.id}`;
          title = (
            <>
              <small className="opacity-50">INFERENCE ENGINE: </small> {row.name}
            </>
          );
        }
        if (row.job_type === 'caption') {
          let splits = row.job_ref.split(/[/\\]/);
          const datasetPath = `${splits[splits.length - 1]}`;
          href = `/datasets/${datasetPath}`;
          title = (
            <>
              <small className="opacity-50">CAPTION: </small> {datasetPath}
            </>
          );
        }
        return (
          <Link href={href} className="font-medium whitespace-nowrap">
            {['running', 'stopping'].includes(row.status) ? (
              <CgSpinner className="inline animate-spin mr-2 text-blue-400" />
            ) : null}
            {title}
          </Link>
        );
      },
    },
    {
      title: 'Steps',
      key: 'steps',
      render: row => {
        const totalSteps = getTotalSteps(row);
        if (!totalSteps) {
          return <></>;
        }

        return (
          <div>
            <div className="text-xs text-gray-400">
              {row.step} / {totalSteps}
            </div>
            <div className="bg-gray-700 rounded-full h-1.5">
              <div
                className="bg-blue-500 h-1.5 rounded-full"
                style={{ width: `${(row.step / totalSteps) * 100}%` }}
              ></div>
            </div>
          </div>
        );
      },
    },
    {
      title: 'GPU',
      key: 'gpu_ids',
    },
    {
      title: 'Status',
      key: 'status',
      render: row => {
        let statusClass = 'text-gray-400';
        if (row.status === 'completed') statusClass = 'text-green-400';
        if (row.status === 'failed') statusClass = 'text-red-400';
        if (row.status === 'running') statusClass = 'text-blue-400';

        return <span className={statusClass}>{row.status}</span>;
      },
    },
    {
      title: 'Info',
      key: 'info',
      className: 'truncate max-w-xs',
    },
    {
      title: 'Actions',
      key: 'actions',
      className: 'text-right',
      render: row => {
        return <JobActionBar job={row} onRefresh={refreshJobs} autoStartQueue={false} />;
      },
    },
    ];
  };

  const jobsDict = useMemo(() => {
    if (!isGPUInfoLoaded) return {};
    if (jobs.length === 0) return {};
    let jd: { [key: string]: { name: string; jobs: Job[] } } = {};
    gpuList.forEach(gpu => {
      jd[`${gpu.index}`] = { name: `${gpu.name}`, jobs: [] };
    });
    jd['Idle'] = { name: 'Idle', jobs: [] };
    jobs.forEach(job => {
      const gpu = gpuList.find(gpu => job.gpu_ids?.split(',').includes(gpu.index.toString())) as GpuInfo;
      const key = `${gpu?.index || '0'}`;
      if (['queued', 'running', 'stopping'].includes(job.status) && key in jd) {
        jd[key].jobs.push(job);
      } else {
        jd['Idle'].jobs.push(job);
      }
    });
    // sort the queued/running jobs by queue position
    Object.keys(jd).forEach(key => {
      if (key === 'Idle') {
        jd[key].jobs.sort((a, b) => {
          // sort by updated_at, newest first
          return new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime();
        });
      } else {
        jd[key].jobs.sort((a, b) => {
          if (a.queue_position === null) return 1;
          if (b.queue_position === null) return -1;
          return a.queue_position - b.queue_position;
        });
      }
    });
    return jd;
  }, [jobs, queues, isGPUInfoLoaded]);

  let isLoading = status === 'loading' || queueStatus === 'loading' || !isGPUInfoLoaded;

  // if job dict is populated, we are always loaded
  if (Object.keys(jobsDict).length > 0) isLoading = false;

  const idleJobs = jobsDict['Idle']?.jobs || [];
  const unfinishedIdleJobs = useMemo(() => idleJobs.filter(isJobUnfinished), [idleJobs]);
  const completedIdleJobs = useMemo(
    () => idleJobs.filter(job => job.status === 'completed' && !isJobUnfinished(job)),
    [idleJobs],
  );

  return (
    <div>
      {(selectedJobs.length > 0 || isBusy) && (
        <div className="fixed top-16 left-1/2 -translate-x-1/2 z-50 flex flex-wrap items-center gap-2 sm:gap-3 px-4 py-2 bg-gray-800 rounded-lg border border-gray-700 shadow-lg max-w-[95vw]">
          {isBusy ? (
            <>
              <CgSpinner className="inline animate-spin text-blue-400" />
              <span className="text-sm text-gray-300">
                {bulkProgress.label} {bulkProgress.done} / {bulkProgress.total}...
              </span>
            </>
          ) : (
            <>
              <span className="text-sm text-gray-300 whitespace-nowrap">
                {selectedJobs.length} job{selectedJobs.length === 1 ? '' : 's'} selected
              </span>
              {selectedRequeueable.length > 0 && (
                <button
                  onClick={() => onRequeueJobs(selectedRequeueable, 'Requeue Selected Jobs')}
                  className="text-xs text-white bg-blue-600 hover:bg-blue-700 px-2 py-1 rounded flex items-center gap-1 whitespace-nowrap"
                >
                  <Play className="w-3.5 h-3.5" />
                  Requeue ({selectedRequeueable.length})
                </button>
              )}
              {selectedQueued.length > 0 && (
                <button
                  onClick={() => onRemoveFromQueue(selectedQueued, 'Remove Selected from Queue')}
                  className="text-xs text-white bg-amber-600 hover:bg-amber-700 px-2 py-1 rounded flex items-center gap-1 whitespace-nowrap"
                >
                  <X className="w-3.5 h-3.5" />
                  Remove from Queue ({selectedQueued.length})
                </button>
              )}
              {selectedStoppable.length > 0 && (
                <button
                  onClick={() => onStopJobs(selectedStoppable)}
                  className="text-xs text-white bg-orange-600 hover:bg-orange-700 px-2 py-1 rounded flex items-center gap-1 whitespace-nowrap"
                >
                  <Pause className="w-3.5 h-3.5" />
                  Stop ({selectedStoppable.length})
                </button>
              )}
              <button
                onClick={() => onDeleteJobs(selectedJobs, 'Delete Selected Jobs')}
                className="text-xs text-white bg-red-600 hover:bg-red-700 px-2 py-1 rounded flex items-center gap-1 whitespace-nowrap"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Delete ({selectedJobs.length})
              </button>
              <button
                onClick={() => setSelectedIds(new Set())}
                className="text-xs text-gray-300 bg-gray-700 hover:bg-gray-600 px-2 py-1 rounded whitespace-nowrap"
              >
                Clear
              </button>
            </>
          )}
        </div>
      )}
      {Object.keys(jobsDict)
        .sort()
        .filter(key => key !== 'Idle')
        .map(gpuKey => {
          const queue = queues.find(q => `${q.gpu_ids}` === gpuKey) as Queue;
          const gpuJobs = jobsDict[gpuKey].jobs;
          const queuedInGpu = gpuJobs.filter(job => job.status === 'queued');
          return (
            <div key={gpuKey} className="mb-6">
              <div
                className={classNames(
                  'text-md flex flex-wrap gap-y-1 px-2 sm:px-4 py-1 rounded-t-lg',
                  { 'bg-green-600 dark:bg-green-900': queue?.is_running },
                  { 'bg-red-600 dark:bg-red-900': !queue?.is_running },
                )}
              >
                <div className="flex items-center space-x-2 flex-1 min-w-0 py-2">
                  <h2 className="font-semibold text-white truncate">{jobsDict[gpuKey].name}</h2>
                  <span className="px-2 py-0.5 bg-gray-700 rounded-full text-xs text-gray-300 flex-shrink-0">
                    # {queue?.gpu_ids}
                  </span>
                </div>
                <div className="text-sm text-gray-300 italic flex flex-wrap items-center gap-2 flex-shrink-0">
                  {queuedInGpu.length > 0 && (
                    <button
                      disabled={isBusy}
                      onClick={() =>
                        onRemoveFromQueue(queuedInGpu, 'Remove All from Queue', `${jobsDict[gpuKey].name} queue`)
                      }
                      className="not-italic text-xs text-white bg-gray-700/80 hover:bg-gray-700 disabled:opacity-40 px-2 py-1 rounded flex items-center gap-1"
                    >
                      <X className="w-3.5 h-3.5" />
                      Remove All ({queuedInGpu.length})
                    </button>
                  )}
                  {queue?.is_running ? (
                    <>
                      <span className="text-green-100 dark:text-green-400">Queue Running</span>
                      <button
                        onClick={async () => {
                          await stopQueue(queue.gpu_ids as string);
                          refresh();
                        }}
                        className="not-italic text-xs text-white bg-red-600 hover:bg-red-700 px-2 py-1 rounded"
                      >
                        STOP
                      </button>
                    </>
                  ) : (
                    <>
                      <span className="text-red-100 dark:text-red-400">Queue Stopped</span>
                      <button
                        onClick={async () => {
                          await startQueue(gpuKey);
                          refresh();
                        }}
                        className="not-italic text-xs text-white bg-green-600 hover:bg-green-700 px-2 py-1 rounded"
                      >
                        START
                      </button>
                    </>
                  )}
                </div>
              </div>
              <UniversalTable
                columns={getColumns(gpuJobs)}
                rows={gpuJobs}
                isLoading={isLoading}
                onRefresh={refresh}
                theadClassName={
                  queue?.is_running
                    ? 'bg-green-700 dark:bg-green-950 text-white dark:text-gray-400'
                    : 'bg-red-700 dark:bg-red-950 text-white dark:text-gray-400'
                }
              />
            </div>
          );
        })}
      {!onlyActive && Object.keys(jobsDict).includes('Idle') && (
        <div className="mb-6">
          <div className="text-md flex flex-wrap gap-2 items-center px-2 sm:px-4 py-1 rounded-t-lg bg-slate-600">
            <div className="flex items-center space-x-2 flex-1 py-2">
              <h2 className="font-semibold text-gray-100">Idle</h2>
              <span className="px-2 py-0.5 bg-slate-700 rounded-full text-xs text-gray-300">{idleJobs.length}</span>
            </div>
            {idleJobs.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 py-1">
                {unfinishedIdleJobs.length > 0 && (
                  <button
                    disabled={isBusy}
                    onClick={() => onRequeueJobs(unfinishedIdleJobs, 'Requeue All Unfinished Jobs')}
                    className="text-xs text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-40 px-2.5 py-1 rounded flex items-center gap-1 whitespace-nowrap"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Requeue Unfinished ({unfinishedIdleJobs.length})
                  </button>
                )}
                {completedIdleJobs.length > 0 && (
                  <button
                    disabled={isBusy}
                    onClick={() => onDeleteJobs(completedIdleJobs, 'Delete All Completed Jobs')}
                    className="text-xs text-gray-100 bg-slate-700 hover:bg-red-700 disabled:opacity-40 px-2.5 py-1 rounded flex items-center gap-1 whitespace-nowrap"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Delete Completed ({completedIdleJobs.length})
                  </button>
                )}
                <button
                  disabled={isBusy}
                  onClick={() => onDeleteJobs(idleJobs, 'Delete All Idle Jobs')}
                  className="text-xs text-white bg-red-600 hover:bg-red-700 disabled:opacity-40 px-2.5 py-1 rounded flex items-center gap-1 whitespace-nowrap"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Delete All ({idleJobs.length})
                </button>
              </div>
            )}
          </div>
          <div className="opacity-75 hover:opacity-100 transition-opacity">
            <UniversalTable columns={getColumns(idleJobs)} rows={idleJobs} isLoading={isLoading} onRefresh={refresh} />
          </div>
        </div>
      )}
    </div>
  );
}
