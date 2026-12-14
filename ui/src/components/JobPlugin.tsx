'use client';

import React from 'react';
import { Job } from '@prisma/client';
import { useJobPlugin } from '@/extensions/jobPlugins';

interface JobPluginProps {
  job: Job;
}

// a plugin is extension code loaded at runtime: show its crash instead of taking the page down
class PluginErrorBoundary extends React.Component<{ children: React.ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error) {
    console.error('[job_plugins]', error);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="p-4">
          <p className="text-red-400">Plugin crashed</p>
          <pre className="mt-2 text-xs whitespace-pre-wrap">{this.state.error.stack || this.state.error.message}</pre>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function JobPlugin({ job }: JobPluginProps) {
  const plugin = useJobPlugin(job);

  if (!plugin) {
    return <p className="p-4">No plugin for this job</p>;
  }

  const Component = plugin.component;
  // the plugin gets the whole area under the bars to fill
  // 80px = top bar (48px) + tab bar (32px)
  return (
    <div className="w-full h-[calc(100dvh-80px)] overflow-auto">
      <PluginErrorBoundary key={plugin.key}>
        <Component job={job} />
      </PluginErrorBoundary>
    </div>
  );
}
