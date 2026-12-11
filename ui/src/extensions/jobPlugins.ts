'use client';
// Runtime-loaded job page plugins. An extension package ships a plugin.tsx
// (see README.md here) with a default exported component and an
// AI_TOOLKIT_UI_PLUGIN declaration of the process types it belongs to.
// /api/job_plugins transpiles the files and this module evaluates them in the
// browser, so an edited plugin only needs a page reload, never a rebuild.
import React, { useEffect } from 'react';
import * as ReactJsxRuntime from 'react/jsx-runtime';
import * as ReactJsxDevRuntime from 'react/jsx-dev-runtime';
import Link from 'next/link';
import { createGlobalState } from 'react-global-hooks';
import type { Job } from '@prisma/client';
import * as api from '@/utils/api';

export interface JobPluginProps {
  job: Job;
}

export interface JobPluginInfo {
  /** process types (the python extension uid, config.process[0].type) the tab shows for */
  types: string[];
  /** tab label, defaults to "Plugin" */
  name?: string;
}

export interface JobPlugin {
  id: string; // "<dir>/<package>"
  key: string; // changes when the file changes
  file: string;
  info: JobPluginInfo;
  component: React.ComponentType<JobPluginProps>;
}

// what `import ... from '<name>'` resolves to inside a plugin, already in the page
const SHIM: { [name: string]: any } = {
  react: React,
  'react/jsx-runtime': ReactJsxRuntime,
  'react/jsx-dev-runtime': ReactJsxDevRuntime,
  'next/link': { __esModule: true, default: Link },
  '@/utils/api': api,
  // types only
  '@/types': {},
  '@prisma/client': {},
  '@/extensions/jobPlugins': {},
};

// importable too, fetched only when a plugin asks for them. A package has to
// be listed here to be importable: the browser can only load what was bundled
const LAZY: { [name: string]: () => Promise<any> } = {
  'react-dom': () => import('react-dom'),
  '@headlessui/react': () => import('@headlessui/react'),
  'react-icons/cg': () => import('react-icons/cg'),
  'react-icons/fa': () => import('react-icons/fa'),
  'react-icons/fa6': () => import('react-icons/fa6'),
  'react-icons/io5': () => import('react-icons/io5'),
  'react-icons/lu': () => import('react-icons/lu'),
  'react-icons/md': () => import('react-icons/md'),
  'lucide-react': () => import('lucide-react'),
  classnames: () => import('classnames'),
  axios: () => import('axios'),
  uplot: () => import('uplot'),
  'react-select': () => import('react-select'),
  'react-virtuoso': () => import('react-virtuoso'),
  'react-zoom-pan-pinch': () => import('react-zoom-pan-pinch'),
  'react-dropzone': () => import('react-dropzone'),
  'react-global-hooks': () => import('react-global-hooks'),
  uuid: () => import('uuid'),
  yaml: () => import('yaml'),
  '@/hooks/useJob': () => import('@/hooks/useJob'),
  '@/hooks/usePollLoop': () => import('@/hooks/usePollLoop'),
  '@/hooks/useJobLog': () => import('@/hooks/useJobLog'),
  '@/hooks/useJobLossLog': () => import('@/hooks/useJobLossLog'),
  '@/hooks/useSampleImages': () => import('@/hooks/useSampleImages'),
  '@/utils/jobs': () => import('@/utils/jobs'),
  '@/components/formInputs': () => import('@/components/formInputs'),
};

interface PluginModule {
  id: string;
  file: string;
  mtimeMs: number;
  code: string;
}

interface JobPluginsState {
  plugins: JobPlugin[];
  errors: string[];
  isLoaded: boolean;
}

const state = createGlobalState<JobPluginsState>({ plugins: [], errors: [], isLoaded: false });
let inflight: Promise<void> | null = null;
// evaluated plugins by key, so an unchanged file keeps its component (and its react state)
const evaluated = new Map<string, JobPlugin>();

const evaluateModule = async (mod: PluginModule): Promise<JobPlugin> => {
  const key = `${mod.id}:${mod.mtimeMs}`;
  const cached = evaluated.get(key);
  if (cached) return cached;

  // require is synchronous, so the lazy imports are fetched before the code runs
  const names = [...mod.code.matchAll(/\brequire\(\s*["']([^"']+)["']\s*\)/g)].map(m => m[1]);
  const lazy: { [name: string]: any } = {};
  await Promise.all(
    names.filter(name => !(name in SHIM) && name in LAZY).map(async name => (lazy[name] = await LAZY[name]())),
  );

  const module = { exports: {} as any };
  const require = (name: string) => {
    if (name in SHIM) return SHIM[name];
    if (name in lazy) return lazy[name];
    const available = [...Object.keys(SHIM), ...Object.keys(LAZY)].join(', ');
    throw new Error(`cannot import "${name}" (available: ${available})`);
  };
  new Function('require', 'module', 'exports', mod.code)(require, module, module.exports);

  const component = module.exports.default;
  const info = module.exports.AI_TOOLKIT_UI_PLUGIN;
  if (typeof component !== 'function') throw new Error('must default export a react component');
  if (!info || !Array.isArray(info.types) || info.types.some((t: any) => typeof t !== 'string')) {
    throw new Error('must export AI_TOOLKIT_UI_PLUGIN = { types: string[] }');
  }
  const plugin: JobPlugin = { id: mod.id, key, file: mod.file, info, component };
  evaluated.set(key, plugin);
  return plugin;
};

export const loadJobPlugins = async (): Promise<void> => {
  if (inflight) return inflight;
  inflight = (async () => {
    try {
      const res = await api.apiClient.get('/api/job_plugins');
      const modules: PluginModule[] = res.data?.modules || [];
      const errors: string[] = (res.data?.errors || []).map((e: any) => `${e.id}: ${e.error}`);
      const plugins: JobPlugin[] = [];
      for (const mod of modules) {
        try {
          plugins.push(await evaluateModule(mod));
        } catch (e: any) {
          errors.push(`${mod.id}: ${e?.message || e}`);
        }
      }
      for (const err of errors) console.error('[job_plugins]', err);
      const keep = new Set(plugins.map(p => p.key));
      for (const key of evaluated.keys()) if (!keep.has(key)) evaluated.delete(key);
      state.set({ plugins, errors, isLoaded: true });
    } catch (e: any) {
      const msg = e?.response?.data?.error || e?.message || String(e);
      console.error('[job_plugins]', msg);
      state.set({ ...state.get(), errors: [msg], isLoaded: true });
    } finally {
      inflight = null;
    }
  })();
  return inflight;
};

/** The python extension uid a job runs, config.process[0].type. */
export const jobProcessType = (job: Job | null | undefined): string | null => {
  if (!job) return null;
  try {
    const type = JSON.parse(job.job_config)?.config?.process?.[0]?.type;
    return typeof type === 'string' ? type : null;
  } catch {
    return null;
  }
};

/** The plugin for a job. extensions/ loads after extensions_built_in/, so it wins. */
export const findJobPlugin = (plugins: JobPlugin[], job: Job | null | undefined): JobPlugin | null => {
  const type = jobProcessType(job);
  if (type == null) return null;
  let found: JobPlugin | null = null;
  for (const plugin of plugins) if (plugin.info.types.includes(type)) found = plugin;
  return found;
};

/** The plugin for a job, or null. `refresh` re-reads the plugin files on
 * mount (server side is mtime-cached); the job page does that once and the
 * tab itself just reads the result. */
export const useJobPlugin = (job: Job | null | undefined, refresh = false): JobPlugin | null => {
  const [current] = state.use();
  useEffect(() => {
    if (refresh) loadJobPlugins();
  }, [refresh]);
  return findJobPlugin(current.plugins, job);
};
