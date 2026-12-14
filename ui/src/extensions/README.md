# Extension UI modules

A model package registers its python classes in `AI_TOOLKIT_MODELS`
(`extensions/<pkg>/__init__.py`). To show those archs in the web UI (training
form and Generate page) add a `ui.tsx` next to it exporting the UI entries:

```tsx
// extensions/<pkg>/ui.tsx
import type { ModelArch } from '@/app/jobs/new/options';

export const AI_TOOLKIT_UI_MODELS: ModelArch[] = [
  {
    name: 'my_arch', // must equal the python class's `arch`
    label: 'My Model',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['org/my-model', ''],
      'config.process[0].model.quantize': [true, false],
    },
  },
];
```

- The file is read and transpiled by the UI server on every page load
  (`/api/model_archs`), so adding or editing one needs no rebuild. `.ts`,
  `.jsx` and `.js` also work.
- The `ModelArch` shape is in `ui/src/app/jobs/new/options.tsx`; the built-in
  tables in `extensions_built_in/*/ui.tsx` are the reference examples.
- Code runs in the browser. Only these imports are available: `react`,
  `next/link`, `@/helpers/defaultSamples`, `@/components/formInputs`, plus
  `@/app/jobs/new/options`, and type-only imports from `@/types`.
- Entries are merged by `name`; `extensions/` loads after
  `extensions_built_in/`, so an extension can override a built-in entry.
- A module that fails to compile or evaluate is skipped and logged in the
  browser console; the others still load.
- Type check: `cd ui && npm run check_extensions` (uses the repo root
  `tsconfig.json`, which editors also pick up for these files).

# Job page plugins

An extension package can add its own tab to the job page. Put a `plugin.tsx`
next to the package's `__init__.py`:

```tsx
// extensions/<pkg>/plugin.tsx
import { useState } from 'react';
import type { JobPluginInfo, JobPluginProps } from '@/extensions/jobPlugins';

export const AI_TOOLKIT_UI_PLUGIN: JobPluginInfo = {
  types: ['my_process_type'], // the python Extension `uid` (config.process[0].type)
  name: 'My Tab', // tab label, defaults to "Plugin"
};

export default function MyPlugin({ job }: JobPluginProps) {
  const [count, setCount] = useState(0);
  return <button onClick={() => setCount(count + 1)}>{job.name}: {count}</button>;
}
```

- The tab shows on every job whose process type is in `types`. The default
  export is rendered in the area under the tab bar and gets the `job` row
  (`job.job_config` is the config as a JSON string).
- The file is read and transpiled by the UI server when the job page loads
  (`/api/job_plugins`), so an edit only needs a page reload, never a rebuild.
  `.ts`, `.jsx` and `.js` also work. It is one file: relative imports are not
  resolved.
- Code runs in the browser, and the browser can only import what the app
  bundled. The importable modules are the `SHIM` and `LAZY` tables in
  `ui/src/extensions/jobPlugins.ts` (react, the icon sets, headlessui, uplot,
  `@/utils/api`, a few hooks, ...). `LAZY` entries are fetched only when a
  plugin imports them. To use another package or app module, add a line to
  `LAZY`; that one change does need the UI rebuilt (or the dev server).
- Tailwind only generates the classes the app itself uses, so ship your own
  css (a `<style>` element or inline styles) for anything else.
- To talk to the running trainer, have it serve http and reach it through a
  rewrite in `ui/next.config.ts` (see `extensions/live_human_preference`, the
  reference plugin). Calls to the UI's own API go through `apiClient` from
  `@/utils/api`, which adds the auth header.
- A plugin that fails to compile or evaluate is skipped and logged in the
  browser console (`[job_plugins]`); one that throws while rendering shows the
  error in its tab.
- `extensions/` loads after `extensions_built_in/`, so an extension can
  replace a built-in plugin for the same type.
- Type check: `cd ui && npm run check_extensions`.
