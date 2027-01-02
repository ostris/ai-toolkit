// Discovers and transpiles extension UI modules at request time.
//
// Every package under extensions/ and extensions_built_in/ may ship a
// `ui.tsx` (or .ts/.jsx/.js) exporting AI_TOOLKIT_UI_MODELS, the UI
// counterpart of the python AI_TOOLKIT_MODELS list. The files are read from
// disk on each call (mtime-cached), so a new or edited model shows up on the
// next page load without a rebuild. Transpiled with the SWC that ships inside
// Next (native binding, all platforms); evaluation happens in the browser,
// see src/extensions/modelArchs.ts.
//
// The same goes for `plugin.tsx`, a package's tab on the job page, see
// src/extensions/jobPlugins.ts.
import fs from 'fs';
import path from 'path';
import { TOOLKIT_ROOT } from '@/paths';

const EXTENSION_DIRS = ['extensions_built_in', 'extensions'];
type ModuleKind = 'ui' | 'plugin';
const FILE_EXTENSIONS = ['tsx', 'ts', 'jsx', 'js'];

export interface ExtensionUiModule {
  id: string; // "<dir>/<package>"
  file: string; // absolute path
  mtimeMs: number;
  code: string; // CommonJS source
}

export interface ExtensionUiError {
  id: string;
  file: string;
  error: string;
}

const caches: { [kind in ModuleKind]: Map<string, ExtensionUiModule> } = {
  ui: new Map(),
  plugin: new Map(),
};

// the swc binding is a native module resolved at runtime, outside the bundler
// graph. webpack rewrites a statically imported createRequire whose base path
// it cannot evaluate into `(void 0)(...)`, so the builtin is loaded through an
// import both bundlers are told to leave alone.
let swcPromise: Promise<any> | null = null;
const getSwc = () => {
  if (!swcPromise) {
    swcPromise = (async () => {
      const nodeModule = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ 'module');
      const req = nodeModule.createRequire(path.join(TOOLKIT_ROOT, 'ui', 'package.json'));
      return req('next/dist/build/swc');
    })();
  }
  return swcPromise;
};

const transpile = async (file: string, source: string): Promise<string> => {
  const swc = await getSwc();
  const ts = /\.tsx?$/.test(file);
  const out = await swc.transform(source, {
    filename: file,
    jsc: {
      parser: ts ? { syntax: 'typescript', tsx: file.endsWith('x') } : { syntax: 'ecmascript', jsx: true },
      transform: { react: { runtime: 'automatic', development: false } },
      target: 'es2020',
    },
    module: { type: 'commonjs' },
    sourceMaps: false,
    isModule: true,
  });
  return out.code as string;
};

const findFile = (pkgDir: string, kind: ModuleKind): string | null => {
  for (const ext of FILE_EXTENSIONS) {
    const file = path.join(pkgDir, `${kind}.${ext}`);
    try {
      if (fs.statSync(file).isFile()) return file;
    } catch {
      /* not present */
    }
  }
  return null;
};

const listModules = async (
  kind: ModuleKind,
): Promise<{
  modules: ExtensionUiModule[];
  errors: ExtensionUiError[];
}> => {
  const cache = caches[kind];
  const modules: ExtensionUiModule[] = [];
  const errors: ExtensionUiError[] = [];
  const seen = new Set<string>();
  for (const dir of EXTENSION_DIRS) {
    const root = path.join(TOOLKIT_ROOT, dir);
    let entries: fs.Dirent[] = [];
    try {
      entries = fs.readdirSync(root, { withFileTypes: true });
    } catch {
      continue;
    }
    const pkgs = entries
      .filter(e => e.isDirectory() && !e.name.startsWith('.') && !e.name.startsWith('_'))
      .map(e => e.name)
      .sort();
    for (const pkg of pkgs) {
      const file = findFile(path.join(root, pkg), kind);
      if (!file) continue;
      const id = `${dir}/${pkg}`;
      seen.add(id);
      try {
        const mtimeMs = fs.statSync(file).mtimeMs;
        const cached = cache.get(id);
        if (cached && cached.file === file && cached.mtimeMs === mtimeMs) {
          modules.push(cached);
          continue;
        }
        const source = await fs.promises.readFile(file, 'utf8');
        const code = await transpile(file, source);
        const mod = { id, file, mtimeMs, code };
        cache.set(id, mod);
        modules.push(mod);
      } catch (e: any) {
        cache.delete(id);
        errors.push({ id, file, error: e?.message || String(e) });
      }
    }
  }
  for (const id of cache.keys()) if (!seen.has(id)) cache.delete(id);
  return { modules, errors };
};

/** All extension UI modules, built-ins first, packages sorted by name. */
export const listExtensionUiModules = () => listModules('ui');

/** All extension job page plugins (plugin.tsx), same order. */
export const listExtensionPluginModules = () => listModules('plugin');
