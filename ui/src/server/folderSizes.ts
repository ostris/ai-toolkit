import fs from 'fs';
import path from 'path';

const ACTIVE_STALE_MS = 60 * 1000;
const IDLE_STALE_MS = 5 * 60 * 1000;
// node's fs pool has 4 threads by default, leave some for other requests
const MAX_CONCURRENT_SCANS = 2;

type SizeEntry = {
  size?: number | null; // undefined until the first scan finishes, null if there is no folder
  scannedAt: number;
  active: boolean;
  scan: Promise<void> | null;
};

// on globalThis so the delete routes and the sizes route always share one cache
const globalForSizes = globalThis as unknown as { __folderSizeEntries?: Map<string, SizeEntry> };
const entries = (globalForSizes.__folderSizeEntries ??= new Map<string, SizeEntry>());

let scansRunning = 0;
const scanQueue: (() => void)[] = [];

const withScanSlot = async <T>(fn: () => Promise<T>): Promise<T> => {
  if (scansRunning >= MAX_CONCURRENT_SCANS) {
    // the finishing scan hands its slot over
    await new Promise<void>(resolve => scanQueue.push(resolve));
  } else {
    scansRunning++;
  }
  try {
    return await fn();
  } finally {
    const next = scanQueue.shift();
    if (next) next();
    else scansRunning--;
  }
};

/** Total bytes of all files under a folder, or null if it can't be read. Symlinks are not followed. */
export const scanFolderSize = async (folder: string): Promise<number | null> => {
  let total = 0;
  const pending = [folder];
  while (pending.length > 0) {
    const dir = pending.pop() as string;
    const dirents = await fs.promises.readdir(dir, { withFileTypes: true }).catch(() => null);
    if (dirents === null) {
      if (dir === folder) return null;
      continue;
    }
    for (const dirent of dirents) {
      const fullPath = path.join(dir, dirent.name);
      if (dirent.isDirectory()) {
        pending.push(fullPath);
      } else if (dirent.isFile()) {
        // files can vanish mid scan while a job rotates checkpoints
        const stat = await fs.promises.stat(fullPath).catch(() => null);
        if (stat) total += stat.size;
      }
    }
  }
  return total;
};

/** Forget the cached size of the folder that holds this file, so the next request rescans it. */
export const clearFolderSizeForFile = (filePath: string) => {
  for (const folder of entries.keys()) {
    if (filePath.startsWith(folder + path.sep)) entries.delete(folder);
  }
};

/**
 * Cached sizes for a list of folders. Starts any scans that are due and waits up
 * to `maxWaitMs` for them. Folders still on their first scan are left out of the
 * result, call again to pick them up.
 */
export const getFolderSizes = async (
  folders: { folder: string; active: boolean }[],
  maxWaitMs = 1000,
): Promise<Map<string, number | null>> => {
  const wanted = new Set(folders.map(f => f.folder));
  for (const key of entries.keys()) {
    if (!wanted.has(key)) entries.delete(key);
  }

  const scans: Promise<void>[] = [];
  for (const { folder, active } of folders) {
    let entry = entries.get(folder);
    if (!entry) {
      entry = { scannedAt: 0, active, scan: null };
      entries.set(folder, entry);
    }
    const target = entry;
    const staleMs = active ? ACTIVE_STALE_MS : IDLE_STALE_MS;
    // a job that just started or ended gets a fresh scan
    const isDue = target.active !== active || Date.now() - target.scannedAt > staleMs;
    if (!target.scan && isDue) {
      target.active = active;
      target.scan = withScanSlot(() => scanFolderSize(folder)).then(size => {
        target.size = size;
        target.scannedAt = Date.now();
        target.scan = null;
      });
    }
    if (target.scan) scans.push(target.scan);
  }

  if (scans.length > 0) {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<void>(resolve => {
      timer = setTimeout(resolve, maxWaitMs);
    });
    await Promise.race([Promise.all(scans), timeout]);
    clearTimeout(timer);
  }

  const sizes = new Map<string, number | null>();
  for (const { folder } of folders) {
    const size = entries.get(folder)?.size;
    if (size !== undefined) sizes.set(folder, size);
  }
  return sizes;
};
