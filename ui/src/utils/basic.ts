import { withReadKey } from '@/utils/readKey';

export const objectCopy = <T>(obj: T): T => {
  return JSON.parse(JSON.stringify(obj)) as T;
};

export const wait = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

export const imgExtensions = ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.svg', '.bmp'];
export const videoExtensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v', '.flv'];
export const audioExtensions = ['.mp3', '.wav', '.flac', '.ogg'];

// suffix match: slice(-4) missed 5-char extensions like .flac/.jpeg/.webp
const hasExt = (filePath: string, exts: string[]) => exts.some(ext => filePath.toLowerCase().endsWith(ext));
export const isVideo = (filePath: string) => hasExt(filePath, videoExtensions);
export const isImage = (filePath: string) => hasExt(filePath, imgExtensions);
export const isAudio = (filePath: string) => hasExt(filePath, audioExtensions);
// text-generating models write their samples as .txt
export const isText = (filePath: string) => filePath.toLowerCase().endsWith('.txt');

export const tagsToObj = (tagStr: string): Record<string, any> => {
  const result: Record<string, any> = {};
  const regex = /<([A-Z_][A-Z0-9_]*)>([\s\S]*?)<\/\1>/g;
  let match;
  while ((match = regex.exec(tagStr)) !== null) {
    const value = match[2].trim();
    try {
      result[match[1]] = JSON.parse(value);
    } catch {
      result[match[1]] = value;
    }
  }
  return result;
};

export const objToTags = (obj: Record<string, any>): string => {
  return Object.entries(obj)
    .map(([key, value]) => {
      const content = typeof value === 'string' ? value : JSON.stringify(value);
      return `<${key}>${content}</${key}>`;
    })
    .join('\n');
};

export const formatBytes = (bytes: number) => {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${unit === 0 ? value : value.toFixed(1)} ${units[unit]}`;
};

// Xd, Xm (months) or Xy by local calendar date, always rounded down
export const formatAge = (date: Date, now: Date = new Date()) => {
  let months = (now.getFullYear() - date.getFullYear()) * 12 + now.getMonth() - date.getMonth();
  if (now.getDate() < date.getDate()) months--;
  if (months >= 12) return `${Math.floor(months / 12)}y`;
  if (months >= 1) return `${months}m`;
  // UTC midnights so daylight saving changes can't shift the day count
  const dayNumber = (d: Date) => Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 86400000;
  const days = dayNumber(now) - dayNumber(date);
  return `${Math.max(days, 0)}d`;
};

export const getFilename = (filePath: string) => {
  const idx = Math.max(filePath.lastIndexOf('/'), filePath.lastIndexOf('\\'));
  return idx === -1 ? filePath : filePath.slice(idx + 1);
};

export const getFoldername = (filePath: string) => {
  const idx = Math.max(filePath.lastIndexOf('/'), filePath.lastIndexOf('\\'));
  return idx === -1 ? '' : filePath.slice(0, idx);
};

/**
 * Encode an absolute file path for /api/files/ and /api/img/ URLs as
 * `<encoded folder>/<encoded filename>` — two URL segments, so the last one is
 * the real filename and downloaders (wget, curl -O, browsers) save it under
 * that name instead of the fully-escaped path. Works for posix and Windows
 * paths (`C:\foo\bar.safetensors` -> `C%3A%5Cfoo/bar.safetensors`). The
 * servers accept both this and the legacy single-segment
 * `encodeURIComponent(fullPath)` form.
 *
 * The result ends with the query string (`query` plus the read key when a
 * password is set), so pass extra params like `thumb=1` as `query` instead
 * of appending them.
 */
export const encodeFilePathForUrl = (filePath: string, query = '') => {
  const idx = Math.max(filePath.lastIndexOf('/'), filePath.lastIndexOf('\\'));
  let encoded = encodeURIComponent(filePath);
  if (idx !== -1) {
    // keep a root-only folder ("/" or "C:\") as a non-empty segment
    const folder = idx === 0 ? filePath[0] : filePath.slice(0, idx);
    encoded = `${encodeURIComponent(folder)}/${encodeURIComponent(filePath.slice(idx + 1))}`;
  }
  return withReadKey(query ? `${encoded}?${query}` : encoded);
};

export const pathJoin = (...parts: string[]) => {
  const sep = parts.length > 0 && parts[0].includes('\\') ? '\\' : '/';
  const leadingTrailing = sep === '\\' ? /^\\+|\\+$/g : /^\/+|\/+$/g;
  const trailing = sep === '\\' ? /\\+$/ : /\/+$/;
  return parts
    .map((part, index) => {
      if (index === 0) {
        return part.replace(trailing, '');
      } else {
        return part.replace(leadingTrailing, '');
      }
    })
    .filter(part => part.length > 0)
    .join(sep);
}