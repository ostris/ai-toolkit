import { NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import { getDatasetsRoot } from '@/server/settings';

export async function GET() {
  try {
    let datasetsPath = await getDatasetsRoot();

    // if folder doesnt exist, create it
    try {
      await fs.promises.access(datasetsPath);
    } catch {
      await fs.promises.mkdir(datasetsPath);
    }

    // find all the folders in the datasets folder
    const entries = (await fs.promises.readdir(datasetsPath, { withFileTypes: true })).filter(
      dirent => !dirent.name.startsWith('.'),
    );
    const isDir = await Promise.all(
      entries.map(async dirent => {
        if (dirent.isDirectory()) return true;
        // follow symlinks; broken links are skipped
        if (!dirent.isSymbolicLink()) return false;
        const stat = await fs.promises.stat(path.join(datasetsPath, dirent.name)).catch(() => null);
        return !!stat?.isDirectory();
      }),
    );
    let folders = entries.filter((_, i) => isDir[i]).map(dirent => dirent.name);

    return NextResponse.json(folders);
  } catch (error) {
    return NextResponse.json({ error: 'Failed to fetch datasets' }, { status: 500 });
  }
}
