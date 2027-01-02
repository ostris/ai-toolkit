import { NextResponse } from 'next/server';
import path from 'path';
import prisma from '@/server/prisma';
import { getTrainingFolder } from '@/server/settings';
import { getFolderSizes } from '@/server/folderSizes';

export const dynamic = 'force-dynamic';

// { sizes: { [jobID]: bytes | null } }, null = no folder, missing id = still scanning
export async function GET() {
  try {
    const trainingFolder = await getTrainingFolder();
    const jobs = await prisma.job.findMany({ select: { id: true, name: true, status: true } });
    const folders = jobs.map(job => ({
      id: job.id,
      folder: path.join(trainingFolder, job.name),
      active: ['running', 'stopping'].includes(job.status),
    }));
    const folderSizes = await getFolderSizes(folders);

    const sizes: Record<string, number | null> = {};
    for (const { id, folder } of folders) {
      const size = folderSizes.get(folder);
      if (size !== undefined) sizes[id] = size;
    }
    return NextResponse.json({ sizes });
  } catch (error) {
    console.error(error);
    return NextResponse.json({ error: 'Failed to fetch job sizes' }, { status: 500 });
  }
}
