import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { isMac } from '@/helpers/basic';

export async function GET(request: NextRequest, { params }: { params: { queueID: string } }) {
  const { queueID } = await params;
  const effectiveQueueID = isMac() ? 'mps' : queueID;

  const queue = await prisma.queue.findUnique({
    where: { gpu_ids: effectiveQueueID },
  });

  if (!queue) {
    // create it if it doesn't exist
    const newQueue = await prisma.queue.create({
      data: { gpu_ids: effectiveQueueID, is_running: true },
    });
    return NextResponse.json(newQueue);
  }

  await prisma.queue.update({
    where: { id: queue.id },
    data: { is_running: true },
  });

  return NextResponse.json(queue);
}
