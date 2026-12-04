import { NextRequest, NextResponse } from 'next/server';
import { spawn } from 'child_process';
import prisma from '@/server/prisma';
import path from 'path';
import fs from 'fs';
import { getTrainingFolder } from '@/server/settings';
import { TOOLKIT_ROOT } from '@/paths';
import { resolvePythonPath } from '../../../../../../cron/pythonPath';

// Spawning the backfill script needs a real interpreter: this route must not run
// on the edge runtime.
export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 1200;

// Serves insights/layer_history.json. Two things write it: the training_insights
// extension records norms live during training, and
// ui_scripts/compute_layer_history.py backfills a job that predates it (POST
// below, so a phone on the LAN can trigger it without anyone opening a shell).
// The file is megabytes (every tensor of every checkpoint), so the UI does not
// have to take all of it: ?list=1 returns just the tensor names, and
// ?tensor=<name> returns just that tensor's points.
async function readJson(file: string) {
  try {
    return JSON.parse(await fs.promises.readFile(file, 'utf-8'));
  } catch {
    return null;
  }
}

export async function GET(request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const trainingFolder = await getTrainingFolder();
  const insightsFolder = path.join(trainingFolder, job.name, 'insights');
  const historyPath = path.join(insightsFolder, 'layer_history.json');

  const data = await readJson(historyPath);
  if (!data) {
    return NextResponse.json({ error: 'Layer history not computed yet' }, { status: 404 });
  }

  const query = new URL(request.url).searchParams;

  // one tensor's series, for the chart. The name is only ever a key lookup into
  // the parsed JSON, never a path.
  const tensor = query.get('tensor');
  if (tensor) {
    return NextResponse.json({ tensor, points: data.history?.[tensor] ?? [] });
  }

  if (query.get('list')) {
    return NextResponse.json({ tensor_names: data.tensor_names ?? [] });
  }

  return NextResponse.json(data);
}

// One backfill per job at a time: the script rewrites the same file, so a second
// pass over the same checkpoints only duplicates the work and can land a half
// written file over the first one's result.
const backfilling = new Set<string>();

const SCRIPT_TIMEOUT_MS = 20 * 60 * 1000;

function runBackfill(script: string, jobFolder: string) {
  return new Promise<{ code: number | null; stdout: string; stderr: string; timedOut: boolean }>(resolve => {
    const child = spawn(resolvePythonPath(), ['-u', script, jobFolder], {
      cwd: TOOLKIT_ROOT,
      env: { ...process.env, PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8' },
      windowsHide: true,
    });

    let stdout = '';
    let stderr = '';
    let timedOut = false;
    // one line per checkpoint, and a long run would otherwise send megabytes of
    // progress text back to a browser that shows a spinner
    const tail = (s: string) => (s.length > 4000 ? s.slice(-4000) : s);

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill('SIGKILL');
    }, SCRIPT_TIMEOUT_MS);

    child.stdout.on('data', (chunk: Buffer) => (stdout += chunk.toString('utf-8')));
    child.stderr.on('data', (chunk: Buffer) => (stderr += chunk.toString('utf-8')));
    child.on('error', err => {
      clearTimeout(timer);
      resolve({ code: -1, stdout: tail(stdout), stderr: tail(stderr + '\n' + err.message), timedOut });
    });
    child.on('close', code => {
      clearTimeout(timer);
      resolve({ code, stdout: tail(stdout), stderr: tail(stderr), timedOut });
    });
  });
}

export async function POST(request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const trainingFolder = await getTrainingFolder();
  const jobFolder = path.join(trainingFolder, job.name);
  if (!fs.existsSync(jobFolder)) {
    return NextResponse.json({ error: `No checkpoint folder for ${job.name}` }, { status: 404 });
  }

  const script = path.join(TOOLKIT_ROOT, 'ui_scripts', 'compute_layer_history.py');
  if (!fs.existsSync(script)) {
    return NextResponse.json({ error: 'ui_scripts/compute_layer_history.py is missing' }, { status: 500 });
  }

  if (backfilling.has(jobID)) {
    return NextResponse.json({ ok: true, alreadyRunning: true });
  }

  backfilling.add(jobID);
  try {
    const { code, stdout, stderr, timedOut } = await runBackfill(script, jobFolder);
    const ok = code === 0 && !timedOut;
    return NextResponse.json(
      { ok, exitCode: code, timedOut, stdout, stderr },
      { status: ok ? 200 : timedOut ? 504 : 500 },
    );
  } finally {
    backfilling.delete(jobID);
  }
}
