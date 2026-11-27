import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import path from 'path';
import fs from 'fs';
import { getTrainingFolder } from '@/server/settings';

import sqlite3 from 'sqlite3';

export const runtime = 'nodejs';

function openDb(filename: string) {
  const db = new sqlite3.Database(filename);
  db.configure('busyTimeout', 30_000);
  return db;
}

function all<T = any>(db: sqlite3.Database, sql: string, params: any[] = []) {
  return new Promise<T[]>((resolve, reject) => {
    db.all(sql, params, (err, rows) => {
      if (err) reject(err);
      else resolve(rows as T[]);
    });
  });
}

function closeDb(db: sqlite3.Database) {
  return new Promise<void>((resolve, reject) => {
    db.close(err => (err ? reject(err) : resolve()));
  });
}

interface StepItemRow {
  file_path: string;
  loss: number | null;
  rel_loss: number | null;
  timestep: number | null;
  width: number | null;
  height: number | null;
}

// Read-only view over the per-step history the live_learning_monitor writer
// already records (file_losses) plus the metrics UILogger writes — no extra
// storage anywhere.
//
//   GET /api/jobs/:id/step_history            -> { min_step, max_step }
//   GET /api/jobs/:id/step_history?step=S     -> { step, wall_time, items, metrics }
export async function GET(request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const trainingFolder = await getTrainingFolder();
  const jobFolder = path.join(trainingFolder, job.name);
  const logPath = path.join(jobFolder, 'loss_log.db');

  try {
    await fs.promises.access(logPath);
  } catch {
    return NextResponse.json({ min_step: null, max_step: null });
  }

  const db = openDb(logPath);

  try {
    const tableExists = await all<{ name: string }>(
      db,
      `SELECT name FROM sqlite_master WHERE type='table' AND name='file_losses'`,
    );
    if (tableExists.length === 0) {
      return NextResponse.json({ min_step: null, max_step: null });
    }

    const rawStep = new URL(request.url).searchParams.get('step');
    if (rawStep === null) {
      const range = await all<{ min_step: number | null; max_step: number | null }>(
        db,
        `SELECT MIN(step) AS min_step, MAX(step) AS max_step FROM file_losses`,
      );
      return NextResponse.json({
        min_step: range[0]?.min_step ?? null,
        max_step: range[0]?.max_step ?? null,
      });
    }

    const step = parseInt(rawStep, 10);
    if (!Number.isFinite(step)) {
      return NextResponse.json({ error: 'Invalid step' }, { status: 400 });
    }

    const rows = await all<StepItemRow>(
      db,
      `SELECT file_path, loss, rel_loss, timestep, width, height FROM file_losses WHERE step = ?`,
      [step],
    );

    // each file's usual noise-adjusted difficulty up to (and including) this
    // step, so a past step reads the same way the live view does
    const difficultyByPath: Record<string, number> = {};
    if (rows.length > 0) {
      const paths = rows.map(r => r.file_path);
      const placeholders = paths.map(() => '?').join(',');
      const diffRows = await all<{ file_path: string; difficulty: number }>(
        db,
        `SELECT file_path, AVG(rel_loss) AS difficulty FROM file_losses
         WHERE rel_loss IS NOT NULL AND step <= ? AND file_path IN (${placeholders})
         GROUP BY file_path`,
        [step, ...paths],
      );
      for (const r of diffRows) difficultyByPath[r.file_path] = r.difficulty;
    }

    // the step's own wall time, and the most recent metrics logged at or
    // before it (metrics are logged every log_every steps, not necessarily
    // on this exact step)
    const stepRows = await all<{ wall_time: number }>(db, `SELECT wall_time FROM steps WHERE step = ?`, [step]);
    const metricRows = await all<{ key: string; value_real: number | null; value_text: string | null }>(
      db,
      `SELECT key, value_real, value_text FROM metrics
       WHERE step = (SELECT MAX(step) FROM metrics WHERE step <= ?)`,
      [step],
    );
    const metrics: Record<string, number | string> = {};
    for (const m of metricRows) {
      metrics[m.key] = m.value_real ?? m.value_text ?? '';
    }

    return NextResponse.json({
      step,
      wall_time: stepRows[0]?.wall_time ?? null,
      items: rows.map(r => ({
        path: r.file_path,
        loss: r.loss,
        rel_loss: r.rel_loss,
        timestep: r.timestep,
        train_width: r.width,
        train_height: r.height,
        difficulty: difficultyByPath[r.file_path] ?? null,
      })),
      metrics,
    });
  } catch (err) {
    console.error('step_history error:', err);
    return NextResponse.json({ error: 'Failed to read step history' }, { status: 500 });
  } finally {
    await closeDb(db);
  }
}
