"""
Per-image training report: <save_root>/insights/training_report.json.

Written by the extension itself (at every sample step and when training ends),
so dataset tools can read it straight from the job folder without the AI
Toolkit UI: MediaTagger's Dataset -> Import training report... takes this file
or the job folder. Same format as the UI's /api/jobs/<id>/dataset_report:

  {"source": "ai-toolkit", "job", "step", "generated_at",
   "files": [{"path", "difficulty", "bands", "times_trained", "flags", "notes"}]}

difficulty   mean noise-adjusted loss (1.0 = typical at the same noise level)
bands        the same per noise band, least noise (detail) first
flags        hard, hard-composition, hard-detail, weak-caption, memorised,
             duplicate, adapter-limited; only with enough samples to mean
             something (a single sample's loss is mostly noise)
"""
import json
import os
import sqlite3
import time
from typing import Dict, List

import numpy as np

MIN_SAMPLES = 3     # for "hard"
MIN_PER_SIDE = 2    # samples at low and at high noise, for the band flags


def _read(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def build_report(job_folder: str, job_name: str) -> dict:
    files: Dict[str, dict] = {}
    notes: Dict[str, List[str]] = {}
    counts: Dict[str, List[int]] = {}

    def get(p: str) -> dict:
        if p not in files:
            files[p] = {'path': p, 'difficulty': None, 'bands': [None] * 5, 'times_trained': 0, 'flags': [], 'notes': ''}
        return files[p]

    def note(p: str, text: str) -> None:
        notes.setdefault(p, []).append(text)

    step = 0
    db_path = os.path.join(job_folder, 'loss_log.db')
    if os.path.exists(db_path):
        con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, timeout=30)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(file_losses)")}
            if cols:
                rel = 'AVG(rel_loss)' if 'rel_loss' in cols else 'NULL'
                for path, n, d, last in con.execute(
                        f"SELECT file_path, COUNT(*), {rel}, MAX(step) FROM file_losses GROUP BY file_path"):
                    f = get(path)
                    f['times_trained'], f['difficulty'] = n, d
                    step = max(step, last)
                if 'rel_loss' in cols and 'timestep' in cols:
                    for path, b, v, n in con.execute(
                            "SELECT file_path, MIN(4, MAX(0, CAST(timestep * 5 / 1000 AS INTEGER))), AVG(rel_loss), COUNT(*) "
                            "FROM file_losses WHERE rel_loss IS NOT NULL AND timestep IS NOT NULL GROUP BY 1, 2"):
                        get(path)['bands'][b] = v
                        counts.setdefault(path, [0] * 5)[b] = n
        finally:
            con.close()

    for f in files.values():
        if f['difficulty'] is not None and f['difficulty'] > 1.3 and f['times_trained'] >= MIN_SAMPLES:
            f['flags'].append('hard')
            note(f['path'], f"{f['difficulty']:.2f}x as hard as a typical image at the same noise level.")
        n = counts.get(f['path'], [0] * 5)
        lo = [v for v in f['bands'][:2] if v is not None]
        hi = [v for v in f['bands'][3:] if v is not None]
        if lo and hi and n[0] + n[1] >= MIN_PER_SIDE and n[3] + n[4] >= MIN_PER_SIDE:
            lo, hi = float(np.mean(lo)), float(np.mean(hi))
            if hi > 1.25 and hi > lo + 0.15:
                f['flags'].append('hard-composition')
                note(f['path'], 'Hard mainly at high noise (composition): check that the caption describes this image.')
            elif lo > 1.25 and lo > hi + 0.15:
                f['flags'].append('hard-detail')
                note(f['path'], 'Hard mainly at low noise (fine detail): image quality, compression or resolution.')

    insights = os.path.join(job_folder, 'insights')
    memorized = _read(os.path.join(insights, 'memorized.json')) or {}
    for m in memorized.get('files', []):
        get(m['path'])['flags'].append('memorised')
        note(m['path'], f"Memorised: its loss is {m['vs_median'] * 100:.0f}% of the dataset median.")

    emb = _read(os.path.join(insights, 'embedding_map.json')) or {}
    dataset = emb.get('dataset', [])
    for i, j, sim in emb.get('duplicates', []):
        if i >= len(dataset) or j >= len(dataset):
            continue
        for p, other in ((dataset[i]['path'], dataset[j]['path']), (dataset[j]['path'], dataset[i]['path'])):
            if 'duplicate' not in get(p)['flags']:
                get(p)['flags'].append('duplicate')
            note(p, f"Near-duplicate of {os.path.basename(other)} ({sim:.3f}).")

    captions = _read(os.path.join(insights, 'caption_probe.json')) or {}
    for p, c in captions.get('files', {}).items():
        if c.get('n', 0) >= 2 and c.get('specificity') is not None and c['specificity'] < 0.005:
            get(p)['flags'].append('weak-caption')
            note(p, f"Its caption fits it barely better than another image's caption ({c['specificity'] * 100:.1f}%).")

    capacity = _read(os.path.join(insights, 'capacity.json')) or {}
    cap = [(p, c['captured']) for p, c in capacity.get('files', {}).items() if c.get('captured') is not None]
    if len(cap) >= 4:
        med = float(np.median([c for _, c in cap]))
        for p, c in cap:
            if c < 0.6 * med:
                get(p)['flags'].append('adapter-limited')
                note(p, f"The adapter can follow {c * 100:.0f}% of its gradient (median {med * 100:.0f}%).")

    for f in files.values():
        f['notes'] = ' '.join(notes.get(f['path'], []))
    return {
        'source': 'ai-toolkit',
        'job': job_name,
        'step': int(step),
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'files': sorted(files.values(), key=lambda f: -(f['difficulty'] or 0)),
    }


def write_report(job_folder: str, job_name: str) -> str:
    path = os.path.join(job_folder, 'insights', 'training_report.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    report = build_report(job_folder, job_name)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(report, f, indent=1)
    os.replace(tmp, path)
    return path
