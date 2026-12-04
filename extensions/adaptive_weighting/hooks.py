"""
Adaptive per-image training weights, built on the toolkit/train_hooks.py
event bus (no monkey-patching).

Subscribed events:
  per_sample_loss -> fold each sample's noise-adjusted loss (rel_loss, the
                     same difficulty number the Live Batch table shows) into
                     the current window's stats for that file
  step_end        -> once per window (default: min_samples passes over the
                     dataset), classify every file and write an adaptive
                     multiplier into its live FileItemDTO.loss_multiplier,
                     which the data loader re-reads on every collate

Classification per file, from the window's mean rel_loss and whether that
mean improved vs the previous window (each policy escalates with how many
consecutive windows the file has spent in that state when its proportional
(or, for stuck, cumulative) toggle is on; off = flat multiplier):
  easy     mean <= easy_threshold  -> proportional to how easy, escalating
           toward min_weight the longer it stays easy
  boost    mean >= hard_threshold and improving -> proportional to how hard,
           escalating toward max_boost the longer it keeps improving
  stuck    mean >= hard_threshold and not improving for stuck_windows in a
           row -> escalating throttle (stuck_weight ** n), the PR #979 idea:
           a hard image that never improves is almost certainly mislabelled
  healthy  everything else, and anything still warming up -> 1.0

The multiplier is applied on top of the dataset's own loss_multiplier, and
regularisation images are left alone (they have reg_weight). State and the
per-file change timeline persist in the weighting_* tables inside the job's
loss_log.db; when the db has per-file loss rows but no weighting state yet,
the first window is seeded from that history so enabling the feature on a job
that has been training takes effect on its first resumed step instead of a
full window later.
"""
import os

from toolkit import train_hooks
from toolkit.print import print_acc
from toolkit.util.noise_normalizer import get_normalizer
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer

DEFAULTS = {
    'enabled': False,
    # policy toggles
    'easy': True,        # turn down images the model has already learned
    'boost': True,       # proportionally boost hard-but-improving images
    'stuck': True,       # throttle hard images that never improve
    # weights
    'easy_weight': 0.5,  # floor multiplier for a fully-learned image
    'max_boost': 1.5,    # ceiling for the hard-but-improving boost
    'boost_gain': 0.5,   # multiplier added per unit of difficulty above 1.0
    'stuck_weight': 0.6,  # throttle factor per consecutive stuck window
    'min_weight': 0.1,   # never go below this
    # ramp shapes: True scales with degree/duration (and, for easy/boost,
    # escalates the longer the file stays in that state), False = flat
    'easy_proportional': True,   # scale with how easy, escalating
    'boost_proportional': True,  # scale with how hard, escalating
    'stuck_cumulative': True,    # escalate the throttle each stuck window
    # classification thresholds (window mean of noise-adjusted loss)
    'easy_threshold': 0.6,   # at or below this the image is considered learned
    'hard_threshold': 1.2,   # at or above this the image is considered hard
    'improve_eps': 0.05,     # relative drop in the mean to count as improving
    'stuck_windows': 2,      # windows without improvement before throttling
    'min_samples': 8,        # samples in the window before we classify
    'window': None,          # re-evaluation every N window_units; default: min_samples epochs
    'window_unit': 'epochs',  # 'epochs' (dataset passes) or 'steps' (training steps)
}


def _train_attr(trainer, name, default):
    tc = getattr(trainer, 'train_config', None)
    try:
        v = tc[name]
    except Exception:
        v = getattr(tc, name, default)
    return default if v is None else v


class _Weighting:
    def __init__(self, trainer):
        conf = dict(DEFAULTS)
        conf.update(trainer.get_conf('weighting', {}) or {})
        self.conf = conf
        self.enabled = bool(conf['enabled'])
        # persistence lives in the loss_log.db written by live_learning_monitor
        self.db_path = getattr(trainer.logger, 'log_file', None)
        self._db = None
        self._trainer = trainer
        self.norm = get_normalizer(trainer.logger)
        # the live_learning_monitor writer updates the shared normaliser when
        # installed; only update it ourselves if it is not around
        self._owns_update = not train_hooks.has_listener('live_learning_monitor.file_loss')
        self.window = None          # resolved on the first step
        self._points = {}           # file path -> [rel_loss, ...] this window
        self._state = {}            # file path -> persisted classification
        self._next_eval = None
        self._loaded = False

    # -- persistence (weighting_* tables inside loss_log.db) -------------------
    def _ensure_db(self) -> bool:
        if self._db is not None:
            return True
        if not self.db_path or not os.path.exists(self.db_path):
            return False
        try:
            import sqlite3
            con = sqlite3.connect(self.db_path, timeout=15)
            con.execute('PRAGMA busy_timeout=15000')
            con.execute(
                'CREATE TABLE IF NOT EXISTS weighting_state ('
                'file_path TEXT PRIMARY KEY, category TEXT, multiplier REAL,'
                ' stuck INTEGER, easy_streak INTEGER, boost_streak INTEGER,'
                ' last_mean REAL, updated_step INTEGER)')
            con.execute(
                'CREATE TABLE IF NOT EXISTS weighting_history ('
                'file_path TEXT, step INTEGER, category TEXT, mult REAL)')
            con.execute(
                'CREATE TABLE IF NOT EXISTS weighting_meta ('
                'key TEXT PRIMARY KEY, value TEXT)')
            self._db = con
        except Exception as e:
            print_acc(f"[adaptive_weighting] could not open {self.db_path}: {e}")
            return False
        if not self._loaded:
            self._loaded = self._load()
        return True

    def _load(self) -> bool:
        try:
            rows = self._db.execute(
                'SELECT file_path, category, multiplier, stuck, easy_streak,'
                ' boost_streak, last_mean FROM weighting_state').fetchall()
            for p, cat, mult, stuck, es, bs, lm in rows:
                st = {'category': cat, 'multiplier': mult, 'stuck': stuck,
                      'easy_streak': es, 'boost_streak': bs}
                if lm is not None:
                    st['last_mean'] = lm
                self._state[p] = st
            return bool(rows)
        except Exception as e:
            print_acc(f"[adaptive_weighting] could not read weighting tables: {e}")
        return False

    def _save(self, step, hist_rows):
        if not self._ensure_db():
            return
        try:
            with self._db:
                self._db.executemany(
                    'INSERT INTO weighting_state VALUES (?,?,?,?,?,?,?,?)'
                    ' ON CONFLICT(file_path) DO UPDATE SET'
                    ' category=excluded.category, multiplier=excluded.multiplier,'
                    ' stuck=excluded.stuck, easy_streak=excluded.easy_streak,'
                    ' boost_streak=excluded.boost_streak,'
                    ' last_mean=excluded.last_mean, updated_step=excluded.updated_step',
                    [(p, s.get('category'), float(s.get('multiplier', 1.0)),
                      int(s.get('stuck', 0)), int(s.get('easy_streak', 0)),
                      int(s.get('boost_streak', 0)), s.get('last_mean'), step)
                     for p, s in self._state.items()])
                if hist_rows:
                    self._db.executemany(
                        'INSERT INTO weighting_history VALUES (?,?,?,?)', hist_rows)
                self._db.execute(
                    "INSERT OR REPLACE INTO weighting_meta VALUES ('window', ?)",
                    (str(self.window),))
                self._db.execute(
                    "INSERT OR REPLACE INTO weighting_meta VALUES ('updated_step', ?)",
                    (str(step),))
        except Exception as e:
            print_acc(f"[adaptive_weighting] could not write weighting tables: {e}")

    # -- data collection -------------------------------------------------------
    def record(self, batch, per_sample_loss, timesteps):
        try:
            values = per_sample_loss.detach().float().cpu().tolist()
        except Exception:
            return
        ts = [None] * len(values)
        if timesteps is not None and timesteps.numel() == len(values):
            ts = timesteps.detach().float().cpu().flatten().tolist()
        for item, value, t in zip(batch.file_items, values, ts):
            if getattr(item, 'is_reg', False):
                continue
            if self._owns_update:
                rel = self.norm.update(value, t)
            else:
                rel = self.norm.relative(value, t)
            if rel is not None:
                self._points.setdefault(item.path, []).append(rel)

    # -- classification --------------------------------------------------------
    def _classify(self, path):
        c = self.conf
        pts = self._points.get(path)
        prev = self._state.get(path) or {}
        # consecutive windows spent in each state; every policy can escalate
        # with its own streak when its proportional/cumulative toggle is on
        streaks = {'stuck': int(prev.get('stuck', 0)),
                   'easy': int(prev.get('easy_streak', 0)),
                   'boost': int(prev.get('boost_streak', 0))}
        prev_mean = prev.get('last_mean')
        if not pts or len(pts) < c['min_samples']:
            # not enough evidence this window: keep the previous weight
            return prev.get('category', 'warming'), prev.get('multiplier', 1.0), None, streaks
        mean = sum(pts) / len(pts)
        improving = prev_mean is not None and mean < prev_mean * (1.0 - c['improve_eps'])
        if mean <= c['easy_threshold']:
            streaks['easy'] += 1
            streaks['stuck'] = streaks['boost'] = 0
            if not c['easy']:
                mult = 1.0
            elif c['easy_proportional']:
                # proportional to how easy (fully learned at half the
                # threshold, back to 1.0 at the threshold itself), escalating
                # toward min_weight the longer it stays easy
                thr = max(1e-6, c['easy_threshold'])
                t = min(1.0, max(0.0, (mean - thr / 2.0) / (thr / 2.0)))
                ramp = c['easy_weight'] + (1.0 - c['easy_weight']) * t
                mult = max(c['min_weight'], ramp ** streaks['easy'])
            else:
                mult = c['easy_weight']
            cat = 'easy' if c['easy'] else 'healthy'
        elif mean >= c['hard_threshold']:
            if improving:
                streaks['boost'] += 1
                streaks['stuck'] = streaks['easy'] = 0
                if not c['boost']:
                    mult = 1.0
                elif c['boost_proportional']:
                    # proportional to how hard, escalating toward max_boost
                    # the longer it keeps improving
                    base = min(c['max_boost'], 1.0 + c['boost_gain'] * (mean - 1.0))
                    mult = min(c['max_boost'], base ** streaks['boost'])
                else:
                    mult = c['max_boost']
                cat = 'boost' if c['boost'] else 'healthy'
            else:
                streaks['stuck'] += 1
                streaks['easy'] = streaks['boost'] = 0
                if c['stuck'] and streaks['stuck'] >= c['stuck_windows']:
                    # cumulative or flat throttle once stuck
                    steps = streaks['stuck'] - c['stuck_windows'] + 1 if c['stuck_cumulative'] else 1
                    mult = max(c['min_weight'], c['stuck_weight'] ** steps)
                    cat = 'stuck'
                else:
                    mult, cat = 1.0, 'hard'
        else:
            mult, cat = 1.0, 'healthy'
            streaks = {'stuck': 0, 'easy': 0, 'boost': 0}
        return cat, float(mult), mean, streaks

    # -- window evaluation -------------------------------------------------------
    def _seed_from_history(self, trainer) -> bool:
        """Pre-fill window stats from the live_learning_monitor's file_losses
        table so a job that has been training before can classify from its
        first resumed step instead of waiting a full window. The last two
        windows of history become the current means and the previous means
        (improvement/stuck detection works right away). rel values come from
        the previous run's normaliser — close enough to bootstrap from."""
        db_path = getattr(trainer.logger, 'log_file', None)
        if not db_path or not os.path.exists(db_path):
            return False
        try:
            import sqlite3
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                row = con.execute("SELECT MAX(step) FROM file_losses").fetchone()
                hi = row[0] if row and row[0] is not None else None
                if not hi:
                    return False
                w = self.window
                rows = con.execute(
                    "SELECT file_path, step, rel_loss FROM file_losses "
                    "WHERE rel_loss IS NOT NULL AND step > ? ORDER BY step ASC",
                    (max(0, hi - 2 * w),),
                ).fetchall()
            finally:
                con.close()
        except Exception as e:
            print_acc(f"[adaptive_weighting] could not seed from loss history: {e}")
            return False
        cur_lo = hi - w
        prev = {}
        seeded = False
        for path, step, rel in rows:
            if step <= cur_lo:
                prev.setdefault(path, []).append(rel)
            else:
                self._points.setdefault(path, []).append(rel)
        ms = self.conf['min_samples']
        for path, vals in list(self._points.items()):
            if len(vals) >= ms:
                self._points[path] = vals[-50:]
                pv = prev.get(path) or []
                if len(pv) >= ms:
                    self._state.setdefault(path, {})['last_mean'] = sum(pv) / len(pv)
                seeded = True
        return seeded

    def _resolve_window(self, trainer) -> int:
        w = self.conf['window']
        unit = self.conf.get('window_unit', 'epochs')
        # multiple resolutions duplicate each file across internal datasets —
        # count unique paths so an "epoch" means seeing each image once
        n = len({i.path for i in self._dataset_items(trainer)
                 if not getattr(i, 'is_reg', False)})
        grad_accum = max(1, int(_train_attr(trainer, 'gradient_accumulation', 1)))
        steps_per_epoch = max(1, round(n / grad_accum))
        if w:
            if unit == 'steps':
                return max(1, int(w))
            return max(1, round(steps_per_epoch * float(w)))
        # auto: min_samples epochs — one epoch only shows each image once, so
        # a shorter window could never gather min_samples per file to judge
        return min(5000, max(20, steps_per_epoch * max(1, int(self.conf['min_samples']))))

    @staticmethod
    def _dataset_items(trainer) -> list:
        items = []
        if trainer.data_loader is None:
            return items
        for ds in getattr(trainer.data_loader.dataset, 'datasets', [trainer.data_loader.dataset]):
            items.extend(i for i in getattr(ds, 'file_list', []) if isinstance(getattr(i, 'path', None), str))
        return items

    def _apply(self, trainer):
        """Push every known multiplier onto the live dataset file items."""
        for item in self._dataset_items(trainer):
            if getattr(item, 'is_reg', False):
                continue
            st = self._state.get(item.path)
            mult = st.get('multiplier', 1.0) if st else 1.0
            base = getattr(getattr(item, 'dataset_config', None), 'loss_multiplier', 1.0) or 1.0
            item.loss_multiplier = base * float(mult)

    def step(self, trainer):
        self._ensure_db()
        step = trainer.step_num
        if self._next_eval is None:
            self.window = self._resolve_window(trainer)
            if self._loaded and self._state:
                # resume: restore the weights from the previous run right away
                self._apply(trainer)
                self._next_eval = step + self.window
                print_acc(f"[adaptive_weighting] resumed {len(self._state)} file weights "
                          f"(window={self.window} steps)")
            elif self._seed_from_history(trainer):
                # a job trained before this feature existed: classify from its
                # recorded loss history on the next step instead of waiting a
                # full window for enough fresh samples
                self._next_eval = step
                print_acc(f"[adaptive_weighting] seeded stats from loss history "
                          f"(window={self.window} steps)")
            else:
                self._next_eval = step + self.window
            return
        if step < self._next_eval:
            return

        counts = {}
        hist_rows = []
        seen = set()
        for item in self._dataset_items(trainer):
            if getattr(item, 'is_reg', False) or item.path in seen:
                continue  # resolutions duplicate each file
            seen.add(item.path)
            cat, mult, mean, streaks = self._classify(item.path)
            counts[cat] = counts.get(cat, 0) + 1
            st = self._state.setdefault(item.path, {})
            prev_cat = st.get('category')
            prev_m3 = round(st['multiplier'], 3) if 'multiplier' in st else None
            st['category'], st['multiplier'] = cat, mult
            st['stuck'], st['easy_streak'], st['boost_streak'] = (
                streaks['stuck'], streaks['easy'], streaks['boost'])
            if mean is not None:
                st['last_mean'] = mean
            # timeline for the image profile card: appended only when the
            # category or (rounded) strength actually changed, so it stays tiny
            m3 = round(mult, 3)
            if prev_cat is None or prev_cat != cat or prev_m3 != m3:
                hist_rows.append((item.path, step, cat, m3))
        # push multipliers onto every copy (each resolution gets its own item)
        self._apply(trainer)
        self._save(step, hist_rows)
        self._points = {}
        self._next_eval = step + self.window

        try:
            n = sum(counts.values())
            mean_mult = (sum(s.get('multiplier', 1.0) for s in self._state.values()) / max(1, len(self._state)))
            trainer.logger.log({
                'weighting/easy': counts.get('easy', 0),
                'weighting/boost': counts.get('boost', 0),
                'weighting/stuck': counts.get('stuck', 0),
                'weighting/mean_multiplier': mean_mult,
            })
            summary = ' '.join(f"{k}={v}" for k, v in sorted(counts.items()))
            print_acc(f"[adaptive_weighting] step {step}: {summary} ({n} files, window={self.window})")
        except Exception as e:
            print_acc(f"[adaptive_weighting] logging failed: {e}")


def _get(trainer):
    if not isinstance(trainer, SDTrainer):
        return None
    if not trainer.accelerator.is_main_process:
        return None
    w = getattr(trainer, '_adaptive_weighting', None)
    if w is None:
        w = _Weighting(trainer)
        trainer._adaptive_weighting = w
    return w if w.enabled else None


def _on_per_sample_loss(trainer, batch, per_sample_loss, timesteps):
    w = _get(trainer)
    if w is None:
        return
    w.record(batch, per_sample_loss, timesteps)


def _on_step_end(trainer, batch_list, loss_dict):
    w = _get(trainer)
    if w is None:
        return
    try:
        w.step(trainer)
    except Exception as e:
        print_acc(f"[adaptive_weighting] window evaluation failed: {e}")


def apply():
    train_hooks.subscribe('per_sample_loss', _on_per_sample_loss,
                          name='adaptive_weighting.record')
    train_hooks.subscribe('step_end', _on_step_end,
                          name='adaptive_weighting.evaluate')
