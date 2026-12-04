"""
Is the adapter too small, or is the problem the data?

Two complementary views, both written to <save_root>/insights/capacity.json and
summarised as insights/capacity/* metrics:

Weight side (every `capacity_every` steps, every adapter module, cheap)
  The singular values of each module's update dW. LoRA: dW = up @ down, done
  through two QRs so only an r x r SVD is needed. LoKr: dW = kron(A, B), whose
  singular values are exactly the products of A's and B's, so two small SVDs.
    effective rank   exp(entropy of the normalised singular values)
                     (Roy & Vetterli), "how many directions are really in use"
    saturation       effective rank / the most the adapter can reach. Near 1 =
                     it uses all the room it has.

Gradient side (a probe every `probe_every` steps, a few rotating modules)
  Forward/backward tensor hooks on the wrapped layers record the full weight
  gradient the loss asks for, G = sum_t g_t x_t^T, from the normal training
  steps (no extra passes, tokens subsampled), over `probe_span` steps.
    captured         share of |G|^2 the adapter can follow from where it is now
                     (projection onto its tangent space). Low = the adapter's
                     shape cannot express what the data asks for -> capacity.
                     Also per training image (each micro-batch's gradient on
                     its own), in state['files']: an image the adapter cannot
                     follow while the rest are fine needs something the
                     adapter can't express, or conflicts with the rest.
    capture curve    share a structure 1, 2, 4, 8x as big would capture: the top
                     singular directions of G for LoRA (r, 2r, ...), the best
                     sum of k Kronecker products for LoKr (Van Loan-Pitsianis
                     rearrangement). A steep curve = a bigger adapter would help.
    gradient rank    effective rank of G: how many directions the data wants.
    captured_signal  the same, noise-corrected: from the cross terms between
                     different micro-batches only, where per-batch noise cancels.
                     Diffusion gradients are very noisy (random timestep and
                     noise per sample), so with a short probe the plain numbers
                     above mostly measure noise: it captures k/N of isotropic
                     noise, which looks like "far too small". signal_share says
                     how much of the summed gradient is shared signal; raise
                     probe_span when it is near 0.
    agreement        (|sum g_i|^2 - sum |g_i|^2) / ((n-1) sum |g_i|^2) over the
                     micro-batches of the probe: the mean pairwise cosine of
                     their gradients. Negative = samples pull against each other
                     (contradicting captions/images), not a capacity problem.
"""
import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

TOP_SV = 48


def _write_json(path: str, data) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _erank(sv: torch.Tensor) -> float:
    sv = sv[sv > 0]
    if sv.numel() == 0:
        return 0.0
    p = sv / sv.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def _orth(m: torch.Tensor, tol: float = 1e-6) -> Optional[torch.Tensor]:
    """Orthonormal basis of the column space of m, or None if m is ~0."""
    if m.numel() == 0 or float(m.norm()) == 0:
        return None
    q, r = torch.linalg.qr(m)
    d = r.diagonal().abs()
    keep = d > tol * d.max()
    return q[:, keep] if keep.any() else None


def _proj_residual(g: torch.Tensor, qu: Optional[torch.Tensor], qv: Optional[torch.Tensor]) -> torch.Tensor:
    """(I - Pu) g (I - Pv): the part of g a {dU V^T + U dV^T} update cannot reach."""
    r = g
    if qu is not None:
        r = r - qu @ (qu.T @ r)
    if qv is not None:
        r = r - (r @ qv) @ qv.T
    return r


class _Adapter:
    """Uniform view over a LoRA or LoKr module."""

    def __init__(self, name: str, module):
        self.name = name
        self.module = module
        self.kind = 'lokr' if (hasattr(module, 'lokr_w1') or hasattr(module, 'lokr_w1_a')) else 'lora'
        org = getattr(module, 'org_module', None)
        self.org = org[0] if isinstance(org, list) and org else None
        # gradient probe only on plain Linear layers
        self.linear = self.org is not None and isinstance(self.org, torch.nn.Linear) or bool(
            getattr(module, '_fast_linear', False)
        )
        if self.kind == 'lora':
            up = getattr(module, 'lora_up', None)
            self.valid = hasattr(module, 'lora_down') and isinstance(getattr(up, 'weight', None), torch.Tensor)
        else:
            self.valid = not getattr(module, 'cp', False)

    # -- factors ---------------------------------------------------------

    def lora_factors(self):
        m = self.module
        d = m.lora_down.weight.detach().float()
        u = m.lora_up.weight.detach().float()
        r = d.shape[0]
        return u.reshape(u.shape[0], r), d.reshape(r, -1)

    def lokr_factors(self):
        m = self.module
        a = m.lokr_w1 if m.use_w1 else m.lokr_w1_a @ m.lokr_w1_b
        b = m.lokr_w2 if m.use_w2 else m.lokr_w2_a @ m.lokr_w2_b
        a, b = a.detach().float(), b.detach().float()
        cap_a = min(a.shape) if m.use_w1 else m.lokr_w1_a.shape[1]
        cap_b = min(b.shape) if m.use_w2 else m.lokr_w2_a.shape[1]
        return a, b, cap_a, cap_b

    # -- weight spectrum ---------------------------------------------------

    @torch.no_grad()
    def spectrum(self) -> Optional[dict]:
        if not self.valid:
            return None
        if self.kind == 'lora':
            u, d = self.lora_factors()
            r = d.shape[0]
            ru = torch.linalg.qr(u)[1]
            rd = torch.linalg.qr(d.T)[1]
            sv = torch.linalg.svdvals(ru @ rd.T)
            cap = r
            er = _erank(sv)
            out = {'rank_cap': cap, 'erank': er, 'saturation': er / cap if cap else 0.0}
        else:
            a, b, cap_a, cap_b = self.lokr_factors()
            sa, sb = torch.linalg.svdvals(a), torch.linalg.svdvals(b)
            # kron spectrum = all products; its entropy rank is the product of the two
            er_a, er_b = _erank(sa), _erank(sb)
            sv = torch.sort(torch.outer(sa, sb).flatten(), descending=True).values
            cap = cap_a * cap_b
            er = er_a * er_b
            out = {
                'rank_cap': cap,
                'erank': er,
                'saturation': er / cap if cap else 0.0,
                'w1_saturation': er_a / cap_a if cap_a else 0.0,
                'w2_saturation': er_b / cap_b if cap_b else 0.0,
            }
        out['stable_rank'] = float((sv ** 2).sum() / sv[0] ** 2) if sv.numel() and sv[0] > 0 else 0.0
        top = sv[:TOP_SV]
        out['sv'] = (top / top[0]).tolist() if top.numel() and top[0] > 0 else []
        return out

    # -- gradient analysis -----------------------------------------------

    @torch.no_grad()
    def tangent(self, device):
        """Orthonormal bases of the adapter's tangent space at its current
        weights: dU V^T + U dV^T for LoRA (U = up, V = down^T); for LoKr the
        same form in the Van Loan-Pitsianis rearranged space, where
        R(kron(A, B)) = vec(A) vec(B)^T, so its tangent {dA (x) B + A (x) dB}
        becomes vec(dA) vec(B)^T + vec(A) vec(dB)^T. Exact for full factors, an
        upper bound when a factor is itself low rank."""
        if self.kind == 'lora':
            u, d = self.lora_factors()
            return _orth(u.to(device)), _orth(d.to(device).T)
        a, b, _, _ = self.lokr_factors()
        self._kron_shape = (a.shape[0], b.shape[0], a.shape[1], b.shape[1])
        return _orth(a.to(device).reshape(-1, 1)), _orth(b.to(device).reshape(-1, 1))

    def arrange(self, g: torch.Tensor) -> torch.Tensor:
        """The gradient in the space the tangent lives in (rearranged for LoKr)."""
        if self.kind == 'lora':
            return g
        ol, ok, im, in_ = self._kron_shape
        return g.reshape(ol, ok, im, in_).permute(0, 2, 1, 3).reshape(ol * im, ok * in_)

    @staticmethod
    def captured_with(g: torch.Tensor, tangent) -> Optional[float]:
        total = float((g ** 2).sum())
        if total <= 0:
            return None
        resid = _proj_residual(g, *tangent)
        return 1.0 - float((resid ** 2).sum()) / total

    @torch.no_grad()
    def analyse_gradient(self, g: torch.Tensor, tangent=None) -> Optional[dict]:
        if tangent is None:
            tangent = self.tangent(g.device)
        rg = self.arrange(g)
        captured = self.captured_with(rg, tangent)
        if captured is None:
            return None
        res = {'captured': captured}
        sv = torch.linalg.svdvals(rg)
        mult_units = self.lora_factors()[1].shape[0] if self.kind == 'lora' else 1
        energy = (sv ** 2) / (sv ** 2).sum()
        cum = torch.cumsum(energy, 0)
        curve = []
        for mult in (1, 2, 4, 8, 16):
            k = min(mult * mult_units, cum.numel())
            curve.append([mult, float(cum[k - 1])])
        res['capture_curve'] = curve
        res['grad_erank'] = _erank(sv)
        res['grad_erank_ratio'] = res['grad_erank'] / sv.numel()
        return res


class CapacityProbe:
    def __init__(
        self,
        network,
        insights_dir: str,
        capacity_every: int = 100,
        probe_every: int = 250,
        probe_span: int = 4,
        probe_modules: int = 8,
        max_tokens: int = 1024,
        allow_probe: bool = True,
    ):
        self.insights_dir = insights_dir
        self.path = os.path.join(insights_dir, 'capacity.json')
        os.makedirs(insights_dir, exist_ok=True)
        self.capacity_every = max(1, int(capacity_every))
        self.probe_every = max(1, int(probe_every))
        self.probe_span = max(1, int(probe_span))
        self.probe_modules = max(1, int(probe_modules))
        self.max_tokens = int(max_tokens)
        self.allow_probe = allow_probe

        loras = list(getattr(network, 'unet_loras', []) or []) + list(getattr(network, 'text_encoder_loras', []) or [])
        self.adapters = [_Adapter(getattr(m, 'lora_name', f'module_{i}'), m) for i, m in enumerate(loras)]
        self.adapters = [a for a in self.adapters if a.valid]
        self.kind = self.adapters[0].kind if self.adapters else None

        self._pending_units: list = []
        self._last_spectrum: Optional[int] = None
        self._last_probe: Optional[int] = None
        self._rotation = 0
        self._probe_left = 0
        self._handles = []
        # per probed module: summed gradient (CPU fp32), sum of squared norms, units
        self._acc: Dict[str, dict] = {}
        self._probed: List[_Adapter] = []
        # files of the micro-batch being trained right now (set by patches.py
        # from the per-sample loss hook), and per-file capture across probes
        self.current_files: List[str] = []
        self._unit_files: Dict[str, list] = {}
        self.files: Dict[str, dict] = {}
        self.state = {'kind': self.kind, 'modules': {}, 'probe': None, 'files': {}}
        self._restore()

    def _restore(self) -> None:
        """Keep per-file capture across restarts (spectra are recomputed anyway)."""
        try:
            with open(self.path) as f:
                old = json.load(f)
            self.files = old.get('files', {}) or {}
            self.state['files'] = self.files
        except Exception:
            pass

    # -- hooks -------------------------------------------------------------

    def _attach(self, step: int) -> None:
        linear = [a for a in self.adapters if a.linear and a.org is not None]
        if not linear:
            return
        k = min(self.probe_modules, len(linear))
        # evenly spread over depth, shifted each probe so every module gets its turn
        stride = len(linear) / k
        picks = sorted({int((i * stride + self._rotation) % len(linear)) for i in range(k)})
        self._rotation += 1
        self._probed = [linear[i] for i in picks]
        self._acc = {
            a.name: {'sum': None, 'psum': None, 'sq': 0.0, 'cap_sq': 0.0, 'n': 0, 'proj_failed': False}
            for a in self._probed
        }
        for a in self._probed:
            self._handles.append(a.org.register_forward_hook(self._make_hook(a.name)))
        self._probe_left = self.probe_span
        self._probe_start = step
        self._pending_units = []
        self._unit_files = {}

    def _make_hook(self, name: str):
        acc = self._acc[name]
        max_tokens = self.max_tokens
        adapter = next(a for a in self._probed if a.name == name)
        probe = self

        def fwd_hook(mod, inputs, output):
            if not torch.is_grad_enabled() or not isinstance(output, torch.Tensor) or not output.requires_grad:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor):
                return
            xf = x.detach().reshape(-1, x.shape[-1])
            idx = None
            if xf.shape[0] > max_tokens:
                idx = torch.randperm(xf.shape[0], device=xf.device)[:max_tokens]
                xf = xf[idx]
            xs = xf.float()
            # the forward and its backward belong to the same micro-batch;
            # the loss hook that names its files runs between the two
            unit = {'files': None}
            probe._pending_units.append(unit)

            def grad_hook(g):
                with torch.no_grad():
                    gf = g.detach().reshape(-1, g.shape[-1])
                    if idx is not None:
                        gf = gf[idx]
                    dw = gf.float().T @ xs
                    sq = float((dw ** 2).sum())
                    acc['sq'] += sq
                    acc['n'] += 1
                    files = unit['files'] or list(probe.current_files)
                    try:
                        # project onto the adapter's reachable directions *now*: over a
                        # long probe the adapter moves and a start-of-probe tangent goes
                        # stale (most of all for LoKr's rank-1 Kronecker tangent)
                        tangent = adapter.tangent(dw.device)
                        rd = adapter.arrange(dw)
                        proj = rd - _proj_residual(rd, *tangent)
                        cap_sq = float((proj ** 2).sum())
                        acc['cap_sq'] += cap_sq
                        proj = proj.to('cpu')
                        acc['psum'] = proj if acc['psum'] is None else acc['psum'].add_(proj)
                        if sq > 0 and files:
                            for f in files:
                                probe._unit_files.setdefault(f, []).append(cap_sq / sq)
                    except Exception:
                        acc['proj_failed'] = True
                    dw = dw.to('cpu', non_blocking=False)
                    acc['sum'] = dw if acc['sum'] is None else acc['sum'].add_(dw)

            output.register_hook(grad_hook)

        return fwd_hook

    def _detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        self._pending_units = []

    def note_files(self, paths: List[str]) -> None:
        """Called from the per-sample loss hook: the files of the micro-batch
        whose backward is about to run."""
        self.current_files = list(paths)
        for unit in self._pending_units:
            if unit['files'] is None:
                unit['files'] = list(paths)
        self._pending_units = []

    # -- step entry points -----------------------------------------------

    def before_step(self, step: int, will_update: bool) -> None:
        if not self.allow_probe or self._handles or not will_update:
            return
        if self._last_probe is None or step - self._last_probe >= self.probe_every:
            self._last_probe = step
            self._attach(step)

    def after_step(self, step: int, will_update: bool, device) -> dict:
        logs = {}
        if self._handles and will_update:
            self._probe_left -= 1
            if self._probe_left <= 0:
                self._detach()
                logs.update(self._finish_probe(step, device))
        if self._last_spectrum is None or step - self._last_spectrum >= self.capacity_every:
            self._last_spectrum = step
            logs.update(self._spectra(step))
        if logs:
            self.state['updated_at'] = time.time()
            _write_json(self.path, self.state)
        return logs

    # -- analysis ----------------------------------------------------------

    def _spectra(self, step: int) -> dict:
        mods = {}
        for a in self.adapters:
            try:
                s = a.spectrum()
            except Exception:
                s = None
            if s is not None:
                mods[a.name] = s
        if not mods:
            return {}
        # keep the latest probe numbers next to each module's spectrum
        for name, m in mods.items():
            prev = self.state['modules'].get(name, {})
            for k in ('captured', 'capture_curve', 'grad_erank', 'grad_erank_ratio', 'agreement', 'probe_step'):
                if k in prev:
                    m[k] = prev[k]
        self.state['modules'] = mods
        self.state['spectrum_step'] = step
        sat = np.array([m['saturation'] for m in mods.values()])
        logs = {
            'insights/capacity/saturation_median': float(np.median(sat)),
            'insights/capacity/saturation_p90': float(np.percentile(sat, 90)),
            'insights/capacity/saturated_fraction': float((sat > 0.9).mean()),
        }
        w2 = [m['w2_saturation'] for m in mods.values() if 'w2_saturation' in m]
        if w2:
            logs['insights/capacity/w2_saturation_median'] = float(np.median(w2))
        return logs

    def _finish_probe(self, step: int, device) -> dict:
        results = []
        for a in self._probed:
            acc = self._acc.get(a.name)
            if not acc or acc['sum'] is None or acc['n'] == 0:
                continue
            try:
                g = acc['sum'].to(device)
                r = a.analyse_gradient(g)
                del g
            except Exception as e:
                print(f"[training_insights] capacity probe failed on {a.name}: {e}")
                continue
            if r is None:
                continue
            n, sq = acc['n'], acc['sq']
            if n > 1 and sq > 0:
                total = float((acc['sum'] ** 2).sum())
                r['agreement'] = (total - sq) / ((n - 1) * sq)
                # Noise-corrected capture. |sum g_i|^2 = sum |g_i|^2 + sum_{i!=j} <g_i, g_j>:
                # the self terms carry all of the (per-micro-batch) noise, the cross
                # terms only what the micro-batches share, i.e. the signal. Same
                # split for the part inside the adapter's tangent space. Only
                # meaningful when there is a clear shared signal.
                # Each unit is projected with the tangent of its own moment, so
                # the captured cross terms are |sum P_i g_i|^2 - sum |P_i g_i|^2.
                cross = total - sq
                r['signal_share'] = cross / total if total > 0 else 0.0
                if acc['psum'] is not None and not acc['proj_failed'] and r['agreement'] > 0.01 and cross > 0:
                    cross_cap = float((acc['psum'] ** 2).sum()) - acc['cap_sq']
                    r['captured_signal'] = float(min(1.0, max(0.0, cross_cap / cross)))
            r['probe_step'] = step
            r['units'] = n
            results.append((a.name, r))
            self.state['modules'].setdefault(a.name, {}).update(r)
        # per file: running mean of how much of its gradient the adapter can follow
        for path, values in self._unit_files.items():
            f = self.files.setdefault(path, {'captured': None, 'n': 0, 'probes': 0})
            v = float(np.mean(values))
            f['captured'] = v if f['captured'] is None else f['captured'] + 0.5 * (v - f['captured'])
            f['n'] += len(values)
            f['probes'] += 1
            f['step'] = step
        self.state['files'] = self.files
        self._unit_files = {}
        self._acc = {}
        self._probed = []
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not results:
            return {}
        captured = [r['captured'] for _, r in results]
        curves = np.array([[c[1] for c in r['capture_curve']] for _, r in results])
        self.state['probe'] = {
            'step': step,
            'start_step': self._probe_start,
            'modules': [name for name, _ in results],
            'capture_curve': [[m, float(v)] for m, v in zip((1, 2, 4, 8, 16), np.median(curves, axis=0))],
        }
        logs = {
            'insights/capacity/grad_captured': float(np.median(captured)),
            'insights/capacity/grad_erank_ratio': float(np.median([r['grad_erank_ratio'] for _, r in results])),
            # what 4x the structure would capture beyond the current size, as a
            # multiple: an absolute difference reads as "small" exactly when the
            # adapter is hopelessly small (4% -> 15% is +11 points, but 3.8x)
            'insights/capacity/headroom_4x': float(np.median(curves[:, 2] / np.maximum(curves[:, 0], 1e-3))),
            'insights/capacity/capture_1x': float(np.median(curves[:, 0])),
        }
        agree = [r['agreement'] for _, r in results if 'agreement' in r]
        if agree:
            logs['insights/capacity/sample_agreement'] = float(np.median(agree))
        share = [r['signal_share'] for _, r in results if 'signal_share' in r]
        if share:
            # how much of the summed probe gradient is shared signal rather than
            # per-batch noise; near 0 = the capture numbers above mostly measure noise
            logs['insights/capacity/signal_share'] = float(np.median(share))
        signal = [r['captured_signal'] for _, r in results if 'captured_signal' in r]
        if len(signal) >= max(1, len(results) // 2):
            logs['insights/capacity/grad_captured_signal'] = float(np.median(signal))
        return logs
