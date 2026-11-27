"""
A tiny observer registry so optional extensions (extensions/*) can watch
training without monkey-patching core methods.

Core code calls emit() at a handful of stable points; extensions call
subscribe() at import time. Listeners run in (priority, subscription)
order - lower priority runs first. A listener that returns True cancels
the event for all later listeners (used to hide probe-only losses).
Listener exceptions are caught and printed once, so a broken extension
can never take down training.

Events (trainer/process is always the first arg):
  batch_start(trainer, batch_list)
      - right before hook_train_loop for a training step
  step_end(trainer, batch_list, loss_dict)
      - right after hook_train_loop returns (skipped if the step raised)
  per_sample_loss(trainer, batch, per_sample_loss, timesteps)
      - per-sample loss tensor (one value per batch.file_items entry, in
        order) before it is reduced to a scalar; timesteps may be None
  after_primary_pred(trainer, pred, noisy_latents=, timesteps=,
                     conditional_embeds=, unconditional_embeds=, batch=,
                     extra_kwargs=)
      - after the primary (training) predict_noise, grad-enabled only
  loss_calculated(trainer, loss, call_kwargs)
      - after calculate_loss returns; call_kwargs holds the *original*
        call arguments (the locals get rebound inside calculate_loss)
  sample_end(trainer, step)
      - after BaseSDTrainProcess.sample finished
  log_commit(logger, step) / log_finish(logger)
      - a UILogger committed a step / is finishing
"""
from typing import Callable, Dict, List, Optional, Tuple

from toolkit.print import print_acc

# event -> list of (priority, order, name, fn)
_listeners: Dict[str, List[Tuple[int, int, Optional[str], Callable]]] = {}
_order = 0
_warned = set()


def subscribe(event: str, fn: Callable, priority: int = 0, name: Optional[str] = None):
    """Register `fn` for `event`. `name` makes the subscription findable via
    has_listener() and keeps re-registration idempotent."""
    global _order
    listeners = _listeners.setdefault(event, [])
    for _, _, existing_name, existing_fn in listeners:
        if (name is not None and existing_name == name) or existing_fn is fn:
            return
    listeners.append((priority, _order, name, fn))
    _order += 1
    listeners.sort(key=lambda t: (t[0], t[1]))


def unsubscribe(event: str, fn_or_name):
    listeners = _listeners.get(event)
    if not listeners:
        return
    _listeners[event] = [t for t in listeners if t[2] != fn_or_name and t[3] is not fn_or_name]


def has_listeners(event: str) -> bool:
    """Cheap check so core can skip preparing event data (e.g. GPU syncs)
    when nothing is watching."""
    return bool(_listeners.get(event))


def has_listener(name: str) -> bool:
    return any(
        listener_name == name
        for listeners in _listeners.values()
        for _, _, listener_name, _ in listeners
    )


def emit(event: str, *args, **kwargs) -> bool:
    """Call every listener for `event`. Returns True if the event was
    cancelled by a listener returning True."""
    for _, _, _, fn in list(_listeners.get(event, ())):
        try:
            if fn(*args, **kwargs):
                return True
        except Exception as e:
            key = (event, getattr(fn, '__qualname__', repr(fn)))
            if key not in _warned:
                _warned.add(key)
                print_acc(f"[train_hooks] listener for '{event}' failed (further errors hidden): {e}")
    return False
