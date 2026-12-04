# Adaptive Weighting
#
# Opt-in per-image training weight based on how hard each image actually is.
# Reuses the noise-adjusted difficulty the live_learning_monitor already
# computes: images the model has already learned (easy) are turned down so
# they stop overcooking, hard-but-improving images get a proportional boost,
# and images that stay hard without ever improving (likely a bad caption)
# are throttled harder the longer they stay stuck — the idea of the closed
# upstream PR ostris/ai-toolkit#979, rebuilt on this fork's train_hooks event
# bus and shared noise normaliser instead of a core patch.
#
# Enabled per job with a `weighting:` block in the process config (see
# DEFAULTS in hooks.py); off by default. State and per-file timelines are
# stored in the weighting_* tables inside the job's loss_log.db so the Live
# Batch table and image profile cards can show the weight applied to each
# file.
from . import hooks

hooks.apply()

AI_TOOLKIT_EXTENSIONS = []
