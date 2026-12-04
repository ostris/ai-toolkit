# Live Learning Monitor
#
# Backs the "Live Batch" UI tab: a live view of the image currently being
# trained on, a per-file loss trend/score table, and a thumbnail strip under
# the Loss Graph that syncs to hovering it. See hooks.py for what this
# actually does — it subscribes to the event bus in toolkit/train_hooks.py,
# so it affects every trainer type (SDTrainer / UITrainer / DiffusionTrainer
# all run the same BaseSDTrainProcess loop) without any core subclassing or
# UI changes.
#
# This extension does not register a process/uid — get_all_extensions() just
# needs to import this package (which pkgutil.iter_modules already causes to
# happen for anything under extensions/), and that import is enough to run
# the subscriptions below before any training starts.
from . import hooks

hooks.apply()

AI_TOOLKIT_EXTENSIONS = []
