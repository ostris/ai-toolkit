# Training Insights
#
# Backs the "Insights" UI tab: early-warning health metrics for the trainable
# weights (update ratio, gradient norm/clipping, direction consistency, drift),
# a PCA picture of the path the weights take through parameter space, and a
# map of where the samples land relative to the dataset images (in the model's
# own latent space, reusing the dataset's cached latents).
#
# Scalar metrics are logged as `insights/*` keys through the normal logger, so
# they also show up in the Loss Graph. The trajectory and the map are written
# as JSON under <training_folder>/<job>/insights/. See patches.py for how it
# hooks in and for the `insights:` config options.
#
# Like live_learning_monitor, importing the package is enough to register the
# toolkit/train_hooks.py subscriptions below; it does not register a process.
from . import patches

patches.apply()

AI_TOOLKIT_EXTENSIONS = []
