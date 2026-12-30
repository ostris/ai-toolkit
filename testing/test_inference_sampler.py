"""CPU regression tests for the inference engine, without model weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from diffusers import DDPMScheduler
from diffusers.pipelines.flux.pipeline_flux import retrieve_timesteps

from extensions_built_in.inference_engine import engine
from toolkit.sample_sigmas import install_sample_sigma_override
from toolkit.sampler import get_sampler


class _LegacyModel:
    def __init__(self, noise_scheduler, **kwargs):
        self.noise_scheduler = noise_scheduler

    def load_model(self):
        pass

    def generate_images(self, configs, **kwargs):
        self.generation_kwargs = kwargs
        Path(configs[0].output_path).touch()


class _ModernModel(_LegacyModel):
    @staticmethod
    def get_train_scheduler():
        return DDPMScheduler()


class InferenceSamplerTest(unittest.TestCase):
    def test_sampler_on_load_and_generation(self):
        with TemporaryDirectory() as root:
            runner = engine.Engine("cpu", root, assets_folder=root)
            for arch in ("flux", "flux", "lumina2", "flux2", "sdxl", "pixart"):
                with self.subTest(arch=arch):
                    model = _ModernModel if arch == "flux2" else _LegacyModel
                    job = engine.GenerationJob({"arch": arch, "name_or_path": "test"}, {})
                    with patch.object(engine, "get_model_class", return_value=model):
                        runner._run(job)
                    self.assertEqual(job.status, "done", job.error)
                    scheduler = runner.holder.noise_scheduler
                    kwargs = runner.holder.generation_kwargs
                    if arch in ("flux", "lumina2"):
                        self.assertEqual(kwargs, {"sampler": "flowmatch"})
                        scheduler.set_timesteps(sigmas=[1.0, 0.5], mu=0.5, device="cpu")
                        self.assertEqual(scheduler.config.use_dynamic_shifting, arch == "flux")
                    elif arch == "flux2":
                        self.assertEqual(kwargs, {})
                    else:
                        self.assertIsInstance(scheduler, DDPMScheduler)
                        self.assertEqual(kwargs, {"sampler": "ddpm"})
            self.assertEqual(runner.stats["holder_loads"], 5)

    def test_flux_accepts_explicit_sigmas(self):
        scheduler = get_sampler("flowmatch", {}, arch="flux")
        holder = SimpleNamespace(noise_scheduler=scheduler, sample_sigmas=[1.0, 0.25])
        config = SimpleNamespace(sigmas=holder.sample_sigmas)
        self.addCleanup(install_sample_sigma_override(holder, None, [config]))

        # Diffusers inspects set_timesteps before passing the pipeline's schedule.
        retrieve_timesteps(scheduler, sigmas=[1.0, 0.5], mu=0.5, device="cpu")
        self.assertEqual(scheduler.sigmas.tolist(), [1.0, 0.25, 0.0])
