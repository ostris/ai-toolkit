import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from extensions_built_in.diffusion_models.minimax_h3 import MinimaxH3Model
from toolkit.dto import DTO


class MinimaxH3AudioTest(unittest.TestCase):
    def setUp(self):
        self.model = MinimaxH3Model.__new__(MinimaxH3Model)
        self.model.device_torch = torch.device("cpu")
        self.model.torch_dtype = torch.float32

    def _training_audio(self, rows):
        # Five video frames need eight audio latents per channel.
        video = torch.zeros(1, 24, 2, 2, 2)
        noise = torch.zeros(1, 16, 32)
        batch = SimpleNamespace(
            num_frames=5,
            dataset_config=SimpleNamespace(do_audio=True, do_i2v=False),
            audio_latents=rows.view(1, -1, 1).expand(-1, -1, 32),
            latents=DTO(video, audio_noise=noise),
        )
        text = SimpleNamespace(
            text_embeds=[torch.zeros(1, 4)],
            text_token_tags=[torch.ones(1, dtype=torch.long)],
        )
        self.model.max_text_length = None
        self.model._pdd_weights = Mock(return_value=None)
        self.model.model = Mock(
            device=self.model.device_torch,
            side_effect=lambda **kw: (kw["hidden_states"], kw["audio_hidden_states"]),
        )
        result = self.model.get_noise_prediction(
            video, torch.tensor([500]), text, batch
        )
        # Training targets are noise - clean, and we supplied zero noise.
        return -result.audio_target[0, :, 0]

    def test_training_target_preserves_stereo_boundary(self):
        for length in (7, 8, 9):
            with self.subTest(length=length):
                left = torch.arange(1, length + 1, dtype=torch.float32)
                fitted = self._training_audio(torch.cat([left, -left]))
                expected = torch.zeros(8)
                expected[:length] = left[:8]
                torch.testing.assert_close(fitted, torch.cat([expected, -expected]))

    def test_rejects_incomplete_stereo_rows(self):
        with self.assertRaises(ValueError):
            self._training_audio(torch.zeros(15))

    def test_encode_audio_pads_each_channel_in_a_mixed_length_batch(self):
        model = self.model
        model.vae = Mock(device=model.device_torch)
        model.vae.audio_vae.device = model.device_torch
        model.vae.audio_vae.encode.side_effect = lambda waveform: waveform

        rows = model.encode_audio(
            [
                {"waveform": torch.tensor([[1, 2], [-1, -2]]), "sample_rate": 32000},
                {
                    "waveform": torch.tensor([[3, 4, 5], [-3, -4, -5]]),
                    "sample_rate": 32000,
                },
            ]
        )
        expected = torch.tensor([[1.0, 2, 0, -1, -2, 0], [3.0, 4, 5, -3, -4, -5]])
        torch.testing.assert_close(rows, expected.unsqueeze(-1))
