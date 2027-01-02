import unittest

import torch

from toolkit.inference_lora import InferenceLoRA


class _Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(4, 4)


class _DownBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attentions = torch.nn.ModuleList([_Attention()])


class _LegacySDXLHolder:
    def __init__(self):
        self.unet = torch.nn.Module()
        self.unet.down_blocks = torch.nn.ModuleList([_DownBlock()])
        self.text_encoder = None


class InferenceLoRARootTest(unittest.TestCase):
    def test_sdxl_kohya_key_resolves_against_legacy_unet(self):
        holder = _LegacySDXLHolder()

        roots = InferenceLoRA._roots(holder)
        module, name = InferenceLoRA._resolve(
            "lora_unet_down_blocks_0_attentions_0_to_q", roots
        )

        self.assertIs(module, holder.unet.down_blocks[0].attentions[0].to_q)
        self.assertEqual(name, "down_blocks.0.attentions.0.to_q")

    def test_model_root_still_resolves(self):
        holder = _LegacySDXLHolder()
        holder.model = torch.nn.Sequential(torch.nn.Linear(4, 4))

        roots = InferenceLoRA._roots(holder)
        module, name = InferenceLoRA._resolve("lora_unet_0", roots)

        self.assertIs(module, holder.model[0])
        self.assertEqual(name, "0")


if __name__ == "__main__":
    unittest.main()
