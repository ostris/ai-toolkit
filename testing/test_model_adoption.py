import unittest
from unittest import mock

import torch
from transformers import Gemma2Config, Gemma2Model
from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY

from toolkit.models.v2._mixin import adopt_component
from toolkit.models.v2.text_encoders.gemma2 import Gemma2ModelEncoder


class ModelAdoptionTest(unittest.TestCase):
    def make_model(self):
        config = Gemma2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
        return Gemma2Model(config).eval()

    def check_hidden_states(self, warm):
        with mock.patch.dict(_CAN_RECORD_REGISTRY):
            _CAN_RECORD_REGISTRY.pop(str(Gemma2ModelEncoder), None)
            reference = self.make_model()
            model = self.make_model()
            model.load_state_dict(reference.state_dict())
            input_ids = torch.tensor([[1, 2, 3]])
            kwargs = dict(output_hidden_states=True, use_cache=False)
            with torch.no_grad():
                expected = reference(input_ids, **kwargs)
                if warm:
                    model(input_ids, **kwargs)
                self.assertIs(adopt_component(model, Gemma2ModelEncoder), model)
                actual = model(input_ids, **kwargs)
            self.assertIsNotNone(actual.hidden_states)
            self.assertEqual(len(actual.hidden_states), 3)
            for actual_state, expected_state in zip(
                actual.hidden_states, expected.hidden_states
            ):
                torch.testing.assert_close(actual_state, expected_state)
            torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
            self.assertIs(adopt_component(model, Gemma2ModelEncoder), model)

    def test_hidden_states_before_first_forward(self):
        self.check_hidden_states(warm=False)

    def test_hidden_states_after_hooks_are_installed(self):
        self.check_hidden_states(warm=True)

    def test_plain_module_adoption(self):
        class WrappedLinear(torch.nn.Linear):
            pass

        module = torch.nn.Linear(2, 2)
        weight = module.weight
        self.assertIs(adopt_component(module, WrappedLinear), module)
        self.assertIs(module.weight, weight)

    def test_incompatible_wrapper_is_rejected(self):
        with self.assertRaises(TypeError):
            adopt_component(torch.nn.Linear(2, 2), Gemma2ModelEncoder)


if __name__ == "__main__":
    unittest.main()
