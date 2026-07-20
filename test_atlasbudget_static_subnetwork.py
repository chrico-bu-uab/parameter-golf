import copy
import unittest

import torch

from parsimonia.static_subnetwork import (
    apply_static_block_mask,
    evenly_spaced_keep_mask,
    keep_mask_from_removed,
    score_selected_keep_mask,
    stable_lowest_indices,
)
from train_gpt import GPT


def _tiny_model(*, readout_mode: str = "baseline") -> GPT:
    torch.manual_seed(7)
    return GPT(
        vocab_size=32,
        num_layers=3,
        model_dim=16,
        num_heads=2,
        num_kv_heads=1,
        mlp_mult=2,
        tie_embeddings=True,
        tied_embed_init_std=0.02,
        logit_softcap=30.0,
        rope_base=10_000.0,
        qk_gain_init=1.5,
        readout_mode=readout_mode,
    ).eval()


class StaticSubnetworkTests(unittest.TestCase):
    def test_static_logits_match_registered_identity_bypass(self) -> None:
        teacher = _tiny_model()
        student = copy.deepcopy(teacher)
        keep = (True, False, True)
        apply_static_block_mask(student, keep)
        inputs = torch.randint(0, 32, (2, 8))
        targets = torch.randint(0, 32, (2, 8))

        with torch.no_grad():
            masked_loss = teacher.forward_layer_ablation(
                inputs,
                targets,
                torch.tensor(keep, dtype=torch.bool),
            )
            static_loss = student.forward_layer_ablation(
                inputs,
                targets,
                torch.ones(3, dtype=torch.bool),
            )

        torch.testing.assert_close(static_loss, masked_loss, rtol=0.0, atol=0.0)

    def test_static_model_removes_parameters_and_records_mask(self) -> None:
        teacher = _tiny_model()
        student = copy.deepcopy(teacher)
        teacher_parameters = sum(parameter.numel() for parameter in teacher.parameters())
        apply_static_block_mask(student, (True, False, True))
        student_parameters = sum(parameter.numel() for parameter in student.parameters())

        self.assertLess(student_parameters, teacher_parameters)
        self.assertEqual(student.atlasbudget_keep_mask.tolist(), [True, False, True])
        self.assertFalse(any(key.startswith("blocks.1.") for key in student.state_dict()))

    def test_nonbaseline_readout_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "readout_mode='baseline'"):
            apply_static_block_mask(_tiny_model(readout_mode="acn"), (True, False, True))

    def test_mask_cannot_be_applied_twice(self) -> None:
        model = _tiny_model()
        apply_static_block_mask(model, (True, False, True))
        with self.assertRaisesRegex(ValueError, "already been applied"):
            apply_static_block_mask(model, (True, False, True))

    def test_selector_is_stable_under_ties(self) -> None:
        self.assertEqual(stable_lowest_indices([0.4, 0.2, 0.2, 0.3], count=2), (1, 2))
        self.assertEqual(
            score_selected_keep_mask([0.4, 0.2, 0.2, 0.3], remove_count=2),
            (True, False, False, True),
        )

    def test_selector_rejects_nonfinite_scores(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            stable_lowest_indices([0.1, float("nan"), 0.3], count=1)

    def test_explicit_removed_mask_validation(self) -> None:
        self.assertEqual(
            keep_mask_from_removed(5, (1, 3)),
            (True, False, True, False, True),
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            keep_mask_from_removed(5, (1, 1))

    def test_evenly_spaced_nine_to_six_rule(self) -> None:
        self.assertEqual(
            evenly_spaced_keep_mask(num_layers=9, keep_count=6),
            (True, False, True, True, False, True, True, False, True),
        )


if __name__ == "__main__":
    unittest.main()
