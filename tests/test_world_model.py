"""The object embedding table of the world model: every slot the batch can reference gets the same
embedding whether the encoder runs on the resident rows or on all slots."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from dexify.models.world_model import GEO_PHYS_DIM, ContactWorldModel, ObjectEncoder


def _encoder(slots: int) -> ObjectEncoder:
    motion = SimpleNamespace(obj_shape_pts_full=torch.randn(slots, 256, 3), obj_dirs=[])
    with mock.patch("dexify.models.world_model.object_phys_mesh", return_value=torch.randn(slots, GEO_PHYS_DIM)):
        return ObjectEncoder(motion, out_dim=16)


class TestObjectEncoder(unittest.TestCase):
    def test_resident_rows_match_all_slots(self) -> None:
        torch.manual_seed(0)
        slots, capacity = 9, 20
        enc = _encoder(slots)
        resident = torch.tensor([7, 1, 5, 4, 1])  # duplicates, any order
        rows = torch.full((capacity,), slots, dtype=torch.long)  # the lazy table pads with the scratch slot
        rows[: resident.numel()] = resident
        for augment in (False, True):
            torch.manual_seed(3)
            tab_rows = enc(augment=augment, rows=rows)
            torch.manual_seed(3)
            tab_all = enc(augment=augment, rows=None)
            self.assertEqual(tuple(tab_rows.shape), (slots, 16))
            self.assertTrue(torch.allclose(tab_rows[resident], tab_all[resident], atol=1e-5, rtol=1e-4))
        self.assertEqual(float(enc(augment=False, rows=rows)[[0, 2, 3, 6, 8]].detach().abs().sum()), 0.0)  # never resident: zeros

    def test_prepare_context_gathers_only_a_smaller_table(self) -> None:
        """A lazy table with more rows than there are objects is not worth gathering: its padded rows
        would encode one slot again and again."""

        class Recorder:
            def __init__(self, slots: int) -> None:
                self.pts = torch.zeros(slots, 4, 3)
                self.head = [None, None, SimpleNamespace(weight=torch.zeros(1, requires_grad=True)), None]
                self.rows = "unset"

            def __call__(self, augment: bool, rows) -> None:
                self.rows = rows

        for capacity, lazy, gathers in ((20, 1, False), (4, 1, True), (20, 0, False)):
            wm = object.__new__(ContactWorldModel)
            wm.use_geo = True
            wm.motion = SimpleNamespace(sdf_lazy=lazy, obj_rows=torch.full((capacity,), 9, dtype=torch.long))
            wm.obj_enc = Recorder(9)
            wm.prepare_context()
            self.assertIs(wm.obj_enc.rows, wm.motion.obj_rows if gathers else None)

if __name__ == "__main__":
    unittest.main()
