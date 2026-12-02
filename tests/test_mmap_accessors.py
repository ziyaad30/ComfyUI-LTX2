"""Regression tests for zero-copy GGUF mmap accessors.

Run from the repository root with:
    python -m unittest discover -s tests -v

These tests use tiny stand-ins; they never open or allocate a real checkpoint.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
import unittest
from unittest.mock import patch


ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "gguf_mmap.py"


def load_module():
    # gguf_mmap only needs the gguf module at import time. A stub keeps this
    # focused unit test independent of the optional third-party package.
    fake_gguf = types.ModuleType("gguf")
    fake_gguf.GGUFReader = object
    with patch.dict(sys.modules, {"gguf": fake_gguf}):
        spec = importlib.util.spec_from_file_location("_ltx2_gguf_mmap_test", MODULE_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(spec.name, None)
    return module


mmap_module = load_module()


class FakeArray:
    def __init__(self, nbytes):
        self.nbytes = nbytes


class FakeTensor:
    def __init__(self, data):
        self.data = data


class MMapAccessorTests(unittest.TestCase):
    def make_handle(self):
        handle = mmap_module.LTX2GGUFHandle.__new__(mmap_module.LTX2GGUFHandle)
        self.arrays = {
            "first.weight": FakeArray(128),
            "second.weight": FakeArray(64),
        }
        handle.tensor_map = {
            name: (
                FakeTensor(array),
                mmap_module.TensorInfo(name, (1,), "Q3_K", array.nbytes),
            )
            for name, array in self.arrays.items()
        }
        handle.infos = tuple(item[1] for item in handle.tensor_map.values())
        return handle

    def test_tensor_data_returns_original_storage_object(self):
        handle = self.make_handle()
        result = handle.tensor_data("first.weight")
        self.assertIs(result, self.arrays["first.weight"])

    def test_iteration_returns_original_arrays_in_directory_order(self):
        handle = self.make_handle()
        rows = list(handle.iter_tensor_data())
        self.assertEqual([row[0] for row in rows], ["first.weight", "second.weight"])
        self.assertIs(rows[0][2], self.arrays["first.weight"])
        self.assertIs(rows[1][2], self.arrays["second.weight"])

    def test_named_iteration_preserves_requested_order(self):
        handle = self.make_handle()
        rows = list(handle.iter_tensor_data(["second.weight", "first.weight"]))
        self.assertEqual([row[0] for row in rows], ["second.weight", "first.weight"])

    def test_missing_tensor_fails_clearly(self):
        handle = self.make_handle()
        with self.assertRaisesRegex(KeyError, "not found"):
            handle.tensor_data("missing.weight")

    def test_storage_size_change_is_rejected(self):
        handle = self.make_handle()
        handle.tensor_map["first.weight"][0].data = FakeArray(256)
        with self.assertRaisesRegex(RuntimeError, "storage size changed"):
            handle.tensor_data("first.weight")


if __name__ == "__main__":
    unittest.main()
