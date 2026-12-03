# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from inference.infra.attention_backends import (
    attention_factories,
    build_preview_attention,
    build_refiner_attention,
    is_hopper_device,
    require_hopper_device,
)


class AttentionFactoriesTests(unittest.TestCase):
    def test_import_does_not_load_tensor_or_gpu_backend_packages(self):
        code = (
            "import json, sys; import inference.infra.attention_backends; "
            "print(json.dumps([name for name in ('torch', 'flash_attn_interface', "
            "'magi_attn_extensions', 'flash_attn') if name in sys.modules]))"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), [])

    def test_native_is_the_default(self):
        self.assertIsNone(build_preview_attention(object()))
        self.assertIsNone(build_refiner_attention(object()))

    def test_factories_receive_configuration_and_instances_keep_their_provider(self):
        config = SimpleNamespace(num_heads_q=24, head_dim=128)
        preview = Mock(return_value="preview output")
        refiner = Mock(return_value="refiner output")
        preview_factory = Mock(return_value=preview)
        refiner_factory = Mock(return_value=refiner)
        with attention_factories(preview=preview_factory, refiner=refiner_factory):
            captured_preview = build_preview_attention(config)
            captured_refiner = build_refiner_attention(config)
        preview_factory.assert_called_once_with(config)
        refiner_factory.assert_called_once_with(config)
        self.assertIsNone(build_preview_attention(config))
        self.assertEqual(captured_preview("q", "k", "v"), "preview output")
        self.assertEqual(captured_refiner("q", "k", "v"), "refiner output")

    def test_nested_scope_and_exception_restore_enclosing_selection(self):
        def outer(*_args, **_kwargs):
            return "outer"

        def inner(*_args, **_kwargs):
            return "inner"

        with attention_factories(preview=lambda _config: outer):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                with attention_factories(preview=lambda _config: inner):
                    self.assertIs(build_preview_attention(None), inner)
                    raise RuntimeError("failed")
            self.assertIs(build_preview_attention(None), outer)
        self.assertIsNone(build_preview_attention(None))

    def test_concurrent_construction_scopes_do_not_share_factories(self):
        barrier = threading.Barrier(2)
        observed = []

        def worker(name):
            def backend():
                return name

            with attention_factories(preview=lambda _config: backend):
                barrier.wait(timeout=5)
                observed.append(build_preview_attention(None)())
                barrier.wait(timeout=5)

        threads = [threading.Thread(target=worker, args=(name,)) for name in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())
        self.assertCountEqual(observed, ["a", "b"])
        self.assertIsNone(build_preview_attention(None))

    def test_invalid_factory_and_provider_fail_explicitly(self):
        for stage in ("preview", "refiner"):
            with self.subTest(stage=stage):
                with self.assertRaises(TypeError):
                    with attention_factories(**{stage: object()}):
                        pass
                with attention_factories(**{stage: lambda _config: object()}):
                    builder = build_preview_attention if stage == "preview" else build_refiner_attention
                    with self.assertRaises(TypeError):
                        builder(None)
                self.assertIsNone(build_preview_attention(None))
                self.assertIsNone(build_refiner_attention(None))


class ArchitectureTests(unittest.TestCase):
    def _torch_boundary(self, capability, available=True):
        get_capability = Mock(return_value=capability)
        cuda = SimpleNamespace(is_available=Mock(return_value=available), get_device_capability=get_capability)
        return SimpleNamespace(cuda=cuda, device=lambda device: SimpleNamespace(type=str(device).split(":")[0]))

    def test_hopper_target_is_exact_and_uses_the_supplied_device(self):
        for capability, expected in (((9, 0), True), ((9, 1), False), ((12, 0), False), ((8, 0), False)):
            with self.subTest(capability=capability):
                torch_boundary = self._torch_boundary(capability)
                with patch.dict(sys.modules, {"torch": torch_boundary}):
                    self.assertIs(is_hopper_device("cuda:3"), expected)
                torch_boundary.cuda.get_device_capability.assert_called_once_with("cuda:3")

    def test_cpu_and_unavailable_cuda_do_not_probe_a_gpu(self):
        for device, available in (("cpu", True), ("cuda:0", False)):
            with self.subTest(device=device, available=available):
                torch_boundary = self._torch_boundary((9, 0), available)
                with patch.dict(sys.modules, {"torch": torch_boundary}):
                    self.assertFalse(is_hopper_device(device))
                torch_boundary.cuda.get_device_capability.assert_not_called()

    def test_native_preview_rejects_unsupported_device_without_loading_fa3(self):
        torch_boundary = self._torch_boundary((12, 0))
        with patch.dict(sys.modules, {"torch": torch_boundary}):
            with self.assertRaisesRegex(NotImplementedError, "SM90"):
                require_hopper_device("cuda:0")
        self.assertNotIn("flash_attn_interface", sys.modules)


if __name__ == "__main__":
    unittest.main()
