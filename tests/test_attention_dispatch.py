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


"""Real CPU dispatch checks; GPU kernels/dispatcher boundaries are explicitly substituted.

These tests do not execute native FA3/FA2 attention, gradients, or compilation.
The optional control is f68 with only the identical Preview lazy-import edits,
not an unmodified native CPU execution baseline.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_REAL_DEPS = all(importlib.util.find_spec(name) is not None for name in ("torch", "magi_compiler", "triton"))


@unittest.skipUnless(_REAL_DEPS, "Real Torch/Triton/pinned MagiCompiler CPU dependencies unavailable")
class RealAttentionDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from magi_compiler.config import CompileMode, get_compile_config
        cls.torch = torch
        if torch.cuda.is_available():
            raise unittest.SkipTest("This selector requires a no-GPU container")
        config = get_compile_config()
        previous = config.compile_mode
        try:
            config.compile_mode = CompileMode.NONE
            cls.preview = importlib.import_module("inference.model.magi2_preview")
            cls.refiner = importlib.import_module("inference.model.magi2_refiner")
        finally:
            config.compile_mode = previous
        cls.compiler = config
        cls.previous_mode = previous

    def tearDown(self):
        self.assertIs(self.compiler.compile_mode, self.previous_mode)
        self.assertFalse(self.torch.cuda.is_initialized())

    def _attention(self, stage, *, local=False, provider=None):
        torch = self.torch
        module = getattr(self, stage)
        kwargs = dict(hidden_size=64, num_heads_q=4, num_heads_kv=4, head_dim=16,
                      params_dtype=torch.float32, num_modality=1, num_layers=1)
        if stage == "refiner":
            kwargs.update(checkpoint_qk_layernorm_rope=False, use_local_attn=local, enable_attn_gating=True)
        config = module.AttentionConfig(**kwargs)
        if os.environ.get("MAGI2_CPU_CONTROL_ONLY") == "1":
            if provider is not None:
                self.skipTest("Lazy-only control has no injection API")
            attention = module.Attention(config)
        else:
            from inference.infra.attention_backends import attention_factories
            with attention_factories(**{stage: None if provider is None else lambda _: provider}):
                attention = module.Attention(config)

        # Only GPU-kernel/module-call boundaries are substituted, not extension packages or devices.
        class KernelBoundary(torch.nn.Module):
            def __init__(self, operation):
                super().__init__()
                self.operation = operation

            def forward(self, value, **kwargs):
                return self.operation(value)

        attention.pre_norm = KernelBoundary(lambda x: x)
        attention.q_norm = KernelBoundary(lambda x: x)
        attention.k_norm = KernelBoundary(lambda x: x)
        attention.linear_g = KernelBoundary(lambda x: torch.zeros(x.shape[0], 4))
        attention.linear_qkv = KernelBoundary(lambda x: torch.arange(x.shape[0] * 192).float().reshape(x.shape[0], 192))
        attention.linear_proj = KernelBoundary(lambda x: x)
        return attention

    def _preview_call(self, attention):
        torch = self.torch
        handler = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
                                  cu_seqlens_k=torch.tensor([0, 2], dtype=torch.int32))
        dispatcher = SimpleNamespace(_inv_permute=lambda x: x, _permute=lambda x: x)
        splits = torch.tensor([2])
        rope = torch.cat((torch.zeros(2, 8), torch.ones(2, 8)), dim=-1)
        output = attention(torch.ones(2, 64), rope, handler, dispatcher, splits)
        return output, handler, splits

    def test_preview_none_calls_original_helper_with_same_metadata(self):
        attention = self._attention("preview")
        self.assertIsNone(getattr(attention, "_attention_backend", None))
        helper = Mock(side_effect=lambda q, *args: q.squeeze(0))
        with patch.object(self.preview, "flash_attn_with_sink", helper):
            output, handler, splits = self._preview_call(attention)
        args = helper.call_args.args
        self.assertEqual(helper.call_count, 1)
        self.assertIs(args[3], handler)
        self.assertIs(args[4], splits)
        self.assertIs(args[6], attention.sinks)
        expected = (args[0].squeeze(0) * 0.5).reshape(2, 64).to(self.torch.bfloat16)
        self.assertTrue(self.torch.equal(output, expected))

    def test_preview_provider_is_explicit_and_native_helper_is_not_called(self):
        provider = Mock(side_effect=lambda q, *args, **kwargs: q.squeeze(0) + 7)
        attention = self._attention("preview", provider=provider)
        with patch.object(self.preview, "flash_attn_with_sink") as native:
            output, handler, splits = self._preview_call(attention)
        native.assert_not_called()
        self.assertEqual(provider.call_count, 1)
        kwargs = provider.call_args.kwargs
        self.assertIs(kwargs["cu_seqlens_q"], handler.cu_seqlens_q)
        self.assertIs(kwargs["cu_seqlens_k"], handler.cu_seqlens_k)
        self.assertIs(kwargs["cp_split_sizes"], splits)
        self.assertIs(kwargs["attn_sinks"], attention.sinks)
        q = provider.call_args.args[0]
        self.assertTrue(self.torch.equal(output, ((q.squeeze(0) + 7) * 0.5).reshape(2, 64).bfloat16()))

    def _refiner_call(self, attention):
        torch = self.torch
        ranges = torch.tensor([[0, 2]], dtype=torch.int32)
        handler = SimpleNamespace(q_ranges=ranges, k_ranges=ranges.clone(), attn_type_map=torch.tensor([0]),
                                  max_seqlen_q=2, auto_range_merge=True, sparse_load=True)
        splits = [2]
        rope = torch.cat((torch.zeros(2, 8), torch.ones(2, 8)), dim=-1)
        # Native FA2 rotary is a GPU-only boundary; the actual library remains installed/imported.
        with patch.object(self.refiner, "apply_rotary_emb", side_effect=lambda x, *args: x) as rotary, \
             patch.object(self.refiner.ModalityDispatcher, "inv_permute", side_effect=lambda x, _: x), \
             patch.object(self.refiner.ModalityDispatcher, "permute", side_effect=lambda x, _: x):
            output = attention(torch.ones(2, 64), rope, None, None, None, handler, None, splits)
        self.assertEqual(rotary.call_count, 2)
        return output, handler, splits

    def test_refiner_none_preserves_local_and_dense_dispatch(self):
        for local in (True, False):
            with self.subTest(local=local):
                attention = self._attention("refiner", local=local)
                self.assertIsNone(getattr(attention, "_attention_backend", None))
                local_helper = Mock(side_effect=lambda q, *args: q.squeeze(0))
                dense_helper = Mock(side_effect=lambda q, *args: q.squeeze(0))
                with patch.object(self.refiner, "flex_flash_attn_with_cp", local_helper), \
                     patch.object(self.refiner, "flash_attn_with_cp", dense_helper):
                    output, handler, splits = self._refiner_call(attention)
                selected, unused = (local_helper, dense_helper) if local else (dense_helper, local_helper)
                unused.assert_not_called()
                self.assertEqual(selected.call_count, 1)
                args = selected.call_args.args
                self.assertIs(args[-1], splits)
                if local:
                    self.assertIs(args[3], handler.q_ranges)
                    self.assertIs(args[4], handler.k_ranges)
                    self.assertIs(args[5], handler.attn_type_map)
                    self.assertEqual(args[6:9], (2, True, True))
                self.assertTrue(self.torch.equal(output, (args[0].squeeze(0) * 0.5).reshape(2, 64).bfloat16()))

    def test_refiner_provider_preserves_local_metadata_and_dense_absence(self):
        for local in (True, False):
            with self.subTest(local=local):
                provider = Mock(side_effect=lambda q, *args, **kwargs: q.squeeze(0))
                attention = self._attention("refiner", local=local, provider=provider)
                with patch.object(self.refiner, "flex_flash_attn_with_cp") as native_local, \
                     patch.object(self.refiner, "flash_attn_with_cp") as native_dense:
                    _, handler, splits = self._refiner_call(attention)
                native_local.assert_not_called()
                native_dense.assert_not_called()
                self.assertEqual(provider.call_count, 1)
                kwargs = provider.call_args.kwargs
                self.assertIs(kwargs["cp_split_sizes"], splits)
                if local:
                    self.assertIs(kwargs["q_ranges"], handler.q_ranges)
                    self.assertIs(kwargs["k_ranges"], handler.k_ranges)
                    self.assertIs(kwargs["attn_type_map"], handler.attn_type_map)
                    self.assertEqual(kwargs["max_seqlen_q"], 2)
                    self.assertTrue(kwargs["auto_range_merge"])
                    self.assertTrue(kwargs["sparse_load"])
                else:
                    self.assertEqual(set(kwargs), {"cp_split_sizes"})

    def test_real_facade_engine_data_proxy_and_audio_imports(self):
        names = ("inference.pipeline.pipeline", "inference.pipeline.inference_engine",
                 "inference.pipeline.preview_data_proxy", "inference.pipeline.refiner_data_proxy",
                 "inference.pipeline.audio_decoder", "inference.model.sa_audio_vae", "inference.model.qwen35")
        for name in names:
            self.assertIsNotNone(importlib.import_module(name))

    def test_original_config_reader_can_disable_embedded_cli_without_new_api(self):
        config = importlib.import_module("inference.common.magi2_config")
        path = Path(__file__).resolve().parents[1] / "configs/magi2_preview.json"
        argv = sys.argv[:]
        try:
            sys.argv[:] = ["embedded", "--engine_config.seed", "999"]
            data = config._read_config_json(path)
            result = config.Magi2Config(**{**data, "_cli_parse_args": False})
            self.assertEqual(result.engine_config.seed, 42)
        finally:
            sys.argv[:] = argv

    def test_real_tiny_parameter_schema_against_lazy_only_control(self):
        control = os.environ.get("MAGI2_CPU_CONTROL_ROOT")
        if not control:
            self.skipTest("Explicit f68 + Preview-lazy-only control tree not supplied")
        script = '''
import json,torch
from inference.common.magi2_config import ModelConfig,Magi2RefinerModelConfig,MoEConfig
from inference.model.magi2_preview import Transformer as Preview
from inference.model.magi2_refiner import Transformer as Refiner
cfg=ModelConfig(num_layers=1,hidden_size=64,head_dim=16,num_query_groups=4,num_heads_q=4,num_heads_kv=4,video_in_channels=8,audio_in_channels=8,text_in_channels=16,params_dtype='float32',mm_layers=[0],moe_config=MoEConfig(num_heads=2,num_experts=4,top_k=2,moe_layers=[],expert_intermediate_size=32,shared_expert_intermediate_size=32,modality_specific_expert_intermediate_size=32))
moe=cfg.model_copy(deep=True); moe.moe_config.moe_layers=[0]
ref=Magi2RefinerModelConfig(num_layers=1,hidden_size=64,head_dim=16,num_query_groups=4,num_heads_q=4,num_heads_kv=4,video_in_channels=8,audio_in_channels=8,text_in_channels=16,params_dtype='float32',mm_layers=[0],local_attn_layers=[0])
result=[]
for cls,c in ((Preview,cfg),(Preview,moe),(Refiner,ref)):
 model=cls(c)
 assert all(p.device.type=='cpu' for p in model.parameters())
 result.append({key:[list(value.shape),str(value.dtype)] for key,value in model.state_dict().items()})
assert not torch.cuda.is_initialized()
print(json.dumps(result,sort_keys=True))
'''
        roots = (Path(__file__).resolve().parents[1], Path(control))
        results = []
        for root in roots:
            env = dict(os.environ, MAGI_COMPILE_COMPILE_MODE="NONE", PYTHONDONTWRITEBYTECODE="1")
            env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
            run = subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
            self.assertEqual(run.returncode, 0, run.stderr)
            results.append(json.loads(run.stdout))
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
