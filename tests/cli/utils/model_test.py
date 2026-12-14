# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import qwix
from tunix.cli.utils import model
from tunix.generate import tokenizer_adapter
from tunix.models import automodel
from tunix.tests import test_common
from tunix.utils import reshard


class ModelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='no_path_unset_hf_token',
          tokenizer_path=None,
          env={},
          expected_path='path1',
          expected_token=None,
      ),
      dict(
          testcase_name='with_path_blank_hf_token',
          tokenizer_path='path2',
          env={'HF_TOKEN': '   '},
          expected_path='path2',
          expected_token=None,
      ),
      dict(
          testcase_name='with_nonempty_hf_token',
          tokenizer_path='path2',
          env={'HF_TOKEN': 'hf_valid_token'},
          expected_path='path2',
          expected_token='hf_valid_token',
      ),
  )
  @mock.patch.object(tokenizer_adapter, 'Tokenizer', autospec=True)
  def test_create_tokenizer(
      self, mock_tokenizer, tokenizer_path, env, expected_path, expected_token
  ):
    tokenizer_config = {
        'tokenizer_path': 'path1',
        'tokenizer_type': 'type1',
        'add_bos': True,
        'add_eos': False,
    }
    with mock.patch.dict(os.environ, env, clear=True):
      model.create_tokenizer(tokenizer_config, tokenizer_path=tokenizer_path)
    mock_tokenizer.assert_called_once_with(
        'type1', expected_path, True, False, expected_token
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='no_quant',
          lora_config={
              'module_path': 'path',
              'rank': 1,
              'alpha': 1.0,
          },
          remat_config=None,
      ),
      dict(
          testcase_name='quant',
          lora_config={
              'module_path': 'path',
              'rank': 1,
              'alpha': 1.0,
              'tile_size': 1,
              'weight_qtype': 'int8',
          },
          remat_config=None,
      ),
      dict(
          testcase_name='with_remat',
          lora_config={
              'module_path': 'path',
              'rank': 1,
              'alpha': 1.0,
          },
          remat_config=2,
      ),
  )
  @mock.patch.object(qwix, 'LoraProvider', autospec=True)
  @mock.patch.object(qwix, 'apply_lora_to_model', autospec=True)
  @mock.patch.object(reshard, 'reshard_model_to_mesh', autospec=True)
  def test_apply_lora_to_model(
      self,
      mock_reshard,
      mock_apply_lora,
      mock_lora_provider,
      lora_config,
      remat_config,
  ):
    base_model = mock.create_autospec(test_common.ToyTransformer, instance=True)
    base_model.config = mock.create_autospec(
        test_common.ModelConfig, instance=True
    )
    if remat_config is not None:
      base_model.config.remat_config = remat_config
    mock_apply_lora.return_value.config = mock.create_autospec(
        test_common.ModelConfig, instance=True
    )
    base_model.get_model_input.return_value = {}
    mesh = mock.create_autospec(jax.sharding.Mesh, instance=True, spec_set=True)
    model.apply_lora_to_model(base_model, mesh, lora_config)
    mock_lora_provider.assert_called_once_with(**lora_config)
    mock_apply_lora.assert_called_once()
    mock_reshard.assert_called_once()
    if remat_config is not None:
      self.assertEqual(base_model.config.remat_config, 1)
      self.assertEqual(
          mock_apply_lora.return_value.config.remat_config, remat_config
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='no_lora_default_tokenizer',
          model_config={
              'model_name': 'llama-3.1-8b',
              'model_source': 'huggingface',
              'model_id': 'meta-llama/Llama-3.1-8B',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=model._DEFAULT_TOKENIZER_PATH,
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='no_lora_gemma3_gcs_tokenizer',
          model_config={
              'model_name': 'gemma-3-1b-it',
              'model_source': 'gcs',
              'model_id': 'model1',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=(
              'gs://gemma-data/tokenizers/tokenizer_gemma3.model'
          ),
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='no_lora_gemma2_gcs_tokenizer',
          model_config={
              'model_name': 'gemma-2-2b-it',
              'model_source': 'gcs',
              'model_id': 'google/gemma-2-2b-it',
              'model_path': 'gs://gemma-data/checkpoints/gemma2-2b-it',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=(
              'gs://gemma-data/tokenizers/tokenizer_gemma2.model'
          ),
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='no_lora_gemma_gcs_tokenizer',
          model_config={
              'model_name': 'gemma-2b',
              'model_source': 'gcs',
              'model_id': 'google/gemma-2b',
              'model_path': 'gs://my-bucket/checkpoints/gemma-2b',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=(
              'gs://gemma-data/tokenizers/tokenizer_gemma2.model'
          ),
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='no_lora_gemma1p1_gcs_tokenizer',
          model_config={
              'model_name': 'gemma-1.1-2b-it',
              'model_source': 'gcs',
              'model_id': 'google/gemma-1.1-2b-it',
              'model_path': 'gs://my-bucket/checkpoints/gemma-1.1-2b-it',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=(
              'gs://gemma-data/tokenizers/tokenizer_gemma2.model'
          ),
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='no_lora_gemma4_gcs_tokenizer',
          model_config={
              'model_name': 'gemma-4-e2b',
              'model_source': 'gcs',
              'model_id': 'google/gemma-4-e2b',
              'model_path': 'gs://gemma-data/checkpoints/gemma4-e2b-pt',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=(
              'gs://gemma-data/tokenizers/tokenizer_gemma4.model'
          ),
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='no_lora_gemma_kaggle_tokenizer',
          model_config={
              'model_name': 'gemma-2-2b',
              'model_source': 'kaggle',
              'model_id': 'google/gemma-2/flax/gemma2-2b',
              'model_path': 'google/gemma-2/flax/gemma2-2b',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=os.path.join(
              'mock_model_path', 'tokenizer.model'
          ),
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='gemma3_gcs_custom_tokenizer',
          model_config={
              'model_name': 'gemma-3-1b-it',
              'model_source': 'gcs',
              'model_id': 'model1',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': 'custom_path'},
          expected_tokenizer_path='custom_path',
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='gemma_kaggle_custom_tokenizer',
          model_config={
              'model_name': 'gemma-2-2b',
              'model_source': 'kaggle',
              'model_id': 'google/gemma-2/flax/gemma2-2b',
              'model_path': 'google/gemma-2/flax/gemma2-2b',
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': 'custom_path'},
          expected_tokenizer_path='custom_path',
          apply_lora=False,
          model_display=False,
      ),
      dict(
          testcase_name='with_lora',
          model_config={
              'model_name': 'llama-3.1-8b',
              'model_source': 'huggingface',
              'model_id': 'meta-llama/Llama-3.1-8B',
              'model_display': False,
              'lora_config': {'rank': 1},
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=model._DEFAULT_TOKENIZER_PATH,
          apply_lora=True,
          model_display=False,
      ),
      dict(
          testcase_name='model_display',
          model_config={
              'model_name': 'llama-3.1-8b',
              'model_source': 'huggingface',
              'model_id': 'meta-llama/Llama-3.1-8B',
              'model_display': True,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=model._DEFAULT_TOKENIZER_PATH,
          apply_lora=False,
          model_display=True,
      ),
      dict(
          testcase_name='flash_attention_custom',
          model_config={
              'model_name': 'llama-3.1-8b',
              'model_source': 'huggingface',
              'model_id': 'meta-llama/Llama-3.1-8B',
              'model_display': False,
              'use_flash_attention': True,
              'flash_attention_block_size': 512,
              'flash_attention_compute_block_size': 128,
              'flash_attention_bwd_block_size': 128,
              'flash_attention_use_fused_bwd': True,
          },
          tokenizer_config={'tokenizer_path': model._DEFAULT_TOKENIZER_PATH},
          expected_tokenizer_path=model._DEFAULT_TOKENIZER_PATH,
          apply_lora=False,
          model_display=False,
      ),
  )
  @mock.patch.object(model, 'apply_lora_to_model', autospec=True)
  @mock.patch.object(automodel, 'AutoModel', autospec=True)
  @mock.patch.object(automodel, 'download_model', autospec=True)
  @mock.patch.object(nnx, 'display', autospec=True)
  def test_create_model(
      self,
      mock_nnx_display,
      mock_download_model,
      mock_automodel,
      mock_apply_lora,
      model_config,
      tokenizer_config,
      expected_tokenizer_path,
      apply_lora,
      model_display,
  ):
    mock_download_model.return_value = 'mock_model_path'
    mesh = mock.create_autospec(jax.sharding.Mesh, instance=True, spec_set=True)
    mock_model = mock.create_autospec(nnx.Module, instance=True)
    mock_model.config = mock.create_autospec(
        test_common.ModelConfig, instance=True
    )
    mock_automodel.from_pretrained.return_value = (
        mock_model,
        'mock_model_path',
    )
    mock_lora_model = mock.create_autospec(
        nnx.Module, instance=True, spec_set=True
    )
    mock_apply_lora.return_value = mock_lora_model

    returned_model, tokenizer_path = model.create_model(
        model_config, tokenizer_config, mesh
    )

    self.assertEqual(tokenizer_path, expected_tokenizer_path)
    mock_automodel.from_pretrained.assert_called_once_with(
        model_id=model_config['model_id'],
        mesh=mesh,
        model_source=mock.ANY,
        model_download_path=model_config.get('model_download_path'),
        intermediate_ckpt_dir=model_config.get('intermediate_ckpt_dir'),
        rng_seed=model_config.get('rng_seed', 0),
        model_path=model_config.get('model_path'),
        use_flash_attention=model_config.get('use_flash_attention', False),
        flash_attention_block_size=model_config.get(
            'flash_attention_block_size', 1024
        ),
        remat_config=model_config.get('remat_config', 1),
        dtype=model_config.get('dtype'),
        load_dtype=model_config.get('load_dtype'),
        use_sliding_window_kv_cache=model_config.get(
            'use_sliding_window_kv_cache'
        ),
        remat_policy=model_config.get('remat_policy', 'nothing_saveable'),
        flash_attention_use_fused_bwd=model_config.get(
            'flash_attention_use_fused_bwd', False
        ),
        flash_attention_compute_block_size=model_config.get(
            'flash_attention_compute_block_size', 256
        ),
        flash_attention_bwd_block_size=model_config.get(
            'flash_attention_bwd_block_size', 256
        ),
        use_split_attention=model_config.get('use_split_attention', False),
    )
    if apply_lora:
      mock_apply_lora.assert_called_once_with(
          mock_model, mesh, model_config['lora_config'], rng_seed=0
      )
      self.assertEqual(returned_model, mock_lora_model)
    else:
      mock_apply_lora.assert_not_called()
      self.assertEqual(returned_model, mock_model)
    if model_display:
      mock_nnx_display.assert_called_once_with(returned_model)
    else:
      mock_nnx_display.assert_not_called()

  def test_apply_lora_clears_and_restores_is_zero_tim(self):
    base_model = mock.MagicMock()
    base_model.config = mock.MagicMock(remat_config=2, is_zero_tim=True)
    base_model.get_model_input.return_value = {'x': 1}
    seen_is_zero_tim = []

    def _fake_qwix_apply(m, *_args, **_kwargs):
      seen_is_zero_tim.append(m.config.is_zero_tim)
      return m

    with mock.patch.object(
        qwix, 'apply_lora_to_model', side_effect=_fake_qwix_apply, autospec=True
    ):
      out = model.apply_lora_to_model(
          base_model,
          mesh=None,
          lora_config={'rank': 4, 'alpha': 8, 'module_path': '.*'},
          rng_seed=0,
      )
    self.assertEqual(seen_is_zero_tim, [False])
    self.assertTrue(out.config.is_zero_tim)

  def test_create_model_forwards_zero_tim_kwargs(self):
    with mock.patch.object(
        automodel.AutoModel,
        'from_pretrained',
        return_value=(mock.MagicMock(), None),
        autospec=True,
    ) as mock_from_pretrained:
      model.create_model(
          model_config={
              'model_name': 'gemma-4-e2b',
              'model_id': 'google/gemma-4-E2B-it',
              'model_source': 'huggingface',
              'model_download_path': '/tmp/models',
              'splash_attention_impl': 'tokamax',
              'is_zero_tim': True,
              'model_display': False,
          },
          tokenizer_config={'tokenizer_path': 'google/gemma-4-E2B-it'},
          mesh=mock.MagicMock(),
      )
    kwargs = mock_from_pretrained.call_args.kwargs
    self.assertEqual(kwargs['splash_attention_impl'], 'tokamax')
    self.assertTrue(kwargs['is_zero_tim'])


if __name__ == '__main__':
  absltest.main()
