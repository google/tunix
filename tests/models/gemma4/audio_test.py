"""Unit tests for Gemma 4 Tunix AudioTokenizer framing and masking."""

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from tunix.models.gemma4 import audio


class AudioTokenizerTest(absltest.TestCase):

  def test_infer_mask_matches_stft_framing_and_compat_args(self):
    # 30s at 16 kHz unfolds to (480000 - 321) // 160 + 1 = 2998 mel frames.
    mel_frames = 2998
    x = jnp.zeros((11, mel_frames, 128), dtype=jnp.float32)
    lengths = jnp.array(
        [0, 1, 320, 321, 480, 481, 1600, 16000, 16320, 480000, 500000],
        dtype=jnp.int32,
    )
    expected_valid = jnp.array(
        [0, 0, 0, 1, 1, 2, 8, 98, 100, 2998, 2998],
        dtype=jnp.int32,
    )

    mask = audio.AudioTokenizer.infer_mask(x, lengths)
    self.assertEqual(mask.shape, (11, mel_frames))
    self.assertEqual(mask.dtype, jnp.bool_)
    self.assertTrue(jnp.array_equal(jnp.sum(mask, axis=-1), expected_valid))

    # Backward-compatible 3-arg positional signature produces identical masks.
    compat_mask = audio.AudioTokenizer.infer_mask(x, lengths, 480000)
    self.assertTrue(jnp.array_equal(compat_mask, mask))

    # Custom win_length / hop_length follow (seq_len - (win_length + 1)) // hop + 1.
    custom_x = jnp.zeros((4, 10, 16), dtype=jnp.float32)
    custom_lengths = jnp.array([0, 100, 101, 251], dtype=jnp.int32)
    custom_mask = audio.AudioTokenizer.infer_mask(
        custom_x, custom_lengths, win_length=100, hop_length=50
    )
    self.assertTrue(
        jnp.array_equal(
            jnp.sum(custom_mask, axis=-1),
            jnp.array([0, 0, 1, 4], dtype=jnp.int32),
        )
    )

    empty_mask = audio.AudioTokenizer.infer_mask(
        jnp.zeros((2, 0, 128), dtype=jnp.float32),
        jnp.array([0, 321], dtype=jnp.int32),
    )
    self.assertEqual(empty_mask.shape, (2, 0))

  def test_padding_mask_matches_get_num_soft_tokens_and_unpadded_parity(self):
    config = audio.ConformerConfig(
        num_layers=1,
        model_dims=32,
        lm_model_dims=64,
        atten_num_heads=2,
    )
    tokenizer = audio.AudioTokenizer(config=config, rngs=nnx.Rngs(0))
    padded_samples = 32000
    sample_lengths = [0, 320, 321, 1600, 16000, 16320, 32000]
    lengths = jnp.array(sample_lengths, dtype=jnp.int32)
    waveforms = jax.random.normal(
        jax.random.PRNGKey(0), (len(sample_lengths), padded_samples)
    )
    output, padding_mask = tokenizer(waveforms, lengths)

    valid_counts = jnp.sum(~padding_mask, axis=-1)
    expected_counts = jnp.array(
        [tokenizer.get_num_soft_tokens(n) for n in sample_lengths],
        dtype=jnp.int32,
    )
    self.assertTrue(jnp.array_equal(valid_counts, expected_counts))
    self.assertTrue(
        jnp.array_equal(
            expected_counts,
            jnp.array([0, 0, 1, 2, 25, 25, 50], dtype=jnp.int32),
        )
    )
    self.assertTrue(
        jnp.all(jnp.where(padding_mask[:, :, jnp.newaxis], output == 0.0, True))
    )

    # Short clip produces the same valid token count whether unpadded or padded.
    unpadded_out, unpadded_padding_mask = tokenizer(
        waveforms[3:4, :1600], jnp.array([1600], dtype=jnp.int32)
    )
    self.assertEqual(unpadded_out.shape, (1, 2, config.lm_model_dims))
    self.assertEqual(int(jnp.sum(~unpadded_padding_mask)), 2)


if __name__ == '__main__':
  absltest.main()
