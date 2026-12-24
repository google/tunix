# Copyright 2025 Google LLC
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

"""Unit tests for wrapping models with feature projection."""

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy.testing as npt
from tunix.distillation.feature_extraction import projection
from tunix.distillation.feature_extraction import sowed_module


class DummyModel(nnx.Module):

  def __init__(self, in_features=3, out_features=10):
    if isinstance(in_features, int):
      in_features = (in_features,)
    self.linear = nnx.LinearGeneral(
        in_features=in_features,
        out_features=out_features,
        axis=tuple(range(len(in_features))),
        rngs=nnx.Rngs(0),
    )

  def __call__(self, x):
    x = self.linear(x)
    return x


class BatchedDummyModel(nnx.Module):

  def __init__(self, features=4):
    self.linear1 = nnx.Linear(features, features, rngs=nnx.Rngs(0))
    self.linear2 = nnx.Linear(features, features, rngs=nnx.Rngs(1))

  def __call__(self, x):
    return self.linear2(jax.nn.relu(self.linear1(x)))


class SumHead(nnx.Module):

  def __call__(self, x):
    return jnp.sum(x)


class SumDummyModel(nnx.Module):
  """Captured layer outputs are scalars, so they have no batch axis."""

  def __init__(self):
    self.head = SumHead()

  def __call__(self, x):
    return self.head(x)


class TestModelWithFeatureProjection(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="1_to_1",
          student_features=1,
          teacher_features=1,
      ),
      dict(
          testcase_name="1_to_5",
          student_features=1,
          teacher_features=5,
      ),
      dict(
          testcase_name="10_to_10",
          student_features=10,
          teacher_features=10,
      ),
      dict(
          testcase_name="10_to_23",
          student_features=10,
          teacher_features=23,
      ),
      dict(
          testcase_name="10,12_to_23",
          student_features=(10, 12),
          teacher_features=23,
      ),
      dict(
          testcase_name="10,12_to_23,15,19",
          student_features=(10, 12),
          teacher_features=(23, 15, 19),
      ),
      dict(
          testcase_name="10,12,13_to_23,15",
          student_features=(10, 12, 13),
          teacher_features=(23, 15),
      ),
  )
  def test_setup_models_with_feature_projection(
      self, student_features, teacher_features
  ):
    student_model = DummyModel(
        in_features=student_features, out_features=student_features
    )
    teacher_model = DummyModel(
        in_features=teacher_features, out_features=teacher_features
    )
    dummy_input_student = {"x": jnp.ones(student_features)}
    dummy_input_teacher = {"x": jnp.ones(teacher_features)}
    original_student_model_linear = student_model.linear
    original_teacher_model_linear = teacher_model.linear
    student_logits = student_model(dummy_input_student["x"])

    student_model_with_feature_projection, teacher_model = (
        projection.setup_models_with_feature_projection(
            student_model,
            teacher_model,
            nnx.LinearGeneral,
            nnx.LinearGeneral,
            dummy_input_student,
            dummy_input_teacher,
            rngs=nnx.Rngs(0),
            batch_axis=None,
        )
    )
    new_student_logits, student_features = (
        student_model_with_feature_projection(dummy_input_student["x"])
    )
    _ = teacher_model(dummy_input_teacher["x"])
    teacher_features = jnp.stack(
        jax.tree.leaves(
            sowed_module.pop_sowed_intermediate_outputs(teacher_model)
        )
    )

    self.assertIsInstance(
        student_model_with_feature_projection,
        projection.ModelWithFeatureProjection,
    )
    self.assertIsInstance(teacher_model, DummyModel)
    self.assertIs(student_model_with_feature_projection.model, student_model)
    self.assertIs(
        student_model_with_feature_projection.model.linear.wrapped_model,
        original_student_model_linear,
    )
    self.assertIs(
        teacher_model.linear.wrapped_model, original_teacher_model_linear
    )
    self.assertEqual(student_features.shape, teacher_features.shape)
    npt.assert_allclose(new_student_logits, student_logits, rtol=1e-6)

  def test_setup_projects_each_example_independently(self):
    # Two captured layers per model, batch-first outputs of shape [B, T, D].
    student_model = BatchedDummyModel(features=4)
    teacher_model = BatchedDummyModel(features=6)
    dummy_input = {"x": jnp.ones((2, 5, 4))}
    teacher_dummy_input = {"x": jnp.ones((2, 5, 6))}

    student_model_with_feature_projection, _ = (
        projection.setup_models_with_feature_projection(
            student_model,
            teacher_model,
            nnx.Linear,
            nnx.Linear,
            dummy_input,
            teacher_dummy_input,
            rngs=nnx.Rngs(0),
        )
    )

    # The projection weights must not depend on the batch size.
    self.assertEqual(
        student_model_with_feature_projection.projection_layer.kernel.shape,
        (2, 5, 4, 2, 5, 6),
    )

    x = jax.random.normal(jax.random.key(0), (2, 5, 4))
    _, features = student_model_with_feature_projection(x)
    self.assertEqual(features.shape, (2, 2, 5, 6))

    # Changing example 1 must not change the projected features of example 0.
    _, features_changed = student_model_with_feature_projection(
        x.at[1].add(3.0)
    )
    npt.assert_allclose(features_changed[:, 0], features[:, 0], rtol=1e-6)
    self.assertFalse(jnp.allclose(features_changed[:, 1], features[:, 1]))

    # Each example is projected as if it were alone in the batch, and a batch
    # size other than the dummy input's works.
    _, single = student_model_with_feature_projection(x[:1])
    npt.assert_allclose(single[:, 0], features[:, 0], rtol=1e-5, atol=1e-6)
    _, larger = student_model_with_feature_projection(
        jnp.concatenate([x, x[:1]], axis=0)
    )
    self.assertEqual(larger.shape, (2, 3, 5, 6))
    npt.assert_allclose(larger[:, :2], features, rtol=1e-5, atol=1e-6)

  @parameterized.named_parameters(
      dict(
          testcase_name="scalar_features",
          model_cls=SumDummyModel,
          layer_cls=SumHead,
          input_shape=(3,),
          batch_axis=0,
      ),
      dict(
          testcase_name="axis_too_large",
          model_cls=BatchedDummyModel,
          layer_cls=nnx.Linear,
          input_shape=(2, 5, 4),
          batch_axis=3,
      ),
      dict(
          testcase_name="axis_too_small",
          model_cls=BatchedDummyModel,
          layer_cls=nnx.Linear,
          input_shape=(2, 5, 4),
          batch_axis=-4,
      ),
  )
  def test_setup_rejects_out_of_range_batch_axis(
      self, model_cls, layer_cls, input_shape, batch_axis
  ):
    dummy_input = {"x": jnp.ones(input_shape)}
    with self.assertRaisesRegex(ValueError, f"batch_axis={batch_axis} "):
      projection.setup_models_with_feature_projection(
          model_cls(),
          model_cls(),
          layer_cls,
          layer_cls,
          dummy_input,
          dummy_input,
          rngs=nnx.Rngs(0),
          batch_axis=batch_axis,
      )

  def test_remove_feature_projection_from_models(self):
    student_model = DummyModel()
    teacher_model = DummyModel(out_features=20)
    dummy_input = {"x": jnp.ones(3)}
    original_student_model_linear = student_model.linear
    original_teacher_model_linear = teacher_model.linear
    student_model_with_feature_projection, new_teacher_model = (
        projection.setup_models_with_feature_projection(
            student_model,
            teacher_model,
            nnx.LinearGeneral,
            nnx.LinearGeneral,
            dummy_input,
            dummy_input,
            rngs=nnx.Rngs(0),
            batch_axis=None,
        )
    )

    restored_student, restored_teacher = (
        projection.remove_feature_projection_from_models(
            student_model_with_feature_projection, new_teacher_model
        )
    )

    self.assertIs(restored_student, student_model)
    self.assertIs(restored_teacher, teacher_model)
    self.assertIs(
        restored_student.linear,
        original_student_model_linear,
    )
    self.assertIs(restored_teacher.linear, original_teacher_model_linear)


if __name__ == "__main__":
  absltest.main()
