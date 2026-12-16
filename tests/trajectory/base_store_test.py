# Copyright 2026 Google LLC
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

"""Tests for TrajectoryStore.from_config dispatch."""

import abc
import tempfile
from typing import Generic, TypeVar

from absl.testing import absltest
from etils import epath
import pydantic
from tunix.trajectory import base_store as store_lib
from tunix.trajectory import client as client_lib
from tunix.trajectory import file_store
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing


class _CustomTrajectoryStore(
    store_lib.TrajectoryStore[trajectory_testing.CustomTrajectoryMetadata]
):
  """TrajectoryStore bound to CustomTrajectoryMetadata for tests."""


class BackendRegistrationTest(absltest.TestCase):
  """Tests which classes `__init_subclass__` puts in the backend registry."""

  def test_subclass_without_own_backend_leaves_its_base_registered(self):
    # `BACKEND` is inherited like any other class attribute, so this subclass
    # is still *visible* as "file". Registration has to key off what a class
    # declares, not what it can see: a subclass that never asked to be a
    # backend would otherwise take over "file" for the rest of the process,
    # and `from_config` would hand every caller this class instead.
    class SubclassWithoutBackend(
        file_store.FileTrajectoryStore[
            trajectory_testing.CustomTrajectoryMetadata
        ]
    ):
      pass

    self.assertEqual(SubclassWithoutBackend.BACKEND, "file")
    self.assertIs(
        store_lib.TrajectoryStore._REGISTRY["file"],
        file_store.FileTrajectoryStore,
    )

  def test_subclass_with_own_backend_registers_under_its_own_key(self):
    class SubclassWithBackend(file_store.FileTrajectoryStore):
      BACKEND = "file_registration_test"

    try:
      self.assertIs(
          store_lib.TrajectoryStore._REGISTRY["file_registration_test"],
          SubclassWithBackend,
      )
      self.assertIs(
          store_lib.TrajectoryStore._REGISTRY["file"],
          file_store.FileTrajectoryStore,
      )
    finally:
      store_lib.TrajectoryStore._REGISTRY.pop("file_registration_test", None)


class FromConfigTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.tmp_dir = epath.Path(self.enter_context(tempfile.TemporaryDirectory()))

  def _file_config(self, **overrides):
    config = {
        "backend": "file",
        "root_dir": str(self.tmp_dir),
        "run_id": "run_1",
    }
    config.update(overrides)
    return config

  def test_none_config_disables_the_store(self):
    self.assertIsNone(store_lib.TrajectoryStore.from_config(None))

  def test_from_config_with_enabled_key_raises(self):
    # A leftover "enabled": False must not silently build an active store,
    # and "enabled": True is rejected the same way so the key is gone for
    # good rather than half-supported.
    for enabled in (False, True):
      with self.subTest(enabled=enabled):
        with self.assertRaisesRegex(
            ValueError, "'enabled' key is no longer supported"
        ):
          store_lib.TrajectoryStore.from_config(
              self._file_config(enabled=enabled)
          )

  def test_file_backend_is_scoped_by_run_id(self):
    store = store_lib.TrajectoryStore.from_config(self._file_config())
    self.assertIsInstance(store, file_store.FileTrajectoryStore)
    self.assertEqual(store.root_dir, self.tmp_dir / "run_1")
    store.close()

  def test_memory_backend_needs_no_other_keys(self):
    store = store_lib.TrajectoryStore.from_config({"backend": "memory"})
    self.assertIsInstance(store, in_memory_store.InMemoryTrajectoryStore)

  def test_file_backend_rejects_explicit_attempt_reads(self):
    store = store_lib.TrajectoryStore.from_config(self._file_config())
    self.addCleanup(store.close)
    with self.assertRaisesRegex(
        NotImplementedError, "does not yet support explicit attempt reads"
    ):
      store.get_trajectories(["t_1"], attempt=1)

  def test_unknown_backend_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "Unknown Trajectory Store.*register when their module is imported",
    ):
      store_lib.TrajectoryStore.from_config({"backend": "sqlite"})

  def test_missing_backend_raises(self):
    with self.assertRaisesRegex(ValueError, "Unknown Trajectory Store"):
      store_lib.TrajectoryStore.from_config({})

  def test_file_backend_without_root_dir_raises(self):
    with self.assertRaisesRegex(ValueError, "'root_dir'"):
      store_lib.TrajectoryStore.from_config(self._file_config(root_dir=""))

  def test_file_backend_without_run_id_raises(self):
    # Optional on FileTrajectoryStore.__init__, required here: a configured
    # run is shared across processes and restarts, and run_id is what scopes
    # their common directory.
    with self.assertRaisesRegex(ValueError, "'run_id'"):
      store_lib.TrajectoryStore.from_config(self._file_config(run_id=None))

  def test_file_backend_rejects_a_run_id_that_is_not_a_path_segment(self):
    with self.assertRaisesRegex(ValueError, "unsupported characters"):
      store_lib.TrajectoryStore.from_config(self._file_config(run_id="a/b"))

  def test_two_calls_build_two_independent_stores(self):
    # Nothing here is a singleton: the guard against a second store (and, for
    # the file backend, a second writer thread) is that each process calls
    # this once and holds the result.
    config = self._file_config()
    first = store_lib.TrajectoryStore.from_config(config)
    second = store_lib.TrajectoryStore.from_config(config)
    self.assertIsNot(first, second)
    self.assertEqual(first.root_dir, second.root_dir)
    first.close()
    second.close()

  def test_custom_subclass_registers_automatically(self):
    class CustomBackend(store_lib.TrajectoryStore):
      BACKEND = "custom_test_backend"

      @classmethod
      def _from_config(cls, config):
        return cls()

      def to_config(self):
        return {
            "backend": self.BACKEND,
        }

      def get_trajectories_metadata(
          self, trajectory_ids=None, *, ignore_missing=False
      ):
        return {}

      def get_trajectories(
          self,
          trajectory_ids,
          *,
          ignore_missing=False,
          strict=True,
          attempt=None,
      ):
        del trajectory_ids, ignore_missing, strict, attempt
        return {}

      def add_step(self, step, metadata):
        pass

      def update_metadata(self, metadata):
        pass

      def flush(self):
        pass

      def close(self):
        pass

    try:
      store = store_lib.TrajectoryStore.from_config({
          "backend": "custom_test_backend",
      })
      self.assertIsInstance(store, CustomBackend)
      with self.assertRaisesRegex(
          NotImplementedError,
          "CustomBackend does not implement get_trajectories_metrics.",
      ):
        store.get_trajectories_metrics()
      with self.assertRaisesRegex(
          NotImplementedError,
          "CustomBackend does not implement update_metrics.",
      ):
        store.update_metrics("t_1", trajectory_lib.TrajectoryMetrics())
      with self.assertRaisesRegex(
          NotImplementedError,
          "CustomBackend does not implement allocate_orch_epoch.",
      ):
        store.allocate_orch_epoch()
      with self.assertRaisesRegex(
          NotImplementedError,
          "CustomBackend does not implement get_latest_orch_epoch.",
      ):
        store.get_latest_orch_epoch()
      with self.assertRaisesRegex(
          NotImplementedError,
          "CustomBackend does not implement resume_attempt.",
      ):
        store.resume_attempt(
            trajectory_lib.TrajectoryMetadata(
                trajectory_id="t_1",
                agent=trajectory_lib.Agent(name="a", version="1.0"),
            )
        )
      with self.assertRaisesRegex(
          NotImplementedError,
          "CustomBackend does not implement get_attempt_ids.",
      ):
        store.get_attempt_ids("t_1")
      with self.assertRaisesRegex(
          NotImplementedError,
          "CustomBackend does not implement get_active_written_trajectories.",
      ):
        store.get_active_written_trajectories()
    finally:
      store_lib.TrajectoryStore._REGISTRY.pop("custom_test_backend", None)

  def test_custom_store_from_config_validates_exclude_step_arrays(self):
    store = _CustomTrajectoryStore.from_config(
        self._file_config(exclude_step_arrays=["env_tokens", "scores"])
    )
    self.addCleanup(store.close)
    self.assertEqual(
        store.exclude_step_arrays, frozenset({"env_tokens", "scores"})
    )

    with self.assertRaisesRegex(ValueError, r"Unsupported.*'message'"):
      _CustomTrajectoryStore.from_config(
          self._file_config(exclude_step_arrays=["scores", "message"])
      )
    with self.assertRaisesRegex(TypeError, r"not a string"):
      _CustomTrajectoryStore.from_config(
          self._file_config(exclude_step_arrays="scores")
      )

  def test_backend_from_config_rejects_falsy_non_collection_exclusions(self):
    # Falsy non-collections (e.g. "" or False) must raise like a schema-bound
    # `_CustomTrajectoryStore.from_config` does, not silently mean "keep all".
    config = self._file_config()
    for value in ("", False):
      with self.subTest(value=value):
        with self.assertRaisesRegex(TypeError, r"collection of field names"):
          store_lib.TrajectoryStore.from_config(
              dict(config, exclude_step_arrays=value)
          )
        with self.assertRaisesRegex(TypeError, r"collection of field names"):
          _CustomTrajectoryStore.from_config(
              dict(config, exclude_step_arrays=value)
          )

  def test_backend_from_config_treats_none_exclusions_as_default(self):
    store = store_lib.TrajectoryStore.from_config(
        self._file_config(exclude_step_arrays=None)
    )
    self.addCleanup(store.close)

    self.assertEqual(store.exclude_step_arrays, frozenset())
    self.assertNotIn("exclude_step_arrays", store.to_config())

  def test_unbound_store_validates_exclude_step_arrays_on_first_write(self):
    store = store_lib.TrajectoryStore.from_config(
        self._file_config(exclude_step_arrays=["scores", "message"])
    )
    self.addCleanup(store.close)

    with self.assertRaisesRegex(
        ValueError,
        r"bound to CustomTrajectoryMetadata: Unsupported.*'message'",
    ):
      store.add_step(
          trajectory_testing.CUSTOM_ENV_STEP_0,
          trajectory_testing.CUSTOM_METADATA_1,
      )
    self.assertIsNone(store.bound_metadata_cls)

  def test_base_metadata_store_rejects_custom_exclusions_on_first_write(self):
    store = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="run_1", exclude_step_arrays=["scores"]
    )
    self.addCleanup(store.close)

    with self.assertRaisesRegex(
        ValueError, r"bound to TrajectoryMetadata: Unsupported.*'scores'"
    ):
      store.add_step(
          trajectory_testing.make_step(), trajectory_testing.make_metadata()
      )
    self.assertIsNone(store.bound_metadata_cls)

  def test_from_config_concrete_backend_rejects_mismatched_backend(self):
    with self.assertRaisesRegex(
        ValueError,
        "FileTrajectoryStore.from_config requires backend 'file', got 'memory'",
    ):
      file_store.FileTrajectoryStore.from_config({"backend": "memory"})

  def test_from_config_rejects_unhashable_backend(self):
    with self.assertRaisesRegex(ValueError, "Unknown Trajectory Store"):
      store_lib.TrajectoryStore.from_config({"backend": ["file"]})

  def test_client_exports_exact_symbols_and_registers_backends(self):
    base_symbols = {
        "ATTEMPT_EPOCH_RADIX",
        "AttemptCollisionError",
        "MetadataT",
        "ORCH_EPOCH_LIMIT",
        "TrajectoryMetadataNotFoundError",
        "TrajectoryMetricsNotFoundError",
        "TrajectoryNotFoundError",
        "TrajectoryReader",
        "TrajectoryStore",
        "TrajectoryWriter",
        "decode_attempt",
        "encode_attempt",
    }
    expected = base_symbols | {
        "FileTrajectoryStore",
        "InMemoryTrajectoryStore",
    }
    self.assertCountEqual(client_lib.__all__, expected)
    public_names = {
        name for name in vars(client_lib) if not name.startswith("_")
    }
    self.assertEqual(public_names, expected)
    for name in base_symbols:
      self.assertIs(getattr(client_lib, name), getattr(store_lib, name))
    self.assertIs(
        client_lib.FileTrajectoryStore, file_store.FileTrajectoryStore
    )
    self.assertIs(
        client_lib.InMemoryTrajectoryStore,
        in_memory_store.InMemoryTrajectoryStore,
    )
    self.assertIs(
        store_lib.TrajectoryStore._REGISTRY["file"],
        file_store.FileTrajectoryStore,
    )
    self.assertIs(
        store_lib.TrajectoryStore._REGISTRY["memory"],
        in_memory_store.InMemoryTrajectoryStore,
    )

  def test_from_config_rejects_conflicting_prebound_metadata_cls(self):
    class MetaA(trajectory_lib.TrajectoryMetadata):
      EXTENSIONS_KEY = "_conflict_meta_a_extensions"
      a_field: int = 1

    class MetaB(trajectory_lib.TrajectoryMetadata):
      EXTENSIONS_KEY = "_conflict_meta_b_extensions"
      b_field: int = 2

    created: list[store_lib.TrajectoryStore] = []

    class PreboundMetaABackend(  # pylint: disable=unused-variable
        in_memory_store.InMemoryTrajectoryStore[MetaA]
    ):
      BACKEND = "prebound_conflict_test"

      @classmethod
      def _from_config(cls, config):
        del config
        instance = cls()
        created.append(instance)
        return instance

    class MetaBStore(store_lib.TrajectoryStore[MetaB]):
      pass

    self.addCleanup(
        trajectory_lib.TrajectoryMetadata._SUBCLASS_FIELDS.pop, MetaA, None  # pylint: disable=protected-access
    )
    self.addCleanup(
        trajectory_lib.TrajectoryMetadata._SUBCLASS_FIELDS.pop, MetaB, None  # pylint: disable=protected-access
    )
    try:
      with self.assertRaisesRegex(
          TypeError,
          "bound to metadata type MetaA, which conflicts with MetaBStore"
          r" \(MetaB\)",
      ):
        MetaBStore.from_config({"backend": "prebound_conflict_test"})
      self.assertEmpty(created)
    finally:
      store_lib.TrajectoryStore._REGISTRY.pop("prebound_conflict_test", None)

  def test_from_config_instance_bound_metadata_conflict_closes_store(self):
    class MetaA(trajectory_lib.TrajectoryMetadata):
      EXTENSIONS_KEY = "_inst_conflict_a_extensions"

    class MetaB(trajectory_lib.TrajectoryMetadata):
      EXTENSIONS_KEY = "_inst_conflict_b_extensions"

    closed: list[bool] = []

    class DynamicMetaABackend(  # pylint: disable=unused-variable
        in_memory_store.InMemoryTrajectoryStore[store_lib.MetadataT]
    ):
      BACKEND = "instance_bound_conflict_test"

      @classmethod
      def _from_config(cls, config):
        del config
        return cls[MetaA]()

      def close(self):
        closed.append(True)
        super().close()

    class MetaBStore(store_lib.TrajectoryStore[MetaB]):
      pass

    self.addCleanup(
        trajectory_lib.TrajectoryMetadata._SUBCLASS_FIELDS.pop, MetaA, None  # pylint: disable=protected-access
    )
    self.addCleanup(
        trajectory_lib.TrajectoryMetadata._SUBCLASS_FIELDS.pop, MetaB, None  # pylint: disable=protected-access
    )
    try:
      with self.assertRaisesRegex(
          TypeError,
          "bound to metadata type MetaA, which conflicts with MetaBStore"
          r" \(MetaB\)",
      ):
        MetaBStore.from_config({"backend": "instance_bound_conflict_test"})
      self.assertEqual(closed, [True])
    finally:
      store_lib.TrajectoryStore._REGISTRY.pop(
          "instance_bound_conflict_test", None
      )

  def test_from_config_empty_backend_attribute_dispatches_normally(self):
    class EmptyBackendStore(store_lib.TrajectoryStore):
      BACKEND = ""

    opened = EmptyBackendStore.from_config({"backend": "memory"})
    self.assertIsInstance(opened, in_memory_store.InMemoryTrajectoryStore)

  def test_from_config_unregistered_concrete_subclass_returns_self(self):
    class CustomMemoryStore(
        in_memory_store.InMemoryTrajectoryStore[
            trajectory_testing.CustomTrajectoryMetadata
        ]
    ):
      pass

    opened = CustomMemoryStore.from_config({"backend": "memory"})
    self.assertIsInstance(opened, CustomMemoryStore)
    self.assertIs(
        opened.bound_metadata_cls, trajectory_testing.CustomTrajectoryMetadata
    )
    self.assertIs(
        store_lib.TrajectoryStore._REGISTRY["memory"],
        in_memory_store.InMemoryTrajectoryStore,
    )
    round_tripped = type(opened).from_config(opened.to_config())
    self.assertIsInstance(round_tripped, CustomMemoryStore)

  def test_from_config_abstract_subclass_of_concrete_backend_raises_type_error(
      self,
  ):
    class IncompleteMemoryStore(in_memory_store.InMemoryTrajectoryStore):

      @abc.abstractmethod
      def flush_custom(self) -> None:
        """Requires subclasses to implement custom flushing."""

    with self.assertRaisesRegex(TypeError, "abstract class"):
      IncompleteMemoryStore.from_config({"backend": "memory"})

  def test_from_config_abstract_without_from_config_raises_type_error(self):
    class UnboundAbstractBackend(store_lib.TrajectoryStore):
      BACKEND = "unbound_abstract_backend_test"

    class BoundAbstractBackend(
        store_lib.TrajectoryStore[trajectory_testing.CustomTrajectoryMetadata]
    ):
      BACKEND = "bound_abstract_backend_test"

    try:
      for cls in (UnboundAbstractBackend, BoundAbstractBackend):
        with self.subTest(cls=cls.__name__):
          with self.assertRaisesRegex(TypeError, "abstract class"):
            cls.from_config({"backend": cls.BACKEND})
          with self.assertRaisesRegex(TypeError, "abstract class"):
            store_lib.TrajectoryStore.from_config({"backend": cls.BACKEND})
    finally:
      store_lib.TrajectoryStore._REGISTRY.pop(
          "unbound_abstract_backend_test", None
      )
      store_lib.TrajectoryStore._REGISTRY.pop(
          "bound_abstract_backend_test", None
      )

  def test_rehydrate_metadata_validation_failure_leaves_store_unbound(self):
    class StrictIntMeta(trajectory_lib.TrajectoryMetadata):
      EXTENSIONS_KEY = "_strict_int_rehydrate_extensions"
      strict_count: int = 0

    self.addCleanup(
        trajectory_lib.TrajectoryMetadata._SUBCLASS_FIELDS.pop,  # pylint: disable=protected-access
        StrictIntMeta,
        None,
    )
    writer = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="bad_rehydrate"
    )
    writer.update_metadata(
        trajectory_lib.TrajectoryMetadata(
            trajectory_id="t_bad",
            agent=trajectory_lib.Agent(name="a", version="1.0"),
            extra={StrictIntMeta.EXTENSIONS_KEY: {"strict_count": "invalid"}},
        )
    )
    writer.close()

    reader = file_store.FileTrajectoryStore(
        root_dir=self.tmp_dir, run_id="bad_rehydrate"
    )
    self.addCleanup(reader.close)
    with self.assertRaises(pydantic.ValidationError):
      reader.get_trajectories_metadata(["t_bad"])
    self.assertIsNone(reader.bound_metadata_cls)

  def test_bound_metadata_cls_property_reports_bound_metadata_class(self):
    file_s = _CustomTrajectoryStore.from_config(self._file_config())
    self.assertIs(
        file_s.bound_metadata_cls, trajectory_testing.CustomTrajectoryMetadata
    )
    file_s.close()

    mem_s = _CustomTrajectoryStore.from_config({"backend": "memory"})
    self.assertIs(
        mem_s.bound_metadata_cls, trajectory_testing.CustomTrajectoryMetadata
    )

    subscripted_mem = in_memory_store.InMemoryTrajectoryStore[
        trajectory_testing.CustomTrajectoryMetadata
    ]()
    self.assertIs(
        subscripted_mem.bound_metadata_cls,
        trajectory_testing.CustomTrajectoryMetadata,
    )

    unbound_mem = in_memory_store.InMemoryTrajectoryStore()
    self.assertIsNone(unbound_mem.bound_metadata_cls)

    base_meta_mem = in_memory_store.InMemoryTrajectoryStore[
        trajectory_lib.TrajectoryMetadata
    ]()
    self.assertIs(
        base_meta_mem.bound_metadata_cls, trajectory_lib.TrajectoryMetadata
    )


class GenericTypeParametersTest(absltest.TestCase):
  """Tests that TrajectoryStore and backends preserve generic type parameters without Generic."""

  def test_classes_inherit_parameters_without_explicit_generic(self) -> None:
    """Verifies that Python typing automatically discovers MetadataT."""
    self.assertLen(store_lib.TrajectoryStore.__parameters__, 1)
    self.assertLen(in_memory_store.InMemoryTrajectoryStore.__parameters__, 1)
    self.assertLen(file_store.FileTrajectoryStore.__parameters__, 1)

    self.assertEqual(
        store_lib.TrajectoryStore.__parameters__,
        (store_lib.MetadataT,),
    )
    self.assertEqual(
        in_memory_store.InMemoryTrajectoryStore.__parameters__,
        (in_memory_store.MetadataT,),
    )
    self.assertEqual(
        file_store.FileTrajectoryStore.__parameters__,
        (file_store.MetadataT,),
    )

  def test_classes_are_runtime_subscriptable(self) -> None:
    """Verifies that classes are subscriptable with concrete models at runtime."""
    subscripted_store = store_lib.TrajectoryStore[
        trajectory_testing.CustomTrajectoryMetadata
    ]
    subscripted_mem = in_memory_store.InMemoryTrajectoryStore[
        trajectory_testing.CustomTrajectoryMetadata
    ]
    subscripted_file = file_store.FileTrajectoryStore[
        trajectory_testing.CustomTrajectoryMetadata
    ]
    self.assertIsNotNone(subscripted_store)
    self.assertIsNotNone(subscripted_mem)
    self.assertIsNotNone(subscripted_file)

  def test_instances_satisfy_protocols_and_abc(self) -> None:
    """Verifies protocol and ABC conformance on instantiated instances."""
    mem = in_memory_store.InMemoryTrajectoryStore()
    self.assertIsInstance(mem, store_lib.TrajectoryStore)
    self.assertIsInstance(mem, store_lib.TrajectoryReader)
    self.assertIsInstance(mem, store_lib.TrajectoryWriter)

    tmp_dir = self.create_tempdir().full_path
    f_store = file_store.FileTrajectoryStore(root_dir=tmp_dir)
    self.assertIsInstance(f_store, store_lib.TrajectoryStore)
    self.assertIsInstance(f_store, store_lib.TrajectoryReader)
    self.assertIsInstance(f_store, store_lib.TrajectoryWriter)
    f_store.close()

  def test_trajectory_metrics_not_found_error(self) -> None:
    """Verifies TrajectoryMetricsNotFoundError attributes and string representation."""
    err = store_lib.TrajectoryMetricsNotFoundError("t1")
    self.assertEqual(err.trajectory_id, "t1")
    self.assertIn("t1", str(err))
    self.assertIsInstance(err, KeyError)

  def test_base_trajectory_store_unimplemented_metrics_methods_raise(
      self,
  ) -> None:
    """Verifies that TrajectoryStore base methods raise NotImplementedError."""

    class MinimalStore(
        store_lib.TrajectoryStore[trajectory_lib.TrajectoryMetadata]
    ):
      BACKEND = "minimal"

      @classmethod
      def _from_config(cls, config):
        return cls()

      def to_config(self):
        return {"backend": "minimal"}

      def get_trajectories_metadata(
          self, trajectory_ids=None, *, ignore_missing=False
      ):
        return {}

      def get_trajectories(
          self,
          trajectory_ids,
          *,
          ignore_missing=False,
          strict=True,
          attempt=None,
      ):
        del trajectory_ids, ignore_missing, strict, attempt
        return {}

      def add_step(self, step, metadata):
        pass

      def update_metadata(self, metadata):
        pass

      def flush(self):
        pass

      def close(self):
        pass

    try:
      s = MinimalStore()
      with self.assertRaises(NotImplementedError):
        s.update_metrics("t1", trajectory_lib.TrajectoryMetrics(extra={}))
      with self.assertRaises(NotImplementedError):
        s.get_trajectories_metrics()
    finally:
      store_lib.TrajectoryStore._REGISTRY.pop("minimal", None)

  def test_subclassing_closes_type_parameters(self) -> None:
    """Verifies that concrete subclassing binds and closes type parameters."""

    class ConcreteFileStore(
        file_store.FileTrajectoryStore[
            trajectory_testing.CustomTrajectoryMetadata
        ]
    ):
      pass

    self.assertEmpty(ConcreteFileStore.__parameters__)
    tmp_dir = self.create_tempdir().full_path
    c_store = ConcreteFileStore(root_dir=tmp_dir)
    self.assertIsInstance(c_store, store_lib.TrajectoryStore)
    with self.assertRaisesRegex(
        TypeError,
        "ConcreteFileStore is bound to metadata type CustomTrajectoryMetadata,"
        " got TrajectoryMetadata",
    ):
      c_store.update_metadata(
          trajectory_lib.TrajectoryMetadata(
              trajectory_id="t_1",
              agent=trajectory_lib.Agent(name="a", version="1.0"),
          )
      )
    c_store.close()

  def test_subscripted_store_binds_metadata_type_on_first_write(self) -> None:
    """Verifies that Store[MetadataT]() rejects mismatched metadata on first write."""
    mem = in_memory_store.InMemoryTrajectoryStore[
        trajectory_testing.CustomTrajectoryMetadata
    ]()
    with self.assertRaisesRegex(
        TypeError,
        "InMemoryTrajectoryStore is bound to metadata type"
        " CustomTrajectoryMetadata, got TrajectoryMetadata",
    ):
      mem.update_metadata(
          trajectory_lib.TrajectoryMetadata(
              trajectory_id="t_1",
              agent=trajectory_lib.Agent(name="a", version="1.0"),
          )
      )

  def test_subscripted_store_binds_metadata_type_on_read(self) -> None:
    """Verifies that Store[MetadataT]() rejects mismatched metadata on read."""
    tmp_dir = self.create_tempdir().full_path
    writer = file_store.FileTrajectoryStore(root_dir=tmp_dir)
    writer.add_step(
        trajectory_lib.Step(
            step_id=1, source=trajectory_lib.Source.AGENT, message="step"
        ),
        trajectory_lib.TrajectoryMetadata(
            trajectory_id="t_1",
            agent=trajectory_lib.Agent(name="a", version="1.0"),
        ),
    )
    writer.close()

    reader = file_store.FileTrajectoryStore[
        trajectory_testing.CustomTrajectoryMetadata
    ](root_dir=tmp_dir)
    try:
      with self.assertRaisesRegex(
          TypeError,
          "FileTrajectoryStore is bound to metadata type"
          " CustomTrajectoryMetadata, got TrajectoryMetadata",
      ):
        reader.get_trajectories_metadata(["t_1"])
      with self.assertRaisesRegex(
          TypeError,
          "FileTrajectoryStore is bound to metadata type"
          " CustomTrajectoryMetadata, got TrajectoryMetadata",
      ):
        reader.get_trajectories(["t_1"])
    finally:
      reader.close()

  def test_multi_level_store_subclass_inherits_bound_metadata_cls(self) -> None:
    """Verifies that a subclass of a bound store subclass inherits _metadata_cls."""

    class BaseCustomStore(
        in_memory_store.InMemoryTrajectoryStore[
            trajectory_testing.CustomTrajectoryMetadata
        ]
    ):
      pass

    class DerivedCustomStore(BaseCustomStore):
      pass

    derived = DerivedCustomStore()
    derived.update_metadata(
        trajectory_testing.CustomTrajectoryMetadata(
            trajectory_id="t_1",
            agent=trajectory_lib.Agent(name="a", version="1.0"),
        )
    )
    with self.assertRaisesRegex(
        TypeError,
        "DerivedCustomStore is bound to metadata type"
        " CustomTrajectoryMetadata, got TrajectoryMetadata",
    ):
      derived.update_metadata(
          trajectory_lib.TrajectoryMetadata(
              trajectory_id="t_2",
              agent=trajectory_lib.Agent(name="a", version="1.0"),
          )
      )

  def test_multiple_inheritance_with_unrelated_generic_base(self) -> None:
    """Verifies unrelated generic bases do not shadow the store's MetadataT."""
    other_t = TypeVar("other_t")

    class UnrelatedGenericMixin(Generic[other_t]):
      pass

    class MixedStore(
        UnrelatedGenericMixin[trajectory_lib.TrajectoryMetadata],
        in_memory_store.InMemoryTrajectoryStore[
            trajectory_testing.CustomTrajectoryMetadata
        ],
    ):
      pass

    self.assertIs(
        MixedStore._metadata_cls,
        trajectory_testing.CustomTrajectoryMetadata,
    )
    store = MixedStore()
    with self.assertRaisesRegex(
        TypeError,
        "MixedStore is bound to metadata type CustomTrajectoryMetadata,"
        " got TrajectoryMetadata",
    ):
      store.update_metadata(
          trajectory_lib.TrajectoryMetadata(
              trajectory_id="t_1",
              agent=trajectory_lib.Agent(name="a", version="1.0"),
          )
      )

  def test_multiple_inheritance_with_multi_parameter_generic_store(
      self,
  ) -> None:
    """Verifies _extract_metadata_cls resolves MetadataT across multiple type params."""
    aux_t = TypeVar("aux_t")
    meta_t = TypeVar("meta_t", bound=trajectory_lib.TrajectoryMetadata)

    class MultiParamStore(
        Generic[aux_t, meta_t],
        in_memory_store.InMemoryTrajectoryStore[meta_t],
    ):
      pass

    class ConcreteMultiParamStore(
        MultiParamStore[int, trajectory_testing.CustomTrajectoryMetadata]
    ):
      pass

    self.assertIs(
        ConcreteMultiParamStore._metadata_cls,
        trajectory_testing.CustomTrajectoryMetadata,
    )

    alias_instance = MultiParamStore[
        str, trajectory_testing.CustomTrajectoryMetadata
    ]()
    with self.assertRaisesRegex(
        TypeError,
        "MultiParamStore is bound to metadata type CustomTrajectoryMetadata,"
        " got TrajectoryMetadata",
    ):
      alias_instance.update_metadata(
          trajectory_lib.TrajectoryMetadata(
              trajectory_id="t_1",
              agent=trajectory_lib.Agent(name="a", version="1.0"),
          )
      )

  def test_multiple_inheritance_combining_backend_and_custom_store(
      self,
  ) -> None:
    """Verifies multiple inheritance with a non-alias bound store base."""

    class CustomInMemoryStore(
        in_memory_store.InMemoryTrajectoryStore,
        _CustomTrajectoryStore,
    ):
      pass

    self.assertIs(
        CustomInMemoryStore._metadata_cls,
        trajectory_testing.CustomTrajectoryMetadata,
    )

  def test_multiple_inheritance_conflicting_metadata_types_raises(self) -> None:
    """Verifies conflicting TrajectoryMetadata bases raise TypeError."""
    with self.assertRaisesRegex(
        TypeError,
        "Conflicting TrajectoryMetadata types in ConflictingStore:"
        " CustomTrajectoryMetadata, TrajectoryMetadata",
    ):

      class ConflictingStore(  # pylint: disable=unused-variable
          in_memory_store.InMemoryTrajectoryStore[
              trajectory_lib.TrajectoryMetadata
          ],
          _CustomTrajectoryStore,
      ):
        pass

  def test_separate_unparameterized_store_instances_bind_independently(
      self,
  ) -> None:
    """Verifies instance-level metadata binding does not mutate class defaults."""
    store_a = in_memory_store.InMemoryTrajectoryStore()
    store_b = in_memory_store.InMemoryTrajectoryStore()

    store_a.update_metadata(
        trajectory_testing.CustomTrajectoryMetadata(
            trajectory_id="t_1",
            agent=trajectory_lib.Agent(name="a", version="1.0"),
        )
    )
    store_b.update_metadata(
        trajectory_lib.TrajectoryMetadata(
            trajectory_id="t_2",
            agent=trajectory_lib.Agent(name="a", version="1.0"),
        )
    )
    self.assertIsNone(in_memory_store.InMemoryTrajectoryStore._metadata_cls)
    self.assertLen(store_a.get_trajectories_metadata(), 1)
    self.assertLen(store_b.get_trajectories_metadata(), 1)

  def test_bound_store_rehydrates_its_bound_metadata_type_on_field_tie(
      self,
  ) -> None:
    """Verifies a bound store resolves its own MetadataT when two subclasses share field names."""

    class DuplicateMetaA(trajectory_lib.TrajectoryMetadata):
      EXTENSIONS_KEY = "_dup_extensions"
      shared_metric: int = 1

    class DuplicateMetaB(trajectory_lib.TrajectoryMetadata):
      EXTENSIONS_KEY = "_dup_extensions"
      shared_metric: int = 2

    self.addCleanup(
        trajectory_lib.TrajectoryMetadata._SUBCLASS_FIELDS.pop,  # pylint: disable=protected-access
        DuplicateMetaA,
        None,
    )
    self.addCleanup(
        trajectory_lib.TrajectoryMetadata._SUBCLASS_FIELDS.pop,  # pylint: disable=protected-access
        DuplicateMetaB,
        None,
    )
    self.assertIn(
        DuplicateMetaA,
        trajectory_lib.TrajectoryMetadata._SUBCLASS_FIELDS,  # pylint: disable=protected-access
    )
    tmp_dir = self.create_tempdir().full_path
    writer = file_store.FileTrajectoryStore[DuplicateMetaB](root_dir=tmp_dir)
    writer.update_metadata(
        DuplicateMetaB(
            trajectory_id="t_tie",
            agent=trajectory_lib.Agent(name="a", version="1.0"),
            shared_metric=7,
        )
    )
    writer.close()

    reader = file_store.FileTrajectoryStore[DuplicateMetaB](root_dir=tmp_dir)
    try:
      metas = reader.get_trajectories_metadata(["t_tie"])
      self.assertLen(metas, 1)
      self.assertIs(type(metas["t_tie"]), DuplicateMetaB)
      self.assertEqual(metas["t_tie"].shared_metric, 7)
    finally:
      reader.close()


class ExceptionsTest(absltest.TestCase):

  def test_trajectory_not_found_error(self):
    err = store_lib.TrajectoryNotFoundError("t_123")
    self.assertEqual(err.trajectory_id, "t_123")
    self.assertIn("t_123", str(err))

  def test_trajectory_metadata_not_found_error(self):
    err = store_lib.TrajectoryMetadataNotFoundError("t_456")
    self.assertEqual(err.trajectory_id, "t_456")
    self.assertIn("t_456", str(err))

  def test_trajectory_metrics_not_found_error(self):
    err = store_lib.TrajectoryMetricsNotFoundError("t_789")
    self.assertEqual(err.trajectory_id, "t_789")
    self.assertIn("t_789", str(err))


if __name__ == "__main__":
  absltest.main()
