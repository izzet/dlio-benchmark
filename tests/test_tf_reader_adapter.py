from dlio_benchmark.data_loader.tf_reader_adapter import reader_dataset
import pytest


class Modern:
    def next(self, **kwargs):
        return kwargs


def test_modern_reader_retains_resume_and_knobs():
    assert reader_dataset(Modern(), read_threads=8, prefetch_size=2, resume_batches=31) == {
        'read_threads': 8, 'prefetch_size': 2, 'resume_batches': 31}


def canonical():
    cls = type('TFReaderAutotune', (), {
        '__module__': 'dlio_benchmark.reader.tf_reader_autotune',
        'next': lambda self: self})
    return cls()


def test_canonical_pipeline_called_without_modern_kwargs():
    reader = canonical()
    assert reader_dataset(reader, read_threads=4, prefetch_size=2) is reader


def test_canonical_cannot_silently_resume_optimized_pipeline():
    with pytest.raises(ValueError, match='controller-off'):
        reader_dataset(canonical(), read_threads=8, prefetch_size=2, resume_batches=31)
