"""Keep the shipped AUTOTUNE reader API separate from the tunable TF reader."""

CANONICAL_READER = "dlio_benchmark.reader.tf_reader_autotune.TFReaderAutotune"


def reader_dataset(reader, *, read_threads, prefetch_size, resume_batches=0):
    name = type(reader).__module__ + "." + type(reader).__name__
    if name == CANONICAL_READER:
        if resume_batches:
            raise ValueError("Canonical AUTOTUNE is controller-off and cannot resume a resized reader")
        return reader.next()
    return reader.next(read_threads=read_threads, prefetch_size=prefetch_size,
                       resume_batches=resume_batches)
