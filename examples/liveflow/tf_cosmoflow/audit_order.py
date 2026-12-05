#!/usr/bin/env python3
"""Untimed CPU fixture audit of shipped TF operator order and LF resume.

No production dataset is opened. The parse callback returns the fixture record
identity instead of DLIO's constant synthetic tensor, solely in this probe.
Reader source and operator construction are executed unchanged.
"""
import argparse, contextlib, hashlib, json, logging, os, pathlib, runpy, sys, tempfile, types
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
import numpy as np
import tensorflow as tf


def module(name, **attributes):
    obj = types.ModuleType(name)
    obj.__dict__.update(attributes)
    sys.modules[name] = obj
    return obj


class Profile:
    def __init__(self, *a): pass
    @staticmethod
    def log(fn): return fn
    log_init = log


class Shuffle:
    OFF = 0
    SEED = 1


ap = argparse.ArgumentParser()
ap.add_argument('--app', type=pathlib.Path, required=True)
ap.add_argument('--output', type=pathlib.Path, required=True)
a = ap.parse_args()
with tempfile.TemporaryDirectory(prefix='tf-order-', dir='/var/tmp') as tmp:
    paths = []
    for f in range(64):
        path = pathlib.Path(tmp) / f'{f:04}.tfrecord'
        with tf.io.TFRecordWriter(str(path)) as writer:
            for j in range(8):
                identity = f * 8 + j
                ex = tf.train.Example(features=tf.train.Features(feature={
                    'image': tf.train.Feature(bytes_list=tf.train.BytesList(value=[identity.to_bytes(8, 'little')])),
                    'size': tf.train.Feature(int64_list=tf.train.Int64List(value=[8]))}))
                writer.write(ex.SerializeToString())
        paths.append(str(path))
    args = types.SimpleNamespace(resized_image=np.zeros(8, dtype=np.uint8), comm_size=4, my_rank=0,
                                 transfer_size=0, sample_shuffle=Shuffle.SEED, shuffle_size=2, seed=1234,
                                 num_samples_per_file=8, epochs=3, computation_threads=1)
    class FormatReader:
        def __init__(self, dataset_type, thread_index):
            self._args = args; self._file_list = paths; self.thread_index = thread_index
            self.batch_size = 1; self.logger = logging.getLogger('order-audit')
    module('dlio_benchmark.common.constants', MODULE_DATA_READER='reader')
    module('dlio_benchmark.common.enumerations', Shuffle=Shuffle)
    module('dlio_benchmark.reader.reader_handler', FormatReader=FormatReader)
    module('dlio_benchmark.utils.utility', utcnow=lambda: '', Profile=Profile,
           maybe_inject_fetch_delay=lambda *a, **k: None,
           dft_ai=types.SimpleNamespace(data=types.SimpleNamespace(derive=lambda *a: contextlib.nullcontext())))
    def parse_identity(serialized):
        features = {'image': tf.io.FixedLenFeature([], tf.string), 'size': tf.io.FixedLenFeature([], tf.int64)}
        parsed = tf.io.parse_example(serialized=serialized, features=features)
        return tf.io.decode_raw(parsed['image'][0], tf.uint8)
    fixed = runpy.run_path(str(a.app / 'dlio_benchmark/reader/tf_reader.py'))['TFReader']
    canonical = runpy.run_path(str(a.app / 'dlio_benchmark/reader/tf_reader_autotune.py'))['TFReaderAutotune']
    def sequence(rt=4, ct=1, resume=0, auto=False):
        args.computation_threads = ct
        reader = (canonical if auto else fixed)(None, -1, 1)
        reader._parse_image = parse_identity
        ds = reader.next() if auto else reader.next(read_threads=rt, prefetch_size=2, resume_batches=resume)
        # Bound probe-only CPU resources; no timing or native AUTOTUNE budget claim.
        options = tf.data.Options(); options.threading.private_threadpool_size = 4
        options.threading.max_intra_op_parallelism = 1
        ds = ds.with_options(options).take(128 - resume)
        return [int.from_bytes(np.asarray(v[0]).tobytes(), 'little') for v in ds]
    sequences = {'original_rt4': sequence(), 'static_rt64_ct192': sequence(64, 192),
                 'canonical_autotune': sequence(auto=True), 'rt8': sequence(8), 'rt12': sequence(12)}
    original = sequences['original_rt4']; expected = set(range(0, 512, 32))
    # All files of rank0 are 0,4,...60, each carrying8 consecutive identities.
    expected = {f * 8 + j for f in range(0, 64, 4) for j in range(8)}
    checks = {k: dict(samples=len(v),exact_expected_set=set(v)==expected,
                      duplicate_count=len(v)-len(set(v)),same_order_as_original=v==original,
                      sha256=hashlib.sha256(json.dumps(v).encode()).hexdigest()) for k,v in sequences.items()}
    resumes=[]
    for n in [8, 31, 64]:
        resumed=original[:n]+sequence(8,resume=n)
        resumes.append(dict(apply_after=n,old_rt=4,new_rt=8,expected_set_preserved=set(resumed)==expected,
                            same_original_order=resumed==original,duplicates=len(resumed)-len(set(resumed)),
                            missing_ids=sorted(expected-set(resumed)),duplicate_ids=sorted({v for v in resumed if resumed.count(v)>1})))
    result=dict(status='PASS' if all(v['exact_expected_set'] for v in checks.values()) and all(v['expected_set_preserved'] for v in resumes) else 'IDENTITY FAILURE',
                tensorflow=tf.__version__,reader_hashes={n:hashlib.sha256((a.app/'dlio_benchmark/reader'/n).read_bytes()).hexdigest() for n in ['tf_reader.py','tf_reader_autotune.py']},
                checks=checks,resizes=resumes,sequences=sequences,
                scope='Untimed synthetic64-file CPU fixture,4 shards/rank0. Actual reader operator code; probe-only identity parse callback and bounded4-thread pool. Does not establish native full-data order or AUTOTUNE timing. No production dataset reads/copies.')
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sequences'},indent=2))
