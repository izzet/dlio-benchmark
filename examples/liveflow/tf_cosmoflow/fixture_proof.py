#!/usr/bin/env python3
"""Fixture proof: per-rank epoch sample SET and COUNT preserved for every arm and for LF with deferred RT.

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
    def seq_rank(rank, **kw):
        args.my_rank = rank
        return sequence(**kw)
    def exp(rank):
        return {f * 8 + j for f in range(rank, 64, 4) for j in range(8)}
    def lf_epoch(rank, rt, moves):
        """LF epoch: RT held; CT moves at consumed counts, each rebuild resumes after the prefix."""
        out, ct, done = [], 1, 0
        for n, new_ct in moves:
            out += seq_rank(rank, rt=rt, ct=ct, resume=done)[:n - done]
            done, ct = n, new_ct
        out += seq_rank(rank, rt=rt, ct=ct, resume=done)
        return out
    rows, ok = [], True
    for rank in range(4):
        e = exp(rank)
        arms = {
            'original_rt4': seq_rank(rank, rt=4),
            'static_rt64_ct192': seq_rank(rank, rt=64, ct=192),
            'canonical_autotune': seq_rank(rank, auto=True),
            'lf_e1_rt4_ct_moves_8_31': lf_epoch(rank, 4, [(8, 4), (31, 8)]),
            'lf_e2_rt8_deferred_applied': seq_rank(rank, rt=8, ct=4),
            'lf_e3_rt12_ct_move_20': lf_epoch(rank, 12, [(20, 4)]),
        }
        for name, v in arms.items():
            good = set(v) == e and len(v) == len(e)
            ok &= good
            rows.append(dict(rank=rank, arm=name, count=len(v), expected=len(e), set_ok=set(v) == e,
                             duplicates=len(v) - len(set(v)), pass_=good))
    result = dict(status='PASS' if ok else 'FAIL', tensorflow=tf.__version__, rows=rows,
                  scope='Untimed synthetic fixture, 64 files, 4 ranks; reader operators unchanged; identity parse callback probe-only. RT moves are applied only at epoch starts; CT/PF rebuilds resume at RT unchanged.')
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(result['status'], sum(r['pass_'] for r in rows), '/', len(rows))
