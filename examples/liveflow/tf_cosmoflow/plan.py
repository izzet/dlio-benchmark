#!/usr/bin/env python3
"""Side-effect-free rendering of the fixed TF pilot arm configuration."""
import os,json,pathlib
app=pathlib.Path(os.environ['DLIO_TF_APP_ROOT']);stage=pathlib.Path(os.environ['DLIO_RUNTIME_ROOT'])
root=os.environ['RUN_DIR'];assert root.startswith('/p/lustre5/izzet/liveflow-validation/dlio-tf/')
data=os.environ.get('DATA','/p/lustre5/izzet/dlio-benchmark-test/cosmoflow_v100_tfrecord_6144_512/data')
assert data=='/p/lustre5/izzet/dlio-benchmark-test/cosmoflow_v100_tfrecord_6144_512/data'
reader=os.environ.get('EVAL_READER_CLASS','');assert reader in ['', 'dlio_benchmark.reader.tf_reader_autotune.TFReaderAutotune']
kind=os.environ.get('ARM_KIND','obs');assert kind in ['obs','loop'] and (not reader or kind=='obs')
print(json.dumps(dict(app_root=str(app),runtime=str(stage),raw_output=root,data=data,copy_data=False,
                     reader=reader or 'TFReader',nodes=16,ranks_per_node=4,epochs=3,steps_per_rank_per_epoch=49152,
                     compute_s=.00936,arm_kind=kind,window_target_s=10,lanes=64,lane_bytes=8388608,
                     canonical_next_kwargs=[] if reader else ['read_threads','prefetch_size','resume_batches'],
                     autotune_env_gate=False,identity_status='UNRESOLVED RT resize; see ORDER-AUDIT.json',
                     submission_allowed=False),indent=2))
