"""Aggregate read-back of real verification outputs; never edits gate results."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import unittest
from .config import WM_STATE_DIM, WM_REP_DIM, WM_ACTION_DIM, atomic_json,output_path,ABI_ID,ABI_SHA,disk_guard
from .train import source_digest


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    a=p.parse_args()
    out=output_path(a.output)
    from .tests import ContractTests
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
    tested=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'tests-phase2.log').write_text(stream.getvalue())
    checks=dict(tests=tested.wasSuccessful())
    reference=json.loads((out/'reference_receipt.json').read_text())
    benchmark=json.loads((out/'throughput_receipt.json').read_text())
    digest=source_digest()
    checks['reference']=reference['passed'] and reference['source_digest']==digest
    checks['throughput']=benchmark['passed'] and benchmark.get('production_config',False) and benchmark['source_digest']==digest
    convergence=json.loads((out/'convergence_receipt.json').read_text())
    checks['convergence']=convergence['passed'] and convergence['source_digest']==digest and convergence['updates']>=2000 and all(convergence['checks'].get(k,False) for k in ('production_config','moving_2000_below_42','moving_monotonic','400_pooled'))
    checks['convergence_metrics']=all(
        convergence['evaluation'][key]['after']<.8*convergence['evaluation'][key]['before']
        for key in ('pos_mean_mm','ori_mean_deg')) and (
        convergence['after']['suites']['dev_full']['ori_mean_deg']<
        convergence['before']['suites']['dev_full']['ori_mean_deg'])
    rsi=json.loads((out/'rsi_receipt.json').read_text())
    checks['rsi']=rsi['passed'] and rsi['samples']>=512 and rsi['reset_crashes']==0 and rsi['source_digest']==digest
    for name in ('cpu','cuda-0'):
        zero=json.loads((out/f'zero-base-{name}.json').read_text())
        checks[f'zero_base_{name}']=zero['passed'] and zero['source_digest']==digest
    devices={}
    for name in ('cpu','cuda'):
        path=out/f'phase2-final-{name}/device_receipt.json'
        r=json.loads(path.read_text())
        checks[name]=bool(r['component_checks_passed'] and r['source_digest']==digest
            and min(r['optimizer_updates'].values())>=10 and r['evaluation']['steps']>=2000
            and r['checkpoint']['onnx']['max_action_diff']<1e-6
            and r['input_stream_dims']==[60,64,60,18] and r['decoder_input']==202 and r['action_dim']==21
            and (r['wm_state_dim'],r['wm_rep_dim'],r['wm_action_dim'])==(WM_STATE_DIM,WM_REP_DIM,WM_ACTION_DIM)
            and r['sigterm']['exit_code']==0 and r['sigterm']['state']=='stopped'
            and r['metrics_last']['main_encoder_grad_norm']>1e-6
            and all(x['passed'] for x in r['initial_rsi']))
        devices[name]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            optimizer_updates=r['optimizer_updates'],chain_encoder_gradient_norm=r['chain_encoder_gradient_norm'],
            main_encoder_gradient_norm=r['metrics_last']['main_encoder_grad_norm'],
            onnx_max_action_diff=r['checkpoint']['onnx']['max_action_diff'])
    receipt=dict(passed=all(checks.values()),production_ready=all(checks.values()),checks=checks,
        source_digest=digest,abi_id=ABI_ID,abi_sha256=ABI_SHA,tests_run=tested.testsRun,
        receipt_sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in
            ('reference_receipt.json','throughput_receipt.json','convergence_receipt.json','rsi_receipt.json','zero-base-cpu.json','zero-base-cuda-0.json')},
        tests_failures=len(tested.failures),tests_errors=len(tested.errors),devices=devices,
        reference_receipt=str(out/'reference_receipt.json'),throughput_receipt=str(out/'throughput_receipt.json'),
        free_disk_bytes=disk_guard(out),
        scope='Simulation training preflight only, not evidence of convergence or hardware readiness. Reset-only wrist IK refines approximate native retarget seeds; original goals and q_ref labels are unchanged.')
    atomic_json(out/'smoke_receipt.json',receipt)
    print(json.dumps(receipt,indent=2))
    return 0 if receipt['passed'] else 2

if __name__=='__main__':
    raise SystemExit(main())
