"""Explicit one-task hard-wall supervisor; no scheduler and no shell commands.

Linux: the child starts a new session; timeout kills only that child's process
group. Windows production supervision is intentionally unsupported; a no-child-
spawning synthetic selftest exercises direct-child completion/timeout/logs only.
No protocol, hyperparameter, data, input configuration or retry is changed.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .data import canonical_hash,file_sha256
from .permissions import require_execution

HARD_TIMEOUT_SECONDS=7200.
_PACKAGE=Path(__file__).resolve().parent
_MODULES={'revision_benchmark_v3.ablation_runner','revision_benchmark_v3.controlled_efficiency'}


def _option(values,name):
    found=[]
    for index,item in enumerate(values):
        if item==name:
            if index+1>=len(values) or values[index+1].startswith('--'):raise ValueError('Missing value for '+name)
            found.append(values[index+1])
        elif item.startswith(name+'='):found.append(item.split('=',1)[1])
    if len(found)!=1:raise ValueError('Require exactly one '+name)
    return found[0]


def _argv(argv,*,synthetic_selftest):
    if not isinstance(argv,(list,tuple)) or len(argv)<4 or any(not isinstance(v,str) or not v or '\0' in v for v in argv):
        raise ValueError('argv must be a nonempty list of literal strings; shell text is unsupported')
    argv=list(argv)
    if Path(argv[0]).resolve()!=Path(sys.executable).resolve():
        raise ValueError('Use this interpreter by absolute path; arbitrary executables/PATH dispatch are forbidden')
    index=1
    flags=[]
    while index<len(argv) and argv[index] in ('-B','-u'):
        flags.append(argv[index]);index+=1
    if len(set(flags))!=len(flags) or argv[index:index+1]!=['-m'] or index+1>=len(argv):
        raise ValueError('Only python [-B] [-u] -m the approved package module is allowed')
    module=argv[index+1];arguments=argv[index+2:]
    if synthetic_selftest:
        if module!='revision_benchmark_v3.supervise' or _option(arguments,'--synthetic-child') not in ('normal','timeout','oom') or len(arguments)!=4:
            raise ValueError('Selftest allows only this inert no-grandchild synthetic child')
    else:
        if module not in _MODULES:raise ValueError('Module is outside the posterior task whitelist')
        operation=_option(arguments,'--operation')
        if module.endswith('controlled_efficiency') and operation!='posterior':
            raise ValueError('Only controlled_efficiency --operation posterior is supervised here')
        if module.endswith('ablation_runner') and operation not in ('curvature','curvature_weight','W05','posterior_precision'):
            raise ValueError('Only explicit posterior/curvature ablation operations are allowed')
    return argv,module,arguments


def _source_bindings(expected,module,*,synthetic_selftest):
    if not isinstance(expected,dict) or not expected:raise ValueError('Explicit source-file SHA bindings are required')
    required={'supervise.py'} if synthetic_selftest else {'supervise.py','permissions.py','resource_guard.py','curvature.py',module.rsplit('.',1)[1]+'.py'}
    if not required<=set(expected):raise ValueError('Source bindings omit a required supervisor/posterior module')
    actual={}
    for name,digest in expected.items():
        path=(_PACKAGE/name).resolve()
        try:path.relative_to(_PACKAGE)
        except ValueError:raise ValueError('Source paths must remain inside the package')
        if not path.is_file() or file_sha256(path)!=digest:raise ValueError('Bound source file changed: '+name)
        actual[name]=digest
    return actual


def _write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def supervise_task(argv,output_dir,*,source_config_path,source_config_sha256,source_hashes,
                   timeout_s=HARD_TIMEOUT_SECONDS,synthetic_selftest=False):
    """Run exactly one already-bound argv. No command mutation, retry or queue.

    The argv --output must be a new directory inside output_dir. Source config
    SHA means literal file SHA256. Production always enforces exactly 7200s.
    Returns an NA receipt for timeout/resource failure, preserving original logs.
    """
    argv,module,arguments=_argv(argv,synthetic_selftest=synthetic_selftest)
    timeout=float(timeout_s)
    if not 0<timeout<=HARD_TIMEOUT_SECONDS or (not synthetic_selftest and timeout!=HARD_TIMEOUT_SECONDS):
        raise ValueError('Production hard timeout is 7200 seconds; only selftests may shorten it')
    config_path=Path(source_config_path).resolve()
    if file_sha256(config_path)!=source_config_sha256:raise ValueError('Source configuration SHA mismatch')
    config=json.loads(config_path.read_text(encoding='utf-8'))
    sources=_source_bindings(source_hashes,module,synthetic_selftest=synthetic_selftest)
    device='cpu' if synthetic_selftest else _option(arguments,'--device')
    if synthetic_selftest:
        if config.get('synthetic_fixture') is not True:raise ValueError('Selftest requires an explicit synthetic config')
        diagnostic=True;metadata={'synthetic_fixture':True}
    else:
        diagnostic=config.get('diagnostic_only') is True;metadata=config.get('bank_metadata',{})
        run_flag='--run-dir' if module.endswith('ablation_runner') else '--run'
        if Path(_option(arguments,run_flag)).resolve()!=config_path.parent:
            raise ValueError('argv run directory differs from the bound configuration')
    permissions={operation:require_execution(operation,diagnostic=diagnostic,metadata=metadata,device=device)
                 for operation in ('posterior','OOD')}
    if module.endswith('ablation_runner'):
        permissions['predict']=require_execution('predict',diagnostic=diagnostic,metadata=metadata,device=device)
    # All permission and identity checks precede directory creation and Popen.
    target=Path(output_dir).resolve();child_output=Path(_option(arguments,'--output')).resolve()
    try:child_output.relative_to(target)
    except ValueError:raise ValueError('Child artifacts must remain inside this supervision task directory')
    if child_output==target or child_output.exists() or target.exists():raise FileExistsError('Refusing to overwrite task/log artifacts')
    target.mkdir(parents=True)
    report={'schema':'LA_V3_SINGLE_TASK_SUPERVISION_V1','status':'prepared','result_status':'NA',
        'argv':argv,'argv_sha256':canonical_hash(argv),'shell':False,'scheduler':False,'automatic_retry':False,
        'source_config_path':str(config_path),'source_config_sha256':source_config_sha256,'source_hashes':sources,
        'permissions':permissions,'timeout_s':timeout,'production_hard_limit_s':HARD_TIMEOUT_SECONDS,
        'synthetic_engineering_not_scientific':bool(synthetic_selftest),'platform':sys.platform,
        'scientific_quality_result':None,'child_output':str(child_output),'supervisor_modified_configuration':False,
        'Linux_process_group_termination_tested_here':False}
    if (not sys.platform.startswith('linux') and not synthetic_selftest) or os.name not in ('nt','posix'):
        report.update(status='unsupported_platform',reason='Production process-group supervision requires Linux/POSIX validation; Windows permits inert direct-child selftests only')
        _write(target/'supervision_report.json',report);return report
    stdout=target/'child_stdout_stderr.log';start=time.monotonic();timed_out=False
    popen={'cwd':str(_PACKAGE.parent),'stdin':subprocess.DEVNULL,'stderr':subprocess.STDOUT,'shell':False}
    if os.name=='posix':popen['start_new_session']=True
    elif os.name=='nt':popen['creationflags']=subprocess.CREATE_NO_WINDOW
    environment=os.environ.copy();environment['PYTHONDONTWRITEBYTECODE']='1';environment['PYTHONUNBUFFERED']='1'
    process=None
    try:
        with open(stdout,'wb') as log:
            process=subprocess.Popen(argv,stdout=log,env=environment,**popen)
            report.update(child_pid=process.pid,new_process_group=os.name=='posix',
                          kill_scope='only_new_child_process_group' if os.name=='posix' else 'synthetic_direct_child_no_grandchildren')
            try:process.wait(timeout=max(0.,timeout-(time.monotonic()-start)))
            except subprocess.TimeoutExpired:
                timed_out=True
                if os.name=='posix':
                    # start_new_session=True establishes PGID=child PID. Never
                    # address the caller's group or discover unrelated processes.
                    try:os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                else:process.kill()
                process.wait(timeout=10)
        report.update(elapsed_wall_s=time.monotonic()-start,exit_code=process.returncode,
                      log_path=str(stdout),log_sha256=file_sha256(stdout),log_bytes=stdout.stat().st_size)
        child_reports={}
        for name in ('resource_failure.json','evaluation_report.json','cost_report.json','selftest_report.json'):
            path=child_output/name
            if path.is_file():
                try:value=json.loads(path.read_text(encoding='utf-8'))
                except (ValueError,UnicodeError):continue
                child_reports[name]={'path':str(path),'sha256':file_sha256(path),'status':value.get('status')}
                if value.get('status')=='resource_failure':report['child_resource_failure']=value
        report['child_reports']=child_reports
        with open(stdout,'rb') as stream:
            stream.seek(max(0,stdout.stat().st_size-131072));tail=stream.read().decode('utf-8',errors='replace').lower()
        oom_text=any(marker in tail for marker in ('cuda out of memory','torch.outofmemoryerror','memoryerror','simulated oom'))
        if timed_out:report.update(status='timeout',reason='hard_wall_timeout',result_status='NA')
        elif report.get('child_resource_failure') or oom_text:
            report.update(status='resource_failure',reason='child_resource_failure_or_explicit_OOM_log',result_status='NA')
        elif process.returncode==0 and any(item['status'] in ('complete','cost_complete') for item in child_reports.values()):
            report.update(status='completed',result_status='child_artifact_available')
        else:report.update(status='failed',reason='nonzero_exit_or_missing_successful_child_receipt',result_status='NA')
    except BaseException as error:
        report.update(status='failed',reason=type(error).__name__+': '+str(error),result_status='NA',elapsed_wall_s=time.monotonic()-start)
        if process is not None and process.poll() is None:
            if os.name=='posix':
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            else:process.kill()
            process.wait(timeout=10)
        if stdout.exists():report.update(log_path=str(stdout),log_sha256=file_sha256(stdout))
        raise
    finally:
        after=file_sha256(config_path) if config_path.exists() else None
        report['source_config_after_sha256']=after
        report['source_configuration_unchanged']=after==source_config_sha256
        report['configuration_modified']=after!=source_config_sha256
        if after!=source_config_sha256:report.update(status='failed',reason='source_configuration_changed_by_child',result_status='NA')
        report['linux_real_model_GPU_acceptance_complete']=False
        _write(target/'supervision_report.json',report)
    return report


def _synthetic_child(mode,output):
    target=Path(output);target.mkdir(parents=True,exist_ok=False)
    print('Synthetic no-grandchild CPU fixture started; '+mode,flush=True)
    if mode=='timeout':time.sleep(5)
    if mode=='oom':
        print('SIMULATED OOM; no memory allocation or GPU access',flush=True)
        _write(target/'selftest_report.json',{'status':'resource_failure','result_status':'NA','simulated_OOM':True})
        return 86
    time.sleep(.03);_write(target/'selftest_report.json',{'status':'complete','synthetic_fixture':True});return 0


def selftest(output):
    target=Path(output).resolve();target.mkdir(parents=True,exist_ok=False)
    config=target/'synthetic_config.json';_write(config,{'synthetic_fixture':True,'no_models_or_data':True})
    rows={}
    for mode in ('normal','timeout','oom'):
        task=target/mode
        argv=[sys.executable,'-B','-u','-m','revision_benchmark_v3.supervise','--synthetic-child',mode,'--output',str(task/'child_output')]
        rows[mode]=supervise_task(argv,task,source_config_path=config,source_config_sha256=file_sha256(config),
            source_hashes={'supervise.py':file_sha256(__file__)},timeout_s=.3 if mode=='timeout' else 5.,synthetic_selftest=True)
    assert rows['normal']['status']=='completed' and rows['timeout']['status']=='timeout' and rows['oom']['status']=='resource_failure'
    assert all(item['source_configuration_unchanged'] for item in rows.values())
    assert all(Path(item['log_path']).is_file() for item in rows.values())
    result={'status':'passed','scope':'synthetic_engineering_not_scientific','cases':{key:row['status'] for key,row in rows.items()},
        'no_model_GPU_network_or_SSH':True,'Linux_process_group_runtime_validated':sys.platform.startswith('linux'),
        'Windows_no_grandchild_direct_process_selftest_only':os.name=='nt',
        'real_Linux_GPU_two_hour_acceptance':False,'source_sha256':file_sha256(__file__)}
    _write(target/'supervisor_engineering_report.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--binding');parser.add_argument('--output',required=True)
    parser.add_argument('--selftest',action='store_true');parser.add_argument('--synthetic-child',choices=('normal','timeout','oom'))
    args=parser.parse_args()
    if args.synthetic_child:raise SystemExit(_synthetic_child(args.synthetic_child,args.output))
    if args.selftest:report=selftest(args.output)
    else:
        if not args.binding:parser.error('--binding required for an explicitly bound task')
        binding=json.loads(Path(args.binding).read_text(encoding='utf-8'))
        report=supervise_task(binding['argv'],args.output,source_config_path=binding['source_config_path'],
            source_config_sha256=binding['source_config_sha256'],source_hashes=binding['source_hashes'])
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
