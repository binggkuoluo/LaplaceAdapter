"""Cooperative posterior resource guard; this is NOT a hard process watchdog.

Checks run before/after bounded Python stages. A CUDA kernel, Cholesky call,
serialization or host allocation already in progress cannot be interrupted here.
An outer fresh-process supervisor remains necessary for a hard 7200s limit.
"""
import ctypes
import math
import os
import time

import torch


class ResourceFailure(RuntimeError):
    def __init__(self, reason, details):
        self.reason, self.details = str(reason), dict(details)
        super().__init__(self.reason)


def host_memory():
    """Physical memory counters, without an extra dependency; unknown is None."""
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "extended")]
        status = Status(); status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {"total_bytes": int(status.total), "available_bytes": int(status.available),
                    "source": "GlobalMemoryStatusEx"}
    else:
        try:
            with open("/proc/meminfo", encoding="ascii") as stream:
                rows = {p[0].rstrip(":"): int(p[1])*1024 for line in stream if len(p:=line.split())>=2}
            return {"total_bytes": rows["MemTotal"], "available_bytes": rows.get("MemAvailable"),
                    "source": "/proc/meminfo"}
        except (OSError, ValueError, KeyError):
            pass
    return {"total_bytes": None, "available_bytes": None, "source": "unavailable"}


def full_storage_estimate(parameters, dtype, *, chunk_rows=16, classes=None, dimension=None,
                          build_curvature=True, decorrelate=False, marginal_column_chunk=128):
    """A storage lower bound, NOT a sufficient/upper-bound peak-memory promise.

    G, Q and its Cholesky factor coexist in the current implementation. LAPACK/
    CUDA workspace, allocator fragmentation, hashing/serialization copies and
    other processes can need additional memory. New-G and cached-G cases share
    the same absolute three-matrix lower bound; available-memory preflight uses
    a conservative additional allocation estimate of three/two matrices.
    """
    p = int(parameters)
    if p < 1 or dtype not in (torch.float32, torch.float64):
        raise ValueError("Positive parameters and float32/float64 required")
    width = torch.empty((), dtype=dtype).element_size()
    matrix = p*p*width
    jacobian = int(chunk_rows)*p*width
    marginal = (2*p*min(p, int(marginal_column_chunk))*width) if decorrelate else 0
    return {"parameters": p, "dtype": str(dtype), "one_dense_matrix_bytes": matrix,
            "three_live_dense_matrices_lower_bound_bytes": 3*matrix,
            "chunk_J_storage_bytes": jacobian,
            "optional_marginal_rhs_and_solution_bytes": marginal,
            "estimated_additional_storage_bytes": (3 if build_curvature else 2)*matrix+jacobian+marginal,
            "build_curvature": bool(build_curvature), "decorrelate": bool(decorrelate),
            "is_upper_bound_or_OOM_guarantee": False,
            "excludes": ["solver_workspace", "allocator_fragmentation", "serialization_and_hash_copies",
                         "resident_bank_and_center_already_in_memory", "other_processes"]}


class PosteriorResourceGuard:
    def __init__(self, device, *, timeout_s=7200., gpu_memory_fraction=.8,
                 host_available_bytes=None, clock=None, gpu_snapshot_provider=None):
        self.device = torch.device(device)
        self.timeout_s, self.gpu_memory_fraction = float(timeout_s), float(gpu_memory_fraction)
        if not math.isfinite(self.timeout_s) or self.timeout_s<=0 or not 0<self.gpu_memory_fraction<=1:
            raise ValueError("Positive finite timeout and GPU fraction in (0,1] required")
        if host_available_bytes is not None and (isinstance(host_available_bytes, bool) or int(host_available_bytes)<0):
            raise ValueError("Host memory override must be nonnegative")
        self._clock, self._gpu_provider = clock or time.perf_counter, gpu_snapshot_provider
        self.started = self._clock(); self.check_count=0; self.check_overhead_s=0.
        self.checkpoints_by_phase={}
        self.last_checkpoint=None; self.preflight_result=None; self.finished=False
        self.host_available_override=host_available_bytes
        self.peaks={"allocated_bytes":0,"reserved_bytes":0,"sampled_global_used_bytes":0}
        self.failure=None

    def _gpu(self):
        if self._gpu_provider is not None:
            return dict(self._gpu_provider())
        if self.device.type!="cuda":
            return None
        torch.cuda.synchronize(self.device)
        free,total=torch.cuda.mem_get_info(self.device)
        return {"total_bytes":int(total),"free_bytes":int(free),
                "allocated_bytes":int(torch.cuda.memory_allocated(self.device)),
                "reserved_bytes":int(torch.cuda.memory_reserved(self.device)),
                "peak_allocated_bytes":int(torch.cuda.max_memory_allocated(self.device)),
                "peak_reserved_bytes":int(torch.cuda.max_memory_reserved(self.device))}

    def _fail(self, reason, stage, **values):
        self.failure=dict(reason=reason,stage=stage,elapsed_s=self._clock()-self.started,**values)
        raise ResourceFailure(reason,self.failure)

    def checkpoint(self, stage):
        """Synchronize/sample at a cooperative boundary; includes check overhead."""
        start=self._clock(); self.check_count+=1; self.last_checkpoint=str(stage)
        phase=str(stage).split("_",1)[0]
        self.checkpoints_by_phase[phase]=self.checkpoints_by_phase.get(phase,0)+1
        gpu=self._gpu()
        self.check_overhead_s+=self._clock()-start
        elapsed=self._clock()-self.started
        if gpu:
            allocated=max(gpu.get("allocated_bytes",0),gpu.get("peak_allocated_bytes",0))
            reserved=max(gpu.get("reserved_bytes",0),gpu.get("peak_reserved_bytes",0))
            global_used=gpu["total_bytes"]-gpu["free_bytes"]
            self.peaks["allocated_bytes"]=max(self.peaks["allocated_bytes"],allocated)
            self.peaks["reserved_bytes"]=max(self.peaks["reserved_bytes"],reserved)
            self.peaks["sampled_global_used_bytes"]=max(self.peaks["sampled_global_used_bytes"],global_used)
            limit=self.gpu_memory_fraction*gpu["total_bytes"]
            if max(allocated,reserved,global_used)>limit:
                self._fail("GPU_memory_budget_exceeded",stage,limit_bytes=int(limit),gpu=gpu,peaks=dict(self.peaks))
        if elapsed>self.timeout_s:
            self._fail("cooperative_posterior_deadline_exceeded",stage,limit_s=self.timeout_s)
        return gpu

    def preflight(self, estimate, *, allocation_device=None):
        gpu=self.checkpoint("full_preflight_before_allocation")
        target=torch.device(allocation_device or self.device)
        host=host_memory()
        if self.host_available_override is not None:
            host=dict(host,available_bytes=int(self.host_available_override),override_for_diagnostic_check=True)
        required=int(estimate["estimated_additional_storage_bytes"])
        self.preflight_result=dict(estimate=estimate,allocation_device=str(target),host=host,gpu=gpu,
                                   result="checked_lower_bound_not_peak_guarantee")
        if target.type=="cuda":
            if not gpu:
                self._fail("GPU_memory_counters_unavailable","full_preflight")
            headroom=int(self.gpu_memory_fraction*gpu["total_bytes"])-(gpu["total_bytes"]-gpu["free_bytes"])
            self.preflight_result["additional_GPU_budget_headroom_bytes"]=headroom
            if required>headroom:
                self._fail("full_estimated_additional_GPU_storage_exceeds_budget","full_preflight",
                           estimated_additional_bytes=required,budget_headroom_bytes=headroom)
        elif host["available_bytes"] is None:
            self._fail("host_memory_counters_unavailable","full_preflight")
        elif required>host["available_bytes"]:
            self._fail("full_estimated_additional_host_storage_exceeds_available","full_preflight",
                       estimated_additional_bytes=required,available_bytes=host["available_bytes"])
        return self.preflight_result

    def finish(self):
        self.checkpoint("posterior_setup_finished_before_serialization_or_prediction")
        self.finished=True
        return self.to_dict()

    def to_dict(self):
        return {"schema":"LA_V3_COOPERATIVE_POSTERIOR_RESOURCE_GUARD_V1",
                "timeout_s":self.timeout_s,"GPU_physical_memory_fraction":self.gpu_memory_fraction,
                "elapsed_s":self._clock()-self.started,"check_count":self.check_count,
                "checkpoints_by_phase":dict(self.checkpoints_by_phase),
                "check_overhead_s_included_in_posterior_cost":self.check_overhead_s,
                "last_checkpoint":self.last_checkpoint,"peaks":dict(self.peaks),
                "preflight":self.preflight_result,"finished":self.finished,"failure":self.failure,
                "deadline_is_cooperative_not_hard_process_timeout":True,
                "cannot_interrupt_inflight_CUDA_kernel_Cholesky_or_host_allocation":True,
                "outer_fresh_process_hard_timeout_supervisor_required":True,
                "global_GPU_used_peak_is_sampled_not_continuously_observed":True,
                "numeric_or_chunk_configuration_automatically_changed":False}
