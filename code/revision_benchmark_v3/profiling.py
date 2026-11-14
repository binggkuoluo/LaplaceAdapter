"""Synchronized phase wall time and allocator peaks; no background network."""
import time
import threading
import os
from contextlib import contextmanager


class PhaseRecorder:
    def __init__(self, device='cpu'):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.records = []

    def status(self, name, status, reason):
        self.records.append({'phase': name, 'status': status, 'reason': reason, 'wall_s': None})

    @contextmanager
    def phase(self, name):
        torch, cuda = self.torch, self.device.type == 'cuda'
        record = {'phase': name, 'status': 'measured', 'timing_scope': 'synchronized_wall_clock'}
        stop=threading.Event()
        samples=[]
        provider='unavailable'
        try:
            import psutil
            process=psutil.Process()
            read_rss=lambda:process.memory_info().rss
            provider='psutil'
        except ImportError:
            def read_rss():
                try:
                    with open('/proc/self/statm',encoding='ascii') as stream:
                        return int(stream.read().split()[1])*os.sysconf('SC_PAGE_SIZE')
                except (OSError,ValueError,IndexError):
                    return None
            provider='proc_self_statm'
        first=read_rss()
        if first is not None:
            samples.append(first)
            def sample_rss():
                while not stop.wait(.02):
                    value=read_rss()
                    if value is not None:samples.append(value)
            sampler=threading.Thread(target=sample_rss,daemon=True); sampler.start()
        else:
            sampler=None
            provider='unavailable'
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            record['start_allocated_bytes'] = torch.cuda.memory_allocated(self.device)
            record['start_reserved_bytes'] = torch.cuda.memory_reserved(self.device)
        start = time.perf_counter()
        try:
            yield record
        except BaseException as error:
            record.update(status='failed', reason=type(error).__name__+': '+str(error))
            raise
        finally:
            if cuda:
                torch.cuda.synchronize(self.device)
            record['wall_s'] = time.perf_counter()-start
            stop.set()
            if sampler is not None:
                sampler.join(timeout=.1)
                last=read_rss()
                if last is not None:samples.append(last)
            record['CPU_RSS_sampled_peak_bytes']=max(samples) if samples else None
            record['CPU_RSS_sampling_interval_ms']=20 if samples else None
            record['CPU_RSS_peak_is_sampled_not_exact']=True
            record['CPU_RSS_provider']=provider
            if cuda:
                record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(self.device)
                record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(self.device)
                record['incremental_peak_allocated_bytes'] = record['peak_allocated_bytes']-record['start_allocated_bytes']
                record['incremental_peak_reserved_bytes'] = record['peak_reserved_bytes']-record['start_reserved_bytes']
            self.records.append(record)
