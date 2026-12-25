"""Request-scoped MiniCPM stage reservations backed by the existing dispatch fence.

Quotas are process-local; a shared object bounds cooperating requests, not
other gateways or provider-internal execution. Sent calls are never refunded.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import threading
import time
from typing import Optional

from src.gateway.dispatch_fence import DispatchFenceError, DispatchLedger, DispatchState

_current = ContextVar('minicpm_request_budget', default=None)
_stage = ContextVar('minicpm_dispatch_stage', default=None)


class MiniCPMWorkloadQuota:
    def __init__(self, limit):
        self.limit = max(0, int(limit))
        self.reserved = self.attempted = 0
        self.lock = threading.RLock()

    def reserve(self, count):
        with self.lock:
            if self.attempted + self.reserved + count > self.limit:
                raise DispatchFenceError('MINICPM_WORKLOAD_BUDGET_EXHAUSTED', 'MiniCPM workload cannot reserve the required stage graph')
            self.reserved += count

    def consume(self):
        with self.lock:
            assert self.reserved > 0
            self.reserved -= 1
            self.attempted += 1

    def release(self, count):
        with self.lock:
            assert 0 <= count <= self.reserved
            self.reserved -= count

    def snapshot(self):
        with self.lock:
            return dict(limit=self.limit, reserved=self.reserved, attempted=self.attempted, scope='process_local_cooperating_requests')


_workloads = {}
_workloads_lock = threading.Lock()


def configured_workload():
    raw = os.environ.get('MMR_MINICPM_WORKLOAD_CALL_BUDGET')
    if raw is None:
        return None
    key = (os.environ.get('MMR_MINICPM_WORKLOAD_ID', 'gateway_process'), int(raw))
    with _workloads_lock:
        return _workloads.setdefault(key, MiniCPMWorkloadQuota(int(raw)))


def current_budget():
    return _current.get()


def note_model_post(role, count=1):
    """Tally a generation-model POST of the current request, whichever budget (if any) covers it.

    ``role``: reader, vision_reader, minicpm or router.  This is accounting only; it limits nothing.
    """
    budget = current_budget()
    if budget is not None and count:
        with budget.lock:
            budget.model_posts[role] = budget.model_posts.get(role, 0) + count


def model_post_summary(snapshot):
    """Attempted generation-model POSTs of one request by role, and their total."""
    posts = dict((snapshot or {}).get('model_posts') or {})
    return {**posts, 'total': sum(posts.values())}


class MiniCPMRequestBudget:
    def __init__(self, request_id, limit=4, *, workload=None, execution=None, deadline_at=None, clock=time.monotonic):
        self.request_id = request_id
        self.limit = max(0, int(limit))
        self.workload = workload
        self.execution = execution
        self.clock = clock
        self.deadline_at = deadline_at
        self.ledger = DispatchLedger(request_id, total_budget=self.limit, deadline_at=deadline_at, clock=clock)
        self.stages = {}
        self.lock = threading.RLock()
        self.closed = False
        self.denials = []
        self.dispatch_denials = []
        self.model_posts = {}

    def check(self):
        if self.closed:
            raise DispatchFenceError('MINICPM_REQUEST_CLOSED', 'MiniCPM request budget is closed')
        if self.execution is not None:
            self.execution.stop('minicpm_stage')
        if self.deadline_at is not None and self.clock() >= self.deadline_at:
            raise DispatchFenceError('MINICPM_DEADLINE_EXCEEDED', 'MiniCPM request deadline expired')

    def plan(self, stages, *, stage_limit=None):
        """Reserve every newly required stage atomically, before any of them run."""
        with self.lock:
            self.check()
            new = []
            for key, endpoint, kind in stages:
                prior = self.stages.get(key)
                if prior:
                    if (prior['endpoint'], prior['kind']) != (endpoint, kind):
                        raise DispatchFenceError('MINICPM_PLAN_CONFLICT', 'Stage identity changed')
                    if prior['state'] == 'DENIED':
                        raise DispatchFenceError(prior['denial_code'], 'Previously denied stage cannot be replayed')
                    continue
                if key not in [x[0] for x in new]:
                    new.append((key, endpoint, kind))
            try:
                if stage_limit is not None and len(stages) > stage_limit:
                    raise DispatchFenceError('MINICPM_ASR_STAGE_BUDGET_EXHAUSTED', 'ASR stage allocation cannot fit every required speech window')
                if len(self.stages) + len(new) > self.limit:
                    raise DispatchFenceError('MINICPM_REQUEST_BUDGET_EXHAUSTED', 'MiniCPM allocation cannot fit all required stages')
                if self.workload:
                    self.workload.reserve(len(new))
            except DispatchFenceError as exc:
                for key, endpoint, kind in new:
                    self.stages[key] = dict(stage_id=key, endpoint=endpoint, kind=kind, state='DENIED', denial_code=exc.code, reserved=False, attempted=False)
                self.denials.append(dict(code=exc.code, stage_ids=[x[0] for x in new]))
                raise
            for key, endpoint, kind in new:
                self.stages[key] = dict(stage_id=key, endpoint=endpoint, kind=kind, state='RESERVED', reserved=True, attempted=False)
                self.ledger.authorize(key, 'MINICPM', key, reason=kind)

    def final(self, endpoint, kind='native_reader'):
        self.plan([('final_native', endpoint, kind)])

    def reserve_native_observers(self, count):
        # The retrieved source is not known before query ASR. Hold the existing
        # workflow's maximum possible native-observer slots, canceling unused
        # branches; never spend these in ASR or routing.
        self.plan([(f'possible_observer_{i:03d}', '*', 'potential_native_observer') for i in range(count)])

    @contextmanager
    def stage(self, key):
        token = _stage.set(key)
        try:
            yield
        finally:
            _stage.reset(token)

    def invoke(self, endpoint, fn, *, request_sha256=None):
        try:
            with self.lock:
                self.check()
                key = _stage.get()
                if key is None:
                    observer = next((s for s in self.stages.values() if s['kind']=='potential_native_observer'
                                     and s['state']=='RESERVED' and endpoint in {'/generate_audio','/generate_video','/generate_image','/v1/chat/completions'}), None)
                    if observer is not None:
                        key = observer['stage_id']
                        observer['endpoint'] = endpoint
                    else:
                        key = 'final_native' if 'final_native' in self.stages else f'native_step_{len(self.stages)}'
                        if key not in self.stages:
                            self.plan([(key, endpoint, 'native_or_router')])
                stage = self.stages.get(key)
                if stage is None or stage['endpoint'] != endpoint:
                    raise DispatchFenceError('MINICPM_UNPLANNED_STAGE', 'Dispatch does not match the reserved stage')
                if stage['state'] != 'RESERVED':
                    raise DispatchFenceError('MINICPM_DUPLICATE_STAGE', 'Reserved MiniCPM stage cannot be replayed')
                record = self.ledger.reserve(key, 'MINICPM', key)
                try:
                    if self.execution:
                        self.execution.dispatch('minicpm:' + key)
                except BaseException:
                    self.ledger.finish(record.dispatch_id, state=DispatchState.CANCELLED, transport_status='NOT_SENT')
                    raise
                if self.workload:
                    self.workload.consume()
                self.ledger.start(record.dispatch_id)
                stage.update(state='ATTEMPTED', attempted=True, started_at=self.clock(), usage_status='UNAVAILABLE', request_sha256=request_sha256)
        except BaseException as exc:
            with self.lock:
                self.dispatch_denials.append(dict(endpoint=endpoint, stage_id=_stage.get(),
                                                 code=getattr(exc, 'code', type(exc).__name__)))
            raise
        result = None
        try:
            result = fn()
            stage['provider_returned'] = True
            if isinstance(result, dict) and result.get('usage') is not None:
                stage.update(usage=result['usage'], usage_status='AVAILABLE')
            self.check()
        except BaseException as exc:
            expired = isinstance(exc, TimeoutError) or getattr(exc, 'code', '') in {'deadline_exceeded','MINICPM_DEADLINE_EXCEEDED'} or type(exc).__name__ in {'MiniCPMOTimeoutError','ReadTimeout','Timeout'}
            cancelled = getattr(exc, 'code', '') == 'cancelled_locally'
            state = DispatchState.TIMED_OUT if expired else DispatchState.CANCELLED if cancelled else DispatchState.FAILED_AFTER_SEND
            self.ledger.finish(record.dispatch_id, state=state, transport_status='RETURNED' if result is not None else 'SENT_OR_UNKNOWN', completion_status=type(exc).__name__)
            stage.update(state=state.value, error_type=type(exc).__name__)
            raise
        else:
            self.ledger.finish(record.dispatch_id, transport_status='RETURNED', completion_status='completed')
            stage['state'] = 'COMPLETED'
            return result
        finally:
            stage['elapsed_ms'] = (self.clock() - stage['started_at']) * 1000
            if self.execution:
                self.execution.complete_dispatch()

    def close(self):
        with self.lock:
            if self.closed:
                return
            for stage in self.stages.values():
                if stage['state'] == 'RESERVED':
                    stage['state'] = 'CANCELLED_NOT_SENT'
                    if self.workload:
                        self.workload.release(1)
            self.closed = True

    def snapshot(self):
        with self.lock:
            stages = [dict(v) for v in self.stages.values()]
            return dict(schema='minicpm-request-stage-budget-v1', request_id=self.request_id, limit=self.limit,
                        planned=len(stages), reserved=sum(s['reserved'] for s in stages),
                        outstanding_reserved=sum(s['state']=='RESERVED' for s in stages),
                        attempted=sum(s['attempted'] for s in stages), completed=sum(s['state']=='COMPLETED' for s in stages),
                        failed=sum(s['state'] in {'FAILED_AFTER_SEND','TIMED_OUT','CANCELLED'} for s in stages),
                        denied=sum(s['state']=='DENIED' for s in stages), cancelled_reservations=sum(s['state']=='CANCELLED_NOT_SENT' for s in stages),
                        stages=stages, denials=list(self.denials), denied_dispatches=len(self.dispatch_denials),
                        dispatch_denials=list(self.dispatch_denials), dispatches=self.ledger.snapshot(),
                        model_posts=dict(self.model_posts),
                        workload=self.workload.snapshot() if self.workload else None,
                        remote_cancellation='unconfirmed' if any(s['attempted'] and (s['state'] in {'CANCELLED','TIMED_OUT'} or (self.closed and s['state']=='ATTEMPTED')) for s in stages) else 'not_attempted')


@contextmanager
def budget_scope(request_id, *, execution=None, limit=None, deadline_seconds=None, workload=None):
    existing = current_budget()
    if existing is not None:
        yield existing
        return
    budget = MiniCPMRequestBudget(request_id, int(os.environ.get('MMR_MINICPM_REQUEST_CALL_BUDGET', '4')) if limit is None else limit,
        execution=execution, workload=workload if workload is not None else configured_workload(),
        deadline_at=time.monotonic()+deadline_seconds if deadline_seconds is not None else None)
    token = _current.set(budget)
    try:
        yield budget
    finally:
        budget.close()
        _current.reset(token)
