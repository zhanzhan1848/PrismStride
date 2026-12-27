#include "JobScheduler.h"
#include <algorithm>

namespace prism::jobsystem {

thread_local JobScheduler* JobScheduler::t_scheduler = nullptr;
thread_local u32 JobScheduler::t_thread_index = u32_invalid_id;

JobScheduler::JobScheduler(const JobSchedulerConfig& config)
    : _config(config)
    , _main_thread_queue(std::make_unique<JobQueue>(config.max_jobs_per_queue))
    , _main_thread_id(std::this_thread::get_id())
{
}

JobScheduler::~JobScheduler()
{
    if (_is_running.load())
    {
        Shutdown();
    }
}

bool JobScheduler::Initialize()
{
    std::lock_guard<std::mutex> lifecycle(_shutdown_mutex);
    if (_is_running.load())
    {
        return false;
    }
    
    // Determine thread counts
    _core_thread_count = _config.core_thread_count;
    if (_core_thread_count == 0)
    {
        _core_thread_count = std::thread::hardware_concurrency();
        if (_core_thread_count == 0)
        {
            _core_thread_count = 4; // Fallback
        }
    }
    
    u32 max_threads = _config.max_thread_count;
    if (max_threads == 0)
    {
        max_threads = _core_thread_count * 2;
    }
    max_threads = std::max(max_threads, _core_thread_count);
    
    _worker_count = _core_thread_count;
    
    // Create worker threads and queues
    _workers.resize(_worker_count);
    _queues.resize(_worker_count);
    
    for (u32 i = 0; i < _worker_count; ++i)
    {
        auto worker = std::make_unique<WorkerThread>();
        worker->index = i;
        worker->queue = std::make_unique<JobQueue>(_config.max_jobs_per_queue);
        _queues[i] = worker->queue.get();
        _workers[i] = std::move(worker);
    }
    
    _next_queue.store(0);
#ifndef __EMSCRIPTEN__
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try
#endif
    {
        for (u32 i = 0; i < _worker_count; ++i)
        {
            _workers[i]->is_running.store(true);
            _workers[i]->thread = std::thread(&JobScheduler::WorkerLoop, this, i);
        }
    }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    catch (...)
    {
        StopWorkers();
        return false;
    }
#endif
#endif
    _is_running.store(true);
    return true;
}

void JobScheduler::Shutdown()
{
    std::lock_guard<std::mutex> lifecycle(_shutdown_mutex);
    {
        std::lock_guard<std::mutex> lock(_job_pool_mutex);
        if (!_is_running.load())
            return;
        _is_shutting_down.store(true);
    }

    // Keep helpers alive for children of already accepted jobs.
    WaitAll();
    StopWorkers();
    std::lock_guard<std::mutex> lock(_job_pool_mutex);
    _free_jobs = nullptr;
    _job_pool.clear();
    _is_running.store(false);
    _is_shutting_down.store(false);
}

void JobScheduler::StopWorkers()
{
    for (auto& worker : _workers)
        worker->is_running.store(false);
#ifndef __EMSCRIPTEN__
    _work_epoch.fetch_add(1, std::memory_order_release);
    _work_epoch.notify_all();
#endif

    // Wait for all workers to finish
    for (auto& worker : _workers)
    {
        if (worker->thread.joinable())
        {
            worker->thread.join();
        }
    }
    
    _workers.clear();
    _queues.clear();
    _worker_count = 0;
}

u32 JobScheduler::GetActiveWorkerCount() const
{
    u32 count = 0;
    for (const auto& worker : _workers)
    {
        if (worker && worker->is_executing.load())
        {
            ++count;
        }
    }
    return count;
}

Job* JobScheduler::AllocateJob(Submission& batch, u32 count, JobAffinity affinity)
{
    std::lock_guard<std::mutex> lock(_job_pool_mutex);
    if (!batch.remaining)
    {
        if (!_is_running.load() || (_is_shutting_down.load() && !IsWorkerThread()))
            return nullptr;
#ifdef __EMSCRIPTEN__
        if (affinity.strict) return nullptr;
#else
        if (affinity.strict && affinity.preferred_thread >= _worker_count) return nullptr;
#endif
    }
    if (_free_jobs) {
        batch.unpublished = _free_jobs;
        _free_jobs = _free_jobs->next_free;
        batch.unpublished->next_free = nullptr;
    } else {
        batch.unpublished = &_job_pool.emplace_back();
    }
    if (!batch.remaining)
    {
        // Reserve only once, after successfully allocating the first job.
        batch.remaining = static_cast<u64>(count) + 1;
        _pending_job_count.fetch_add(batch.remaining);
    }
    return batch.unpublished;
}

void JobScheduler::RecycleJob(Job* job)
{
    // Captures can own arbitrary resources. Drop them before locking the pool.
    *job = Job{};
    std::lock_guard<std::mutex> lock(_job_pool_mutex);
    job->next_free = _free_jobs;
    _free_jobs = job;
}

void JobScheduler::Submission::Publish(const std::shared_ptr<JobStateTracker>& tracker)
{
    if (scheduler.EnqueueJob(unpublished))
    {
        // Once visible the job may already be running, or even finished.
        unpublished = nullptr;
        --remaining;
        return;
    }

    // Never published. Reclaim the capture and report this item as completed
    // with failure. The batch guard retires its pending share on return.
    scheduler.RecycleJob(unpublished);
    unpublished = nullptr;
    tracker->NotifyJobFailed();
}

JobHandle JobScheduler::Submit(JobFunction&& function,
                               JobPriority priority,
                               JobAffinity affinity)
{
    auto tracker = std::make_shared<JobStateTracker>(1);
    
    Submission batch{ *this };
    Job* job = AllocateJob(batch, 1, affinity);
    if (!job) return {};
    job->function = [func = std::move(function), tracker](u32 thread_index) mutable
    {
        func(thread_index);
        tracker->NotifyJobCompleted();
    };
    job->priority = priority;
    job->affinity = affinity;
    
    batch.Publish(tracker);
    return JobHandle(tracker);
}

JobHandle JobScheduler::SubmitParallel(u32 count,
                                       std::function<void(u32 index, u32 thread_index)>&& function,
                                       JobPriority priority)
{
    if (count == 0)
    {
        return JobHandle(std::make_shared<JobStateTracker>(0));
    }
    
    auto tracker = std::make_shared<JobStateTracker>(count);
    
    Submission batch{ *this };
    for (u32 i = 0; i < count; ++i)
    {
        Job* job = AllocateJob(batch, count);
        if (!job) return {};
        job->function = [i, func = function, tracker](u32 thread_index) mutable
        {
            func(i, thread_index);
            tracker->NotifyJobCompleted();
        };
        job->priority = priority;
        
        batch.Publish(tracker);
    }
    return JobHandle(tracker);
}

void JobScheduler::Wait(const JobHandle& handle)
{
    if (!handle.IsValid())
    {
        return;
    }
    
    // If we're a worker thread, help with execution while waiting
    if (IsWorkerThread())
    {
        while (!handle.IsComplete())
        {
            TryExecuteJob(t_thread_index);
        }
    }
    else
    {
        handle.Wait();
    }
}

void JobScheduler::WaitAll()
{
    WaitAll(nullptr);
}

void JobScheduler::WaitAll(void (*pump)())
{
    // Workers wait for their children via Wait(handle), not for themselves.
    assert(!IsWorkerThread() && (!pump || IsMainThread()));
    for (;;)
    {
        const u64 epoch = _completion_epoch.load(std::memory_order_acquire);
        if (pump) pump();
        if (_pending_job_count.load() == 0)
        {
            // A finishing job or the pump itself may have published more callbacks.
            if (!pump || _completion_epoch.load(std::memory_order_acquire) == epoch)
                return;
            continue;
        }
#ifndef __EMSCRIPTEN__
        _completion_epoch.wait(epoch, std::memory_order_acquire);
#else
        return; // Only an enclosing inline call can still be pending.
#endif
    }
}

u32 JobScheduler::GetCurrentThreadIndex() const
{
    return IsWorkerThread() ? t_thread_index : u32_invalid_id;
}

bool JobScheduler::IsWorkerThread() const
{
    return t_scheduler == this;
}

bool JobScheduler::IsMainThread() const
{
    return std::this_thread::get_id() == _main_thread_id;
}

void JobScheduler::ProcessMainThreadJobs()
{
    assert(IsMainThread() && "ProcessMainThreadJobs must be called from main thread");
    
    Job* job;
    while (_main_thread_queue->Pop().has_value())
    {
        auto opt_job = _main_thread_queue->Pop();
        if (opt_job.has_value())
        {
            job = opt_job.value();
            ExecuteJob(job, u32_invalid_id);
        }
    }
}

bool JobScheduler::StealWork(u32 thief_index, Job*& out_job)
{
    if (!_config.enable_work_stealing || _worker_count <= 1)
    {
        return false;
    }
    
    // A single random miss cannot prove there is no work before parking.
    for (u32 offset = 1; offset <= _worker_count; ++offset)
    {
        const u32 victim = (thief_index + offset) % _worker_count;
        if (victim == thief_index) continue;
        if (auto stolen = _queues[victim]->Steal())
        {
            out_job = *stolen;
            return true;
        }
    }
    return false;
}

bool JobScheduler::GetLocalJob(u32 thread_index, Job*& out_job)
{
    if (thread_index >= _worker_count)
    {
        return false;
    }
    
    auto job = _queues[thread_index]->Pop();
    if (job.has_value())
    {
        out_job = job.value();
        return out_job != nullptr;
    }
    
    return false;
}

void JobScheduler::WorkerLoop(u32 thread_index)
{
#ifndef __EMSCRIPTEN__
    t_scheduler = this;
    t_thread_index = thread_index;
    for (;;)
    {
        // Observe the epoch before checking stop and all eligible queues. A
        // publication racing the scan changes the value even if notify came early.
        const u64 epoch = _work_epoch.load(std::memory_order_acquire);
        if (!_workers[thread_index]->is_running.load()) break;
        if (!TryExecuteJob(thread_index))
            _work_epoch.wait(epoch, std::memory_order_acquire);
    }
    t_thread_index = u32_invalid_id;
    t_scheduler = nullptr;
#else
    (void)thread_index;
#endif
}

bool JobScheduler::TryExecuteJob(u32 thread_index)
{
    Job* job;
    if (!TryGetJob(thread_index, job)) return false;
    ExecuteJob(job, thread_index);
    return true;
}

bool JobScheduler::TryGetJob(u32 thread_index, Job*& out_job)
{
    // Try local queue first
    if (GetLocalJob(thread_index, out_job))
    {
        return true;
    }
    
    // Try stealing
    return StealWork(thread_index, out_job);
}

void JobScheduler::ExecuteJob(Job* job, u32 thread_index)
{
    bool already_executing = false;
    if (thread_index < _worker_count)
    {
        already_executing = _workers[thread_index]->is_executing.exchange(true);
    }
    
    // Execute job (no exceptions - if job crashes, it crashes)
    job->function(thread_index);
    RecycleJob(job);
    
    if (thread_index < _worker_count)
    {
        _workers[thread_index]->is_executing.store(already_executing);
    }

    CompletePending();
}

void JobScheduler::CompletePending(u64 count)
{
    if (_pending_job_count.fetch_sub(count) == count)
        NotifyWaiters();
}

void JobScheduler::NotifyWaiters()
{
    _completion_epoch.fetch_add(1, std::memory_order_release);
#ifndef __EMSCRIPTEN__
    _completion_epoch.notify_all();
#endif
}

bool JobScheduler::EnqueueJob(Job* job)
{
#ifdef __EMSCRIPTEN__
    // No pthreads in this build. Never wait for a worker that cannot start.
    ExecuteJob(job, u32_invalid_id);
#else
    const auto affinity = job->affinity;
    const bool preferred = affinity.preferred_thread < _worker_count;
    const bool pinned = preferred && affinity.strict;
    u32 target = preferred ? affinity.preferred_thread
                           : _next_queue.fetch_add(1, std::memory_order_relaxed) % _worker_count;
    const bool stealable = !pinned && _config.enable_work_stealing;
    u32 attempts = stealable ? _worker_count : 1;
    while (!_queues[target]->TryPush(job, pinned))
    {
        if (--attempts == 0) return false;
        if (++target == _worker_count) target = 0;
    }
    _work_epoch.fetch_add(1, std::memory_order_release);
    // Wake one helper per stealable item, including a burst to a single queue.
    // A shared wait cannot choose the owner of a non-stealable job.
    if (stealable)
        _work_epoch.notify_one();
    else
        _work_epoch.notify_all();
#endif
    return true;
}

} // namespace prism::jobsystem
