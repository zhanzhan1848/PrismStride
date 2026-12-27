#pragma once

#include "CommonHeaders.h"
#include "JobTypes.h"
#include "JobHandle.h"
#include "WorkStealingQueue.h"
#include <deque>
#include "Utilities/Vector.h"
#include <atomic>

namespace prism::jobsystem {

class JobScheduler
{
public:
    explicit JobScheduler(const JobSchedulerConfig& config = JobSchedulerConfig::Default());
    ~JobScheduler();
    
    DISABLE_COPY(JobScheduler);
    DISABLE_MOVE(JobScheduler);
    
    bool Initialize();
    // The owner must stop external producers before destroying the scheduler.
    void Shutdown();
    bool IsRunning() const { return _is_running.load(); }
    u32 GetWorkerCount() const { return _worker_count; }
    u32 GetActiveWorkerCount() const;
    
    JobHandle Submit(JobFunction&& function, 
                     JobPriority priority = JobPriority::Normal,
                     JobAffinity affinity = JobAffinity::None());
    
    JobHandle SubmitParallel(u32 count,
                            std::function<void(u32 index, u32 thread_index)>&& function,
                            JobPriority priority = JobPriority::Normal);
    
    void Wait(const JobHandle& handle);
    
    template<typename Rep, typename Period>
    bool WaitFor(const JobHandle& handle, const std::chrono::duration<Rep, Period>& timeout)
    {
        return handle.WaitFor(timeout);
    }
    
    void WaitAll();
    // Only the owner may supply a pump. Publish callbacks before notifying.
    void WaitAll(void (*pump)());
    void NotifyMainThreadJob() { NotifyWaiters(); }
    u32 GetCurrentThreadIndex() const;
    bool IsWorkerThread() const;
    bool IsMainThread() const;
    void ProcessMainThreadJobs();
    bool StealWork(u32 thief_index, Job*& out_job);
    bool GetLocalJob(u32 thread_index, Job*& out_job);
    
private:
    struct WorkerThread
    {
        std::thread thread;
        u32 index{ 0 };
        std::atomic<bool> is_running{ false };
        std::atomic<bool> is_executing{ false };
        std::unique_ptr<JobQueue> queue;
    };
    
    void WorkerLoop(u32 thread_index);
    void StopWorkers();
    bool TryExecuteJob(u32 thread_index);
    bool TryGetJob(u32 thread_index, Job*& out_job);
    void ExecuteJob(Job* job, u32 thread_index);
    
    // Keep the publisher counted through the final wakeup. On an exception
    // release its unqueued share too, leaving only jobs visible to workers.
    struct Submission
    {
        JobScheduler& scheduler;
        u64 remaining{};
        Job* unpublished{};
        void Publish(const std::shared_ptr<JobStateTracker>& tracker);
        ~Submission() {
            if (unpublished) scheduler.RecycleJob(unpublished);
            if (remaining) scheduler.CompletePending(remaining);
        }
    };

    Job* AllocateJob(Submission& batch, u32 count, JobAffinity affinity = {});
    void RecycleJob(Job* job);
    void CompletePending(u64 count = 1);
    void NotifyWaiters();
    bool EnqueueJob(Job* job);
    
    JobSchedulerConfig _config;
    std::atomic<bool> _is_running{ false };
    std::atomic<bool> _is_shutting_down{ false };
    u32 _worker_count{ 0 };
    u32 _core_thread_count{ 0 };
    
    utl::vector<std::unique_ptr<WorkerThread>> _workers;
    utl::vector<JobQueue*> _queues;
    
    std::unique_ptr<JobQueue> _main_thread_queue;
    std::thread::id _main_thread_id;
    
    // Job pool for memory management
    std::deque<Job> _job_pool;
    Job* _free_jobs{};
    std::mutex _job_pool_mutex;
    
    static thread_local JobScheduler* t_scheduler;
    static thread_local u32 t_thread_index;

#ifndef __EMSCRIPTEN__
    std::atomic<u64> _work_epoch{ 0 };
#endif
    std::atomic<u64> _completion_epoch{ 0 };
    std::atomic<u64> _pending_job_count{ 0 };
    std::mutex _shutdown_mutex;

    std::atomic<u32> _next_queue{ 0 };  // For round-robin job distribution
};

} // namespace prism::jobsystem
