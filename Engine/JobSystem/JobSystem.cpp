#include "JobSystem.h"
#include <queue>

namespace prism::jobsystem {

JobSystem* JobSystem::s_instance = nullptr;

JobSystem::JobSystem(const JobSchedulerConfig& config)
    : _scheduler(std::make_unique<JobScheduler>(config))
{
}

JobSystem::~JobSystem()
{
    if (_scheduler && _scheduler->IsRunning())
    {
        _scheduler->Shutdown();
    }
}

JobSystem* JobSystem::Get()
{
    return s_instance;
}

bool JobSystem::Initialize(const JobSchedulerConfig& config)
{
    if (s_instance)
    {
        return true; // Already initialized
    }
    
    // Only publish a fully initialized pool. The custom deleter has access
    // to the private destructor and also handles a failed allocation or launch.
    auto destroy = [](JobSystem* jobs) { delete jobs; };
    std::unique_ptr<JobSystem, decltype(destroy)> jobs(new JobSystem(config), destroy);
    if (!jobs->_scheduler->Initialize()) return false;
    static u64 nextGeneration = 0;
    jobs->_generation = ++nextGeneration;
    s_instance = jobs.release();
    return true;
}

void JobSystem::Shutdown()
{
    if (!s_instance || s_instance->_stopping) return;
    assert(IsMainThread());
    if (s_instance->_pumping)
    {
        // A completion may request shutdown, but the current callback must
        // return before we can release its queue or the scheduler.
        s_instance->_shutdown_requested = true;
        return;
    }
    s_instance->_stopping = true;
    s_instance->_scheduler->WaitAll(&ProcessMainThreadJobs);
    s_instance->_scheduler->Shutdown();
    delete s_instance;
    s_instance = nullptr;
}

bool JobSystem::IsRunning()
{
    return s_instance && s_instance->_scheduler && s_instance->_scheduler->IsRunning();
}

u32 JobSystem::GetWorkerCount()
{
    if (s_instance && s_instance->_scheduler)
    {
        return s_instance->_scheduler->GetWorkerCount();
    }
    return 0;
}

u32 JobSystem::GetActiveWorkerCount()
{
    if (s_instance && s_instance->_scheduler)
    {
        return s_instance->_scheduler->GetActiveWorkerCount();
    }
    return 0;
}

void JobSystem::WaitAll()
{
    if (s_instance && s_instance->_scheduler)
    {
        s_instance->_scheduler->WaitAll();
    }
}

void JobSystem::Wait(const JobHandle& handle)
{
    if (s_instance && s_instance->_scheduler)
    {
        s_instance->_scheduler->Wait(handle);
    }
}

void JobSystem::ProcessMainThreadJobs()
{
    if (!s_instance)
    {
        return;
    }
    
    if (s_instance->_pumping) return;
    s_instance->_pumping = true;
    for (;;)
    {
        Job job;
        {
            std::lock_guard<std::mutex> lock(s_instance->_main_thread_mutex);
            if (s_instance->_main_thread_jobs.empty()) break;
            job = std::move(s_instance->_main_thread_jobs.front());
            s_instance->_main_thread_jobs.pop();
        }
        // A completion is allowed to enqueue follow-up work.
        job.function(u32_invalid_id);
    }
    s_instance->_pumping = false;
    if (s_instance->_shutdown_requested) Shutdown();
}

bool JobSystem::IsMainThread()
{
    if (s_instance && s_instance->_scheduler)
    {
        return s_instance->_scheduler->IsMainThread();
    }
    return false;
}

bool JobSystem::IsWorkerThread()
{
    if (s_instance && s_instance->_scheduler)
    {
        return s_instance->_scheduler->IsWorkerThread();
    }
    return false;
}

u32 JobSystem::GetCurrentThreadIndex()
{
    if (s_instance && s_instance->_scheduler)
    {
        return s_instance->_scheduler->GetCurrentThreadIndex();
    }
    return u32_invalid_id;
}

} // namespace prism::jobsystem
