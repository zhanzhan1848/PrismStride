#include "TestFramework.h"
#include "Engine/JobSystem/WorkStealingQueue.h"
#include "Engine/JobSystem/JobScheduler.h"
#include "Engine/JobSystem/JobSystem.h"
#include <thread>
#include <vector>
#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <time.h>
#endif

using namespace Engine::Test;
using namespace prism::jobsystem;

namespace {

TestResult TestWorkStealingQueueBasicPushPop()
{
    WorkStealingQueue<u32> queue(64);
    
    TEST_ASSERT(queue.Empty(), "Queue should be empty initially");
    TEST_ASSERT_EQ(0u, queue.Size(), "Queue size should be 0");
    
    queue.Push(42);
    TEST_ASSERT(!queue.Empty(), "Queue should not be empty after push");
    TEST_ASSERT_EQ(1u, queue.Size(), "Queue size should be 1");
    
    auto result = queue.Pop();
    TEST_ASSERT(result.has_value(), "Pop should return a value");
    TEST_ASSERT_EQ(42u, result.value(), "Popped value should be 42");
    TEST_ASSERT(queue.Empty(), "Queue should be empty after pop");
    
    return TestResult::Passed;
}

TestResult TestWorkStealingQueueMultiplePushPop()
{
    WorkStealingQueue<u32> queue(128);
    
    for (u32 i = 0; i < 100; ++i)
    {
        queue.Push(i);
    }
    
    TEST_ASSERT_EQ(100u, queue.Size(), "Queue size should be 100");
    
    for (u32 i = 100; i > 0; --i)
    {
        auto result = queue.Pop();
        TEST_ASSERT(result.has_value(), "Pop should return a value");
        TEST_ASSERT_EQ(i - 1, result.value(), "Popped value should match");
    }
    
    TEST_ASSERT(queue.Empty(), "Queue should be empty");
    
    return TestResult::Passed;
}

TestResult TestWorkStealingQueueSteal()
{
    WorkStealingQueue<u32> queue(128);
    
    for (u32 i = 0; i < 50; ++i)
    {
        queue.Push(i);
    }
    
    for (u32 i = 0; i < 25; ++i)
    {
        auto result = queue.Steal();
        TEST_ASSERT(result.has_value(), "Steal should return a value");
        TEST_ASSERT_EQ(i, result.value(), "Stolen value should match FIFO order");
    }
    
    TEST_ASSERT_EQ(25u, queue.Size(), "Queue should have 25 items left");
    
    return TestResult::Passed;
}

#ifndef __EMSCRIPTEN__
TestResult TestWorkStealingQueueConcurrent()
{
    WorkStealingQueue<u32> queue(4096);
    std::atomic<u32> push_count{0};
    std::atomic<u32> pop_count{0};
    std::atomic<u32> steal_count{0};
    constexpr u32 num_items = 1000;
    
    std::thread pusher([&]() {
        for (u32 i = 0; i < num_items; ++i)
        {
            queue.Push(i);
            ++push_count;
        }
    });
    
    std::thread popper([&]() {
        while (pop_count.load() < num_items / 2)
        {
            auto result = queue.Pop();
            if (result.has_value())
            {
                ++pop_count;
            }
        }
    });
    
    std::thread stealer([&]() {
        while (steal_count.load() < num_items / 2)
        {
            auto result = queue.Steal();
            if (result.has_value())
            {
                ++steal_count;
            }
        }
    });
    
    pusher.join();
    popper.join();
    stealer.join();
    
    TEST_ASSERT_EQ(num_items, push_count.load(), "All items should be pushed");
    
    return TestResult::Passed;
}

#endif

#if defined(__EMSCRIPTEN__)

TestResult TestJobSchedulerInline()
{
    JobSchedulerConfig config;
    config.core_thread_count = 2;
    JobScheduler scheduler(config);
    TEST_ASSERT(scheduler.Initialize(), "Initialize the single-threaded scheduler");
    bool onCaller = true;
    u32 total = 0;
    const auto record = [&](u32 worker) {
        onCaller &= scheduler.IsMainThread() && !scheduler.IsWorkerThread() && worker == u32_invalid_id;
        ++total;
    };
    const auto one = scheduler.Submit([&](u32 worker) { record(worker); });
    const auto group = scheduler.SubmitParallel(5, [&](u32, u32 worker) { record(worker); });
    TEST_ASSERT(one.IsValid() && group.IsValid() && one.IsComplete() && group.IsComplete(),
                "WASM submissions must finish inline without a blocking wait");
    TEST_ASSERT(onCaller && total == 6 && group.GetCompletedCount() == 5, "Wrong inline execution");
    scheduler.Shutdown();
    return TestResult::Passed;
}

#else

using namespace std::chrono_literals;

struct WorkerGate
{
    std::mutex mutex;
    std::condition_variable changed;
    u32 arrived{}, workers{}, indices{};
    bool placed{true}, released{false};

    void Enter(u32 index, u32 worker)
    {
        std::unique_lock lock(mutex);
        ++arrived;
        if (worker < 4) workers |= 1u << worker;
        if (index < 4) indices |= 1u << index;
        placed &= index == worker;
        changed.notify_all();
        changed.wait(lock, [&] { return released; });
    }

    bool WaitFor(u32 count)
    {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, 10s, [&] { return arrived >= count; });
    }

    void Release()
    {
        std::lock_guard lock(mutex);
        released = true;
        changed.notify_all();
    }
};

TestResult TestJobSchedulerWakeup()
{
    for (const bool stealing : {false, true}) {
        JobSchedulerConfig config;
        config.core_thread_count = 4;
        config.enable_work_stealing = stealing;
        std::atomic<u32> actual{u32_invalid_id};
        JobScheduler scheduler(config);
        TEST_ASSERT(scheduler.Initialize(), "Initialize four workers");
        for (u32 round = 0; round != 6; ++round) {
            // A lone directed job must wake its owner even when every other queue is empty.
            const u32 target = round % 4;
            actual = u32_invalid_id;
            auto single = scheduler.Submit([&](u32 id) { actual = id; }, JobPriority::Normal,
                                           JobAffinity::Thread(target, true));
            TEST_ASSERT(single.IsValid() && single.WaitFor(10s) && actual.load() == target,
                        "Directed submission missed its sleeping worker");

            // Hold each arrival so that one fast worker cannot satisfy the whole test.
            auto gate = std::make_shared<WorkerGate>();
            std::array<JobHandle, 4> handles;
            const bool parallel = round % 3 == 0;
            const bool preferred = stealing && round % 3 == 1;
            if (parallel) {
                handles[0] = scheduler.SubmitParallel(4, [gate](u32 i, u32 id) { gate->Enter(i, id); });
            } else {
                for (u32 i = 0; i != 4; ++i) {
                    // Concentrate non-strict jobs on one queue to force three successful steals.
                    const auto affinity = preferred ? JobAffinity::Thread(0) : JobAffinity::Thread(i, round % 3 == 2);
                    handles[i] = scheduler.Submit([gate, i](u32 id) { gate->Enter(i, id); },
                                                  JobPriority::Normal, affinity);
                }
            }
            const bool ready = gate->WaitFor(4);
            const auto active = scheduler.GetActiveWorkerCount();
            gate->Release(); // Also release a partial group before reporting a timeout.
            TEST_ASSERT(ready && active == 4, "A burst failed to wake all four workers");
            for (u32 i = 0; i < (parallel ? 1u : 4u); ++i)
                TEST_ASSERT(handles[i].IsValid() && handles[i].WaitFor(10s) && !handles[i].HasFailed(),
                            "Incomplete burst");
            scheduler.WaitAll();
            TEST_ASSERT(gate->arrived == 4 && gate->workers == 15 && gate->indices == 15,
                        "Missing or repeated worker or job index");
            TEST_ASSERT(parallel || preferred || gate->placed, "A directed job ran on the wrong worker");
        }
        scheduler.Shutdown();
    }
    return TestResult::Passed;
}

TestResult TestJobSchedulerNestedWait()
{
    JobSchedulerConfig config;
    config.core_thread_count = 1;
    std::atomic<u32> calls{0};
    std::atomic<bool> childFinished{false};
    JobScheduler scheduler(config);
    TEST_ASSERT(scheduler.Initialize(), "Start a single worker");
    auto parent = scheduler.Submit([&](u32) {
        const auto child = scheduler.SubmitParallel(7, [&](u32, u32 worker) {
            if (worker == 0 && scheduler.IsWorkerThread()) ++calls;
        });
        scheduler.Wait(child); // The sole worker must help instead of sleeping behind its own children.
        childFinished = child.IsValid() && child.GetCompletedCount() == 7 && !child.HasFailed();
    });
    TEST_ASSERT(parent.IsValid() && scheduler.WaitFor(parent, 10s), "Nested wait failed to make progress");
    scheduler.WaitAll();
    TEST_ASSERT(childFinished.load() && calls.load() == 7, "Parent returned before its children completed");
    const auto empty = scheduler.SubmitParallel(0, [&](u32, u32) { ++calls; });
    TEST_ASSERT(empty.IsValid() && empty.IsComplete() && calls.load() == 7, "Empty batch created work");
    scheduler.Shutdown();
    return TestResult::Passed;
}

TestResult TestJobSchedulerDrainRestart()
{
    JobSchedulerConfig config;
    config.core_thread_count = 1;
    config.max_jobs_per_queue = 32;
    std::array<std::atomic<u32>, 32> calls{};
    JobScheduler scheduler(config);
    for (u32 cycle = 1; cycle <= 3; ++cycle) {
        TEST_ASSERT(scheduler.Initialize(), "Restart after shutdown");
        auto gate = std::make_shared<WorkerGate>();
        const auto first = scheduler.Submit([gate](u32 worker) { gate->Enter(0, worker); });
        const bool started = gate->WaitFor(1);
        // The running blocker occupies no queue slot. The complete burst fits exactly.
        const auto burst = scheduler.SubmitParallel(32, [&](u32 i, u32) { ++calls[i]; });
        gate->Release();
        scheduler.Shutdown();
        TEST_ASSERT(started && first.IsValid() && first.IsComplete(), "Blocked worker did not finish");
        TEST_ASSERT(burst.IsValid() && burst.IsComplete() && !burst.HasFailed() && burst.GetCompletedCount() == 32,
                    "Shutdown dropped accepted work");
        for (const auto& count : calls)
            TEST_ASSERT_EQ(cycle, count.load(), "Jobs must execute exactly once across restarts");
        TEST_ASSERT(!scheduler.IsRunning() && scheduler.GetWorkerCount() == 0, "Workers survived shutdown");
        scheduler.Shutdown();
    }
    TEST_ASSERT(scheduler.Initialize(), "Restart an idle scheduler");
    scheduler.Shutdown();
    return TestResult::Passed;
}

TestResult TestJobSchedulerFullQueue()
{
    JobSchedulerConfig config;
    config.core_thread_count = 1;
    config.max_jobs_per_queue = 1;
    std::atomic<u32> accepted{0}, unexpected{0};
    JobScheduler scheduler(config);
    TEST_ASSERT(scheduler.Initialize(), "Start a worker with one queue slot");
    auto gate = std::make_shared<WorkerGate>();
    const auto blocker = scheduler.Submit([gate](u32 id) { gate->Enter(0, id); });
    const bool started = gate->WaitFor(1);

    // Index zero fills the sole free slot. Rejected items complete immediately.
    const auto batch = scheduler.SubmitParallel(32, [&](u32 index, u32) {
        if (index == 0) ++accepted;
        else ++unexpected;
    });
    const auto normal = scheduler.Submit([&](u32) { ++unexpected; });
    const auto pinned = scheduler.Submit([&](u32) { ++unexpected; }, JobPriority::Normal,
                                         JobAffinity::Thread(0, true));
    const auto full = scheduler.SubmitParallel(3, [&](u32, u32) { ++unexpected; });
    const auto rejected = [](const JobHandle& handle, u32 count) {
        return handle.IsValid() && handle.HasFailed() && handle.IsComplete() &&
               handle.GetCompletedCount() == count && handle.GetTotalCount() == count;
    };
    const bool partial = batch.IsValid() && batch.HasFailed() && !batch.IsComplete() &&
                         batch.GetCompletedCount() == 31 && batch.GetTotalCount() == 32;
    const bool failed = rejected(normal, 1) && rejected(pinned, 1) && rejected(full, 3);
    const bool untouched = !accepted.load() && !unexpected.load();
    std::weak_ptr<WorkerGate> captured = gate;
    gate->Release();
    gate.reset();
    TEST_ASSERT(started && partial && failed && untouched, "Queue overflow must report each rejected item");
    scheduler.WaitAll();
    TEST_ASSERT(captured.expired(), "A completed job retained its capture until shutdown");
    TEST_ASSERT(blocker.IsComplete() && !blocker.HasFailed() && batch.IsComplete() && batch.HasFailed() &&
                batch.GetCompletedCount() == 32 && accepted.load() == 1 && !unexpected.load(),
                "Only the admitted prefix should run");

    const auto retry = scheduler.Submit([&](u32) { ++accepted; });
    scheduler.Shutdown();
    TEST_ASSERT(retry.IsValid() && retry.IsComplete() && !retry.HasFailed() && accepted.load() == 2,
                "A full queue must accept work again after draining");
    TEST_ASSERT(scheduler.Initialize(), "Restart after queue overflow");
    const auto fresh = scheduler.Submit([&](u32) { ++accepted; }, JobPriority::Normal, JobAffinity::Thread(0, true));
    scheduler.Shutdown();
    TEST_ASSERT(fresh.IsValid() && fresh.IsComplete() && !fresh.HasFailed() && accepted.load() == 3 && !unexpected.load(),
                "Rejected work or stale pending state survived restart");
    return TestResult::Passed;
}

#if defined(_WIN32) || defined(CLOCK_THREAD_CPUTIME_ID)
u64 WorkerCpuNanoseconds()
{
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user)) return u64_invalid_id;
    const auto ticks = [](FILETIME t) { return (u64(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
    return 100 * (ticks(kernel) + ticks(user));
#else
    timespec value{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0) return u64_invalid_id;
    return u64(value.tv_sec) * 1'000'000'000 + u64(value.tv_nsec);
#endif
}
#endif

TestResult TestJobSchedulerIdleCpu()
{
#if defined(_WIN32) || defined(CLOCK_THREAD_CPUTIME_ID)
    struct Sample {
        std::thread::id id;
        std::chrono::steady_clock::time_point wall;
        u64 cpu{};
    };
    for (const bool busyPeer : {false, true}) {
        // A job already running on another worker must not keep idle workers spinning.
        JobSchedulerConfig config;
        config.core_thread_count = busyPeer ? 2u : 1u;
        // Keep the peer and samples on distinct queues even on schedulers that steal pinned jobs.
        config.enable_work_stealing = !busyPeer;
        Sample before, after;
        JobScheduler scheduler(config);
        TEST_ASSERT(scheduler.Initialize(), "Start the idle worker");
        auto sample = [&](Sample& out) {
            const auto job = scheduler.Submit([&out](u32) {
                out = {std::this_thread::get_id(), std::chrono::steady_clock::now(), WorkerCpuNanoseconds()};
            }, JobPriority::Normal, JobAffinity::Thread(0, true));
            return job.IsValid() && job.WaitFor(10s);
        };
        auto gate = std::make_shared<WorkerGate>();
        if (busyPeer)
            scheduler.Submit([gate](u32 worker) { gate->Enter(1, worker); },
                             JobPriority::Normal, JobAffinity::Thread(1, true));
        const bool ready = !busyPeer || gate->WaitFor(1);
        const bool started = sample(before);
        std::this_thread::sleep_for(200ms);
        const bool woke = sample(after);
        gate->Release();
        scheduler.Shutdown();
        TEST_ASSERT(ready && started && woke && gate->placed, "Missing CPU sample or busy peer");
        const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(after.wall - before.wall).count();
        TEST_ASSERT(before.id == after.id && after.cpu != u64_invalid_id && after.cpu >= before.cpu && wall > 0,
                    "Invalid worker CPU samples");
        // Measure one worker, independent of other tests or process CPU. The wide
        // margin accommodates coarse CPU accounting and delayed CI scheduling.
        std::cout << " [busy_peer=" << busyPeer << " cpu_ns=" << after.cpu - before.cpu << " wall_ns=" << wall << "]";
        TEST_ASSERT(after.cpu - before.cpu < u64(wall) / 4, "Idle worker spent at least a quarter of the interval on CPU");
    }
    return TestResult::Passed;
#else
    return TestResult::Skipped;
#endif
}
#endif

TestResult TestJobSchedulerRejectedSubmissions()
{
    JobSchedulerConfig config;
    config.core_thread_count = 1;
    std::atomic<u32> calls{0};
    [[maybe_unused]] u32 remaining = 0;
    JobScheduler scheduler(config);
    TEST_ASSERT(scheduler.Initialize(), "Start the scheduler");
    const auto submit = [&](u32 target, bool strict) {
        return scheduler.Submit([&](u32) { ++calls; }, JobPriority::Normal, JobAffinity::Thread(target, strict));
    };
    TEST_ASSERT(!submit(1, true).IsValid() && !submit(u32_invalid_id, true).IsValid(),
                "An invalid strict target must not fall back");
#if defined(__EMSCRIPTEN__)
    TEST_ASSERT(!submit(0, true).IsValid(), "WASM has no worker for a strict target");
#endif
    scheduler.WaitAll();
    TEST_ASSERT_EQ(0u, calls.load(), "Rejected work executed");

#if !defined(__EMSCRIPTEN__) && (defined(__cpp_exceptions) || defined(_CPPUNWIND)) && \
    (!defined(_HAS_EXCEPTIONS) || _HAS_EXCEPTIONS)
    struct CopyError {};
    struct Task
    {
        u32& remaining;
        std::atomic<u32>& calls;
        Task(u32& budget, std::atomic<u32>& count) : remaining(budget), calls(count) {}
        Task(Task&&) noexcept = default;
        Task(const Task& other) : Task(other.remaining, other.calls)
        {
            if (!remaining) throw CopyError{};
            --remaining;
        }
        void operator()(u32, u32) const { ++calls; }
    };
    // Fail the producer's std::function copy before publishing any job and mid-batch.
    for (const u32 accepted : {0u, 2u}) {
        calls = 0;
        remaining = accepted;
        std::function<void(u32, u32)> task = Task(remaining, calls);
        bool threw = false;
        try {
            scheduler.SubmitParallel(4, std::move(task));
        } catch (const CopyError&) {
            threw = true;
        }
        scheduler.WaitAll();
        TEST_ASSERT(threw && calls.load() == accepted, "Failed batch must drain exactly its published prefix");
    }
#endif

    calls = 0;
    const auto fallback = submit(1, false);
    scheduler.Shutdown();
    TEST_ASSERT(fallback.IsValid() && fallback.IsComplete() && !fallback.HasFailed() && calls.load() == 1,
                "Non-strict fallback should still execute and drain");
    return TestResult::Passed;
}

TestResult TestJobSchedulerInitialize()
{
    JobSchedulerConfig config;
    config.core_thread_count = 2;
    config.max_thread_count = 4;
    
    JobScheduler scheduler(config);
    bool result = scheduler.Initialize();
    
    TEST_ASSERT(result, "Initialize should return true");
    TEST_ASSERT(scheduler.IsRunning(), "Scheduler should be running");
    TEST_ASSERT_EQ(2u, scheduler.GetWorkerCount(), "Should have 2 workers");
    
    scheduler.Shutdown();
    TEST_ASSERT(!scheduler.IsRunning(), "Scheduler should not be running after shutdown");
    
    return TestResult::Passed;
}

TestResult TestJobSchedulerSubmitAndWait()
{
    JobSchedulerConfig config;
    config.core_thread_count = 4;
    
    JobScheduler scheduler(config);
    TEST_ASSERT(scheduler.Initialize(), "Initialize should succeed");
    
    std::atomic<u32> counter{0};
    constexpr u32 num_jobs = 100;
    
    for (u32 i = 0; i < num_jobs; ++i)
    {
        scheduler.Submit([&counter](u32) {
            ++counter;
        }, JobPriority::Normal);
    }
    
    scheduler.WaitAll();
    
    TEST_ASSERT_EQ(num_jobs, counter.load(), "All jobs should have executed");
    
    scheduler.Shutdown();
    
    return TestResult::Passed;
}

TestResult TestJobSchedulerParallelFor()
{
    JobSchedulerConfig config;
    config.core_thread_count = 4;
    
    JobScheduler scheduler(config);
    TEST_ASSERT(scheduler.Initialize(), "Initialize should succeed");
    
    constexpr u32 num_iterations = 1000;
    std::atomic<u32> counter{0};
    
    auto handle = scheduler.SubmitParallel(num_iterations,
        [&counter]([[maybe_unused]] u32 index, [[maybe_unused]] u32 thread) {
            ++counter;
        });
    
    handle.Wait();
    
    TEST_ASSERT_EQ(num_iterations, counter.load(), "All iterations should execute");
    TEST_ASSERT(handle.IsComplete(), "Handle should show complete");
    TEST_ASSERT_FLOAT_EQ(1.0f, handle.GetProgress(), 0.001f, "Progress should be 100%");
    
    scheduler.Shutdown();
    
    return TestResult::Passed;
}

TestResult TestJobSystemSingleton()
{
    TEST_ASSERT(!JobSystem::IsRunning(), "JobSystem should not be running initially");
    
    bool init_result = JobSystem::Initialize(JobSchedulerConfig::Default());
    TEST_ASSERT(init_result, "Initialize should succeed");
    TEST_ASSERT(JobSystem::IsRunning(), "JobSystem should be running");
    TEST_ASSERT(JobSystem::GetWorkerCount() > 0, "Should have workers");
    TEST_ASSERT(JobSystem::Get() != nullptr, "Get should return instance");
    
    JobSystem::Shutdown();
    TEST_ASSERT(!JobSystem::IsRunning(), "JobSystem should not be running after shutdown");
    
    return TestResult::Passed;
}

TestResult TestJobSystemParallelFor()
{
    JobSystem::Initialize(JobSchedulerConfig::Default());
    
    constexpr u32 num_iterations = 500;
    std::vector<u32> results(num_iterations, 0);
    
    auto handle = JobSystem::ParallelFor(num_iterations, [&results](u32 i) {
        results[i] = i * 2;
    });
    
    handle.Wait();
    
    bool all_correct = true;
    for (u32 i = 0; i < num_iterations; ++i)
    {
        if (results[i] != i * 2)
        {
            all_correct = false;
            break;
        }
    }
    
    TEST_ASSERT(handle.IsComplete(), "Handle should be complete");
    TEST_ASSERT(all_correct, "All results should be correct");
    
    JobSystem::Shutdown();
    
    return TestResult::Passed;
}

TestResult TestJobSystemSchedule()
{
    JobSystem::Initialize(JobSchedulerConfig::Default());
    
    std::atomic<u32> counter{0};
    constexpr u32 num_jobs = 50;
    std::vector<JobHandle> handles;
    handles.reserve(num_jobs);
    
    for (u32 i = 0; i < num_jobs; ++i)
    {
        handles.push_back(JobSystem::Schedule([&counter]() {
            ++counter;
        }));
    }
    
    JobSystem::WaitAll();
    
    TEST_ASSERT_EQ(num_jobs, counter.load(), "All scheduled jobs should execute");
    
    for (const auto& handle : handles)
    {
        TEST_ASSERT(handle.IsComplete(), "All handles should be complete");
    }
    
    JobSystem::Shutdown();
    
    return TestResult::Passed;
}

TestResult TestJobSystemMainThreadSchedule()
{
    JobSystem::Initialize(JobSchedulerConfig::Default());
    
    std::atomic<bool> executed{false};
    
    auto handle = JobSystem::ScheduleOnMainThread([&executed]() {
        executed = true;
    });
    
    TEST_ASSERT(!executed.load(), "Job should not execute immediately");
    
    JobSystem::ProcessMainThreadJobs();
    
    TEST_ASSERT(executed.load(), "Job should have executed on main thread");
    TEST_ASSERT(handle.IsComplete(), "Handle should be complete");
    
    JobSystem::Shutdown();
    
    return TestResult::Passed;
}

TestResult TestJobHandleProgress()
{
    JobSchedulerConfig config;
    config.core_thread_count = 2;
    
    JobScheduler scheduler(config);
    scheduler.Initialize();
    
    constexpr u32 num_jobs = 100;
    auto handle = scheduler.SubmitParallel(num_jobs, [](u32, u32) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    });
    
    handle.Wait();
    
    TEST_ASSERT_FLOAT_EQ(1.0f, handle.GetProgress(), 0.01f, "Progress should end at 1");
    TEST_ASSERT_EQ(num_jobs, handle.GetCompletedCount(), "Completed count should match");
    TEST_ASSERT_EQ(num_jobs, handle.GetTotalCount(), "Total count should match");
    
    scheduler.Shutdown();
    
    return TestResult::Passed;
}

TestResult TestJobPriority()
{
    JobSchedulerConfig config;
    config.core_thread_count = 2;
    
    JobScheduler scheduler(config);
    scheduler.Initialize();
    
    std::atomic<u32> counter{0};
    constexpr u32 num_jobs = 10;
    
    for (u32 i = 0; i < num_jobs; ++i)
    {
        scheduler.Submit([&counter]([[maybe_unused]] u32 thread) {
            ++counter;
        }, JobPriority::Normal);
    }
    
    scheduler.WaitAll();
    
    TEST_ASSERT_EQ(num_jobs, counter.load(), "All jobs should execute");
    
    scheduler.Shutdown();
    
    return TestResult::Passed;
}

}

int main()
{
    std::cout << "\n========================================\n";
    std::cout << "Job System Unit Tests\n";
    std::cout << "========================================\n";
    
    TestSuite suite("JobSystem Tests");
    
    suite.AddTestCase(TestCase("WorkStealingQueue Basic Push/Pop", TestWorkStealingQueueBasicPushPop));
    suite.AddTestCase(TestCase("WorkStealingQueue Multiple Push/Pop", TestWorkStealingQueueMultiplePushPop));
    suite.AddTestCase(TestCase("WorkStealingQueue Steal", TestWorkStealingQueueSteal));
#if defined(__EMSCRIPTEN__)
    suite.AddTestCase(TestCase("JobScheduler inline WASM execution", TestJobSchedulerInline));
#else
    suite.AddTestCase(TestCase("WorkStealingQueue Concurrent", TestWorkStealingQueueConcurrent));
    suite.AddTestCase(TestCase("JobScheduler idle CPU", TestJobSchedulerIdleCpu));
    suite.AddTestCase(TestCase("JobScheduler wakeup and affinity", TestJobSchedulerWakeup));
    suite.AddTestCase(TestCase("JobScheduler nested wait", TestJobSchedulerNestedWait));
    suite.AddTestCase(TestCase("JobScheduler drain and restart", TestJobSchedulerDrainRestart));
    suite.AddTestCase(TestCase("JobScheduler bounded queue", TestJobSchedulerFullQueue));
#endif
    suite.AddTestCase(TestCase("JobScheduler rejected submissions", TestJobSchedulerRejectedSubmissions));
    suite.AddTestCase(TestCase("JobScheduler Initialize", TestJobSchedulerInitialize));
    suite.AddTestCase(TestCase("JobScheduler Submit and Wait", TestJobSchedulerSubmitAndWait));
    suite.AddTestCase(TestCase("JobScheduler ParallelFor", TestJobSchedulerParallelFor));
    suite.AddTestCase(TestCase("JobSystem Singleton", TestJobSystemSingleton));
    suite.AddTestCase(TestCase("JobSystem ParallelFor", TestJobSystemParallelFor));
    suite.AddTestCase(TestCase("JobSystem Schedule", TestJobSystemSchedule));
    suite.AddTestCase(TestCase("JobSystem MainThread Schedule", TestJobSystemMainThreadSchedule));
    suite.AddTestCase(TestCase("JobHandle Progress", TestJobHandleProgress));
    suite.AddTestCase(TestCase("Job Priority", TestJobPriority));
    
    auto stats = suite.RunAllTests();
    
    return (stats.failedTests > 0) ? 1 : 0;
}
