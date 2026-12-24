#pragma once

#include "CommonHeaders.h"
#include "JobTypes.h"
#include "Utilities/Vector.h"
#include <optional>
#include <mutex>
#include <deque>

namespace prism::jobsystem {

template<typename T>
class WorkStealingQueue
{
public:
    explicit WorkStealingQueue(u32 capacity = 1024);
    ~WorkStealingQueue();
    
    DISABLE_COPY(WorkStealingQueue);
    DISABLE_MOVE(WorkStealingQueue);
    
    void Push(T item);
    std::optional<T> Pop();      // LIFO from owner thread
    std::optional<T> Steal();    // FIFO from thief threads
    bool Empty() const;
    u32 Size() const;
    u32 Capacity() const;
    void Clear();
    
private:
    friend class JobScheduler;
    bool TryPush(const T& item, bool owner_only);

    mutable std::mutex _mutex;
    utl::vector<T> _owner_only;
    std::deque<T> _deque;
    u32 _capacity;
};

// Job queue stores pointers to Job objects
// Jobs are managed externally (e.g., in a job pool)
using JobQueue = WorkStealingQueue<Job*>;

} // namespace prism::jobsystem
