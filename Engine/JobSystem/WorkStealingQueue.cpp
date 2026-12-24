#include "WorkStealingQueue.h"

namespace prism::jobsystem {

// ============================================================================
// Simple Mutex-Protected Work-Stealing Queue
// Correctness over performance - suitable for game engine job systems
// ============================================================================

template<typename T>
WorkStealingQueue<T>::WorkStealingQueue(u32 capacity)
    : _capacity(capacity)
{
}

template<typename T>
WorkStealingQueue<T>::~WorkStealingQueue()
{
}

template<typename T>
void WorkStealingQueue<T>::Push(T item)
{
    (void)TryPush(item, false);
}

template<typename T>
bool WorkStealingQueue<T>::TryPush(const T& item, bool owner_only)
{
    // Reserve and publish under the same lock as Pop and Steal. Both kinds
    // share one bound, and jobs already removed no longer occupy a slot.
    std::lock_guard<std::mutex> lock(_mutex);
    if (_owner_only.size() + _deque.size() >= _capacity)
        return false;
    if (owner_only)
        _owner_only.push_back(item);
    else
        _deque.push_back(item);
    return true;
}

template<typename T>
std::optional<T> WorkStealingQueue<T>::Pop()
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (!_owner_only.empty())
    {
        T item = _owner_only.back();
        _owner_only.resize(_owner_only.size() - 1);
        return item;
    }
    if (_deque.empty())
    {
        return std::nullopt;
    }
    T item = _deque.back();
    _deque.pop_back();
    return item;
}

template<typename T>
std::optional<T> WorkStealingQueue<T>::Steal()
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (_deque.empty())
    {
        return std::nullopt;
    }
    T item = _deque.front();
    _deque.pop_front();
    return item;
}

template<typename T>
bool WorkStealingQueue<T>::Empty() const
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _owner_only.empty() && _deque.empty();
}

template<typename T>
u32 WorkStealingQueue<T>::Size() const
{
    std::lock_guard<std::mutex> lock(_mutex);
    return static_cast<u32>(_owner_only.size() + _deque.size());
}

template<typename T>
u32 WorkStealingQueue<T>::Capacity() const
{
    return _capacity;
}

template<typename T>
void WorkStealingQueue<T>::Clear()
{
    std::lock_guard<std::mutex> lock(_mutex);
    _owner_only.clear();
    _deque.clear();
}

// Explicit template instantiation for Job* pointers
template class WorkStealingQueue<Job*>;

// Explicit template instantiation for unsigned int (used in tests)
template class WorkStealingQueue<unsigned int>;

} // namespace prism::jobsystem
