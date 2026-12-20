#pragma once

#include "Session.h"

#include <condition_variable>
#include <functional>
#include <list>
#include <mutex>

namespace prism::neural {

enum class ClockDomain { Render, Simulation, Offline };
enum class WorkClass { Foreground, Background };

struct RequestKey {
    ClockDomain clock = ClockDomain::Offline;
    u64 epoch = 0;
    u64 owner = 0;
    u64 ownerEpoch = 0;
    u64 source = 0;
    u64 target = 0;
    u64 sequence = 0;
    u64 modelRevision = 0;
    u64 inputRevision = 0;
    bool operator==(const RequestKey&) const = default;
};

struct AsyncResult {
    RequestKey key;
    Status status;
    std::vector<f32> output;
    std::size_t transferBytes = 0;
};

struct AsyncRequest {
    RequestKey key;
    WorkClass priority = WorkClass::Foreground;
    std::shared_ptr<const void> inputLease;
    std::size_t retainedBytes = 0;
    std::function<AsyncResult(const std::shared_ptr<const void>&)> execute;
};

struct Ticket {
    u64 queue = 0;
    u64 sequence = 0;
};

enum class PollState { Pending, Complete, Unknown };

/// A bounded queue with host-scheduled execution. Submit and Poll do not run
/// work. A legal host worker invokes RunOne after it has reserved a CPU or
/// device execution slot.
class AsyncQueue final {
public:
    AsyncQueue(std::size_t capacity, std::size_t maxRetainedBytes);
    ~AsyncQueue();
    AsyncQueue(const AsyncQueue&) = delete;
    AsyncQueue& operator=(const AsyncQueue&) = delete;

    Status Submit(AsyncRequest&& request, Ticket& ticket);
    bool RunOne();
    PollState Poll(Ticket ticket, AsyncResult& out);
    bool Cancel(Ticket ticket);
    void DeviceLost();
    void Close();

private:
    enum class State { Queued, InFlight, Complete };
    struct Entry {
        u64 id = 0;
        State state = State::Queued;
        AsyncRequest request;
        AsyncResult result;
        Error stop = Error::None;
    };

    using EntryIterator = std::list<Entry>::iterator;
    EntryIterator Find(Ticket ticket);
    void Interrupt(Entry& entry, Error error);
    void ReleaseInput(Entry& entry);

    const u64 queueId_;
    const std::size_t capacity_;
    const std::size_t maxBytes_;
    u64 next_ = 1;
    std::size_t heldBytes_ = 0;
    std::size_t running_ = 0;
    bool closed_ = false;
    bool deviceLost_ = false;
    std::list<Entry> entries_;
    std::mutex mutex_;
    std::condition_variable drained_;
};

} // namespace prism::neural
