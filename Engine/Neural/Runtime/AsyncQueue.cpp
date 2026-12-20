#include "AsyncQueue.h"

#include <algorithm>
#include <atomic>
#include <utility>

namespace prism::neural {
namespace {

std::atomic<u64> nextQueueId{1};

Status StopStatus(Error error) {
    return {error, error == Error::DeviceLost ? "execution device was lost" : "request was cancelled"};
}

} // namespace

AsyncQueue::AsyncQueue(std::size_t capacity, std::size_t maxRetainedBytes)
    : queueId_(nextQueueId.fetch_add(1, std::memory_order_relaxed)),
      capacity_(capacity), maxBytes_(maxRetainedBytes) {}

AsyncQueue::~AsyncQueue() { Close(); }

Status AsyncQueue::Submit(AsyncRequest&& request, Ticket& ticket) {
    std::scoped_lock lock(mutex_);
    if (deviceLost_) return StopStatus(Error::DeviceLost);
    if (closed_) return {Error::Closed, "execution queue is closed"};
    if (!request.execute) return {Error::Unsupported, "request has no executor"};
    if (entries_.size() == capacity_) return {Error::Busy, "execution queue is full"};
    if (request.retainedBytes > maxBytes_ - heldBytes_) {
        return {Error::BudgetExceeded, "request exceeds the queue memory allowance"};
    }
    const auto id = next_++;
    auto& entry = entries_.emplace_back();
    entry.id = id;
    heldBytes_ += request.retainedBytes;
    entry.request = std::move(request);
    ticket = {queueId_, id};
    return {};
}

bool AsyncQueue::RunOne() {
    std::unique_lock lock(mutex_);
    const auto queued = [](const Entry& entry) { return entry.state == State::Queued; };
    auto next = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) {
        return queued(entry) && entry.request.priority == WorkClass::Foreground;
    });
    if (next == entries_.end()) next = std::find_if(entries_.begin(), entries_.end(), queued);
    if (next == entries_.end()) return false;
    auto& entry = *next;
    entry.state = State::InFlight;
    ++running_;
    auto execute = std::move(entry.request.execute);
    auto lease = std::move(entry.request.inputLease);
    lock.unlock();

    AsyncResult result;
    try {
        result = execute(lease);
    } catch (...) {
        result.status = {Error::BackendFailure, "execution callback failed"};
    }
    // Release outside the mutex because this can call external destructors.
    execute = {};
    lease.reset();

    lock.lock();
    result.key = entry.request.key;
    if (entry.stop != Error::None) {
        result.status = StopStatus(entry.stop);
    }
    if (!result.status) result.output.clear();
    entry.result = std::move(result);
    ReleaseInput(entry);
    entry.state = State::Complete;
    --running_;
    drained_.notify_all();
    return true;
}

AsyncQueue::EntryIterator AsyncQueue::Find(Ticket ticket) {
    if (ticket.queue != queueId_) return entries_.end();
    return std::find_if(entries_.begin(), entries_.end(),
                        [&](const Entry& entry) { return entry.id == ticket.sequence; });
}

PollState AsyncQueue::Poll(Ticket ticket, AsyncResult& out) {
    std::list<Entry> retired;
    {
        std::scoped_lock lock(mutex_);
        const auto item = Find(ticket);
        if (item == entries_.end()) return PollState::Unknown;
        if (item->state != State::Complete) return PollState::Pending;
        ReleaseInput(*item);
        retired.splice(retired.end(), entries_, item);
    }
    out = std::move(retired.front().result);
    return PollState::Complete;
}

bool AsyncQueue::Cancel(Ticket ticket) {
    std::scoped_lock lock(mutex_);
    const auto item = Find(ticket);
    if (item == entries_.end() || item->stop != Error::None || item->state == State::Complete) {
        return false;
    }
    Interrupt(*item, Error::Cancelled);
    return true;
}

void AsyncQueue::DeviceLost() {
    std::scoped_lock lock(mutex_);
    deviceLost_ = true;
    for (auto& entry : entries_) Interrupt(entry, Error::DeviceLost);
}

void AsyncQueue::Close() {
    std::list<Entry> retired;
    {
        std::unique_lock lock(mutex_);
        closed_ = true;
        for (auto& entry : entries_) Interrupt(entry, Error::Cancelled);
        drained_.wait(lock, [&] { return running_ == 0; });
        retired.splice(retired.end(), entries_);
        heldBytes_ = 0;
    }
}

void AsyncQueue::Interrupt(Entry& entry, Error error) {
    if (entry.stop != Error::None) return;
    entry.stop = error;
    if (entry.state == State::InFlight) return;
    entry.result = {entry.request.key, StopStatus(error), {}};
    // Queued cancellation holds the lease until Poll or Close. Work already
    // dispatched retains its lease until the host confirms execution ended.
    entry.state = State::Complete;
}

void AsyncQueue::ReleaseInput(Entry& entry) {
    heldBytes_ -= entry.request.retainedBytes;
    entry.request.retainedBytes = 0;
}

} // namespace prism::neural
