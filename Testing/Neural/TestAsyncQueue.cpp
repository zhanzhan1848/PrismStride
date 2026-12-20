#include "Runtime/AsyncQueue.h"

#include <array>
#include <iostream>
#include <latch>
#include <thread>

using namespace prism::neural;

namespace {

int failures = 0;

void Check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        ++failures;
    }
}

AsyncResult Execute(const std::shared_ptr<const void>& lease) {
    const auto data = std::static_pointer_cast<const std::array<float, 2>>(lease);
    return {{}, {}, {(*data)[0] + (*data)[1]}, 0};
}

void CheckBusyAndOutOfOrder() {
    AsyncQueue queue(2, 16);
    auto data = std::make_shared<std::array<float, 2>>(std::array{2.f, 3.f});
    std::weak_ptr<const void> lifetime = data;
    std::latch running(1), resume(1);
    Ticket first, second, rejected;
    RequestKey a{ClockDomain::Render, 1, 10, 1, 14, 15, 1, 2, 3};
    RequestKey b{ClockDomain::Simulation, 1, 11, 2, 3, 4, 2, 2, 3};
    AsyncRequest slow{a, WorkClass::Foreground, std::move(data), 8,
        [&](const auto& lease) {
            running.count_down();
            resume.wait();
            return Execute(lease);
        }};
    Check(static_cast<bool>(queue.Submit(std::move(slow), first)), "submit slow foreground request");
    std::thread worker([&] { queue.RunOne(); });
    running.wait();

    auto secondInput = std::make_shared<const std::array<float, 2>>(std::array{3.f, 4.f});
    AsyncRequest fast{b, WorkClass::Foreground, secondInput, 8, Execute};
    Check(static_cast<bool>(queue.Submit(std::move(fast), second)), "submit second request");
    AsyncRequest overflow{{}, WorkClass::Background, secondInput, 8, Execute};
    Check(queue.Submit(std::move(overflow), rejected).error == Error::Busy &&
          overflow.inputLease && rejected.queue == 0, "rejection keeps the caller's lease and ticket");

    AsyncResult result;
    Check(queue.RunOne() && queue.Poll(second, result) == PollState::Complete &&
          result.key == b && result.output == std::vector{7.f}, "second request completes first");
    Check(queue.Poll(second, result) == PollState::Unknown, "a result can be consumed once");
    Check(queue.Cancel(first) && !queue.Cancel(first) && !lifetime.expired(),
          "in-flight cancellation retains its owned lease");
    Check(queue.Poll(first, result) == PollState::Pending, "in-flight cancellation cannot publish early");
    resume.count_down();
    worker.join();
    Check(lifetime.expired(), "completed cancellation released its lease");
    Check(queue.Poll(first, result) == PollState::Complete && result.key == a &&
          result.status.error == Error::Cancelled && result.output.empty(), "cancelled output cannot publish");
    queue.Close();
    queue.Close();
    Check(!queue.RunOne() && queue.Submit(std::move(overflow), rejected).error == Error::Closed,
          "closed queue rejects work");
}

void CheckRevisionsAndTransfer() {
    for (u64 epoch = 1; epoch <= 20; ++epoch) {
        AsyncQueue queue(3, 16), other(3, 16);
        Ticket background, realtime, tooManyBytes;
        const auto data = std::make_shared<const std::array<float, 2>>(std::array{2.f, 3.f});
        RequestKey key{ClockDomain::Simulation, epoch, 10, epoch, 100, 101, 1, epoch, epoch};
        AsyncRequest staged{key, WorkClass::Background, data, 8,
            [](const auto& lease) {
                auto copy = std::make_shared<const std::array<float, 2>>(
                    *std::static_pointer_cast<const std::array<float, 2>>(lease));
                auto result = Execute(copy);
                result.transferBytes = sizeof(*copy);
                return result;
            }};
        Check(static_cast<bool>(queue.Submit(std::move(staged), background)), "queue staged input");
        key.sequence = 2;
        Check(static_cast<bool>(queue.Submit({key, WorkClass::Foreground, data, 8, Execute}, realtime)),
              "queue shared lease after background input");
        Check(queue.Submit({key, WorkClass::Background, data, 8, Execute}, tooManyBytes).error ==
                  Error::BudgetExceeded, "input budget applies before capacity is reached");
        AsyncResult a, b;
        Check(other.Poll(realtime, a) == PollState::Unknown, "ticket cannot cross queues");
        Check(queue.RunOne() && queue.Poll(background, b) == PollState::Pending,
              "foreground input wins admission");
        Check(queue.Poll(realtime, a) == PollState::Complete && queue.RunOne() &&
              queue.Poll(background, b) == PollState::Complete, "both transfer paths complete");
        Check(a.key == key && b.key.epoch == epoch && a.output == b.output &&
              a.transferBytes == 0 && b.transferBytes == sizeof(*data), "transfer outputs and byte counts");
        Check(static_cast<bool>(queue.Submit({key, WorkClass::Foreground, data, 8, Execute}, realtime)),
              "queue pre-loss request");
        queue.DeviceLost();
        Check(queue.Poll(realtime, a) == PollState::Complete && a.status.error == Error::DeviceLost &&
              a.output.empty() && queue.Submit({key, WorkClass::Foreground, data, 8, Execute},
              realtime).error == Error::DeviceLost, "retired device cannot publish or accept work");
    }
}

void CheckLossDuringFlight() {
    AsyncQueue queue(2, 16);
    std::latch running(1), resume(1);
    auto input = std::make_shared<const std::array<float, 2>>(std::array{2.f, 3.f});
    std::weak_ptr<const void> lifetime = input;
    Ticket flight, waiting;
    const RequestKey simulation{ClockDomain::Simulation, 2, 3, 4, 17, 18, 1, 4, 8};
    Check(static_cast<bool>(queue.Submit(
        {simulation, WorkClass::Foreground, std::move(input), 8, [&](const auto& lease) {
            running.count_down();
            resume.wait();
            return Execute(lease);
        }}, flight)), "submit work that will lose its device");
    std::thread worker([&] { queue.RunOne(); });
    running.wait();
    Check(static_cast<bool>(queue.Submit({{}, WorkClass::Background, {}, 0, Execute}, waiting)),
          "queue a background request behind active simulation");
    queue.DeviceLost();
    AsyncResult result;
    Check(queue.Poll(waiting, result) == PollState::Complete && result.status.error == Error::DeviceLost,
          "queued background work is rejected after loss");
    Check(queue.Poll(flight, result) == PollState::Pending && !lifetime.expired(),
          "loss cannot recycle device input while work is executing");
    resume.count_down();
    worker.join();
    Check(queue.Poll(flight, result) == PollState::Complete && result.key == simulation &&
          result.status.error == Error::DeviceLost && result.output.empty() && lifetime.expired(),
          "the in-flight result is rejected after the worker releases its lease");
}

} // namespace

int main() {
    CheckBusyAndOutOfOrder();
    CheckRevisionsAndTransfer();
    CheckLossDuringFlight();
    if (failures == 0) std::cout << "Verified bounded requests, completion, two transfers and 20 revisions\n";
    return failures == 0 ? 0 : 1;
}
