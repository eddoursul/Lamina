// tests/server/queue_restart_test.cpp - the batch path's wait for the control lines while the engine starts again
// (LaminaEngine::take_control, src/server/engine_batch.cpp): the request keeps the lines and its heartbeat, sleeps
// rather than spins, and goes on once the engine is up; one whose client leaves meanwhile gives them back; one whose
// engine nobody starts again ends, not sent (CPU only: an engine that is starting, never started).
#include "check.hpp"
#include "engine.hpp"
#include "thread_cpu.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

using namespace lamina;

namespace {

/// an engine adapter in the middle of a start (alive once `up`), its heartbeat every 0.5 s
class Restarting : public LaminaEngine {
public:
    Restarting() : LaminaEngine({}, "", true) { queue_beat_s_ = 0.5; }
    std::atomic<bool> up{false}, restarting{true};
    std::atomic<int> beats{0};
    bool alive() override { return up.load(); }
    bool starting() const override { return restarting.load(); }
    bool lines(Cancel& cancel, Hold& ctl) {
        return take_control(cancel, 64, ctl, false, [this] {
            ++beats;
            return true;
        });
    }
};

}   // namespace

int main() {
    {   // through a start: the lines kept, the heartbeat on, asleep, and the request on once the engine is up
        Restarting eng;
        Cancel cancel;
        Hold ctl;
        bool got = false;
        double cpu = 0.0;
        std::thread waiter([&] {
            const double c0 = thread_cpu_ms();
            got = eng.lines(cancel, ctl);
            cpu = thread_cpu_ms() - c0;
        });
        std::this_thread::sleep_for(std::chrono::seconds(3));
        CHECK(eng.admission().first == 0);   // it is out of the line: it has the lines
        const int beats = eng.beats.load();
        eng.up = true;
        waiter.join();
        CHECK(got && ctl);
        CHECK(beats >= 2);   // (every 0.5 s over 3 s)
        CHECK(cpu < 150.0);
        std::printf("queue_restart_test: 3 s through a start: %d heartbeats, %.0f ms of CPU\n", beats, cpu);

        Cancel other;   // the lines are taken: a second request waits for them in line, then has them
        Hold ctl2;
        bool got2 = false;
        std::thread second([&] { got2 = eng.lines(other, ctl2); });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(eng.admission().first == 1);
        ctl.release();
        second.join();
        CHECK(got2 && ctl2);
    }

    {   // the client leaves during the start: false, the lines given back
        Restarting eng;
        Cancel cancel;
        Hold ctl;
        bool got = true;
        std::thread waiter([&] { got = eng.lines(cancel, ctl); });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        cancel.set();
        waiter.join();
        CHECK(!got && !ctl);
        Cancel next;
        Hold ctl2;
        eng.up = true;
        CHECK(eng.lines(next, ctl2) && ctl2);
    }

    {   // nobody starts the engine again (#1012): the request ends, not sent, and holds nothing
        Restarting eng;
        Cancel cancel;
        Hold ctl;
        bool died = false;
        std::thread waiter([&] {
            try {
                eng.lines(cancel, ctl);
            } catch (const EngineDied&) {
                died = true;
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        eng.restarting = false;
        waiter.join();
        CHECK(died && !ctl);
    }

    if (fails) return 1;
    std::printf("queue_restart_test: ok\n");
    return 0;
}
