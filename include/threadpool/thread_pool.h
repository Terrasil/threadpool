#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <concepts>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <mutex>
#include <condition_variable>

namespace te {
    /**
     * @brief Synchronization object used to wait for a selected set of tasks.
     *
     * A task group maintains an atomic counter containing the number of unfinished
     * tasks assigned to the group. It can be used independently from the global
     * thread pool wait state when only a subset of submitted work must be joined.
     *
     * The object must remain alive until every task associated with it has finished.
     */
    class task_group {
    private:
        /// Number of tasks registered in the group that have not completed yet.
        std::atomic<std::size_t> m_counter{0};

    public:
        /**
         * @brief Registers one additional unfinished task.
         */
        void add() noexcept {
            m_counter.fetch_add(1, std::memory_order_relaxed);
        }

        /**
         * @brief Marks one registered task as completed.
         *
         * Waiting threads are notified when the counter reaches zero.
         */
        void done() noexcept {
            if (m_counter.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                m_counter.notify_all();
            }
        }

        /**
         * @brief Blocks until all tasks registered in this group are completed.
         *
         * Uses C++ atomic wait/notify instead of a separate condition variable.
         */
        void wait() const noexcept {
            std::size_t value = m_counter.load(std::memory_order_acquire);
            while (value != 0) {
                m_counter.wait(value, std::memory_order_acquire);
                value = m_counter.load(std::memory_order_acquire);
            }
        }

        /**
         * @brief Checks whether the group contains no unfinished tasks.
         * @return true when the task counter is zero.
         */
        [[nodiscard]] bool empty() const noexcept {
            return m_counter.load(std::memory_order_acquire) == 0;
        }
    };

    namespace detail {
        /**
         * @brief Dynamically growing ring queue used as a worker-local task queue.
         *
         * The queue capacity is always a power of two, which allows wrapping indices
         * with a bit mask instead of a modulo operation.
         *
         * The owning worker removes tasks from the tail using pop(), while other
         * workers steal tasks from the head using steal(). This gives the owner LIFO
         * behavior and thieves FIFO behavior.
         *
         * Thread safety is intentionally provided by worker, not by this container.
         */
        template<typename T>
        class ring_queue {
        private:
            /// Storage whose capacity is always a power of two.
            std::vector<T> m_buffer;

            /// Bit mask used to wrap queue indices.
            std::size_t m_mask;

            /// Index of the oldest element available for stealing.
            std::size_t m_head{0};

            /// Index at which the next pushed element will be stored.
            std::size_t m_tail{0};

            /// Number of currently stored elements.
            std::size_t m_size{0};

            /**
             * @brief Advances an index and wraps it to the queue capacity.
             */
            [[nodiscard]] std::size_t increment(const std::size_t index) const noexcept {
                return (index + 1) & m_mask;
            }

            /**
             * @brief Moves an index backwards and wraps it to the queue capacity.
             */
            [[nodiscard]] std::size_t decrement(const std::size_t index) const noexcept {
                return (index - 1) & m_mask;
            }

            /**
             * @brief Doubles queue capacity while preserving the logical task order.
             */
            void grow() {
                const std::size_t oldCapacity = m_buffer.size();
                const std::size_t newCapacity = oldCapacity * 2;
                std::vector<T> newBuffer(newCapacity);
                const std::size_t firstChunk = std::min(m_size, oldCapacity - m_head);

                std::move(
                    m_buffer.begin() + static_cast<std::ptrdiff_t>(m_head),
                    m_buffer.begin() + static_cast<std::ptrdiff_t>(m_head + firstChunk),
                    newBuffer.begin()
                );
                std::move(
                    m_buffer.begin(),
                    m_buffer.begin() + static_cast<std::ptrdiff_t>(m_size - firstChunk),
                    newBuffer.begin() + static_cast<std::ptrdiff_t>(firstChunk)
                );

                m_buffer = std::move(newBuffer);
                m_mask = newCapacity - 1;
                m_head = 0;
                m_tail = m_size;
            }

        public:
            /**
             * @brief Creates an empty queue with the requested initial capacity.
             * @param capacity Initial capacity. Must be a non-zero power of two.
             * @throws std::invalid_argument if capacity is zero or not a power of two.
             */
            explicit ring_queue(const std::size_t capacity = 1)
                : m_buffer(capacity)
                , m_mask(capacity - 1)
            {
                if (capacity == 0 || !std::has_single_bit(capacity)) {
                    throw std::invalid_argument("thread_pool ring queue capacity must be a power of two");
                }
            }

            /**
             * @brief Pushes a task to the local end of the queue.
             *
             * The queue grows automatically when full.
             */
            void push(T&& task) {
                if (m_size == m_buffer.size()) grow();
                m_buffer[m_tail] = std::move(task);
                m_tail = increment(m_tail);
                ++m_size;
            }

            /**
             * @brief Removes the newest task from the queue.
             * @param out Receives the removed task.
             * @return true if a task was removed, otherwise false.
             */
            bool pop(T& out) {
                if (m_size == 0) return false;
                m_tail = decrement(m_tail);
                out = std::move(m_buffer[m_tail]);
                --m_size;
                return true;
            }

            /**
             * @brief Removes the oldest task from the queue for work stealing.
             * @param out Receives the stolen task.
             * @return true if a task was removed, otherwise false.
             */
            bool steal(T& out) {
                if (m_size == 0) return false;
                out = std::move(m_buffer[m_head]);
                m_head = increment(m_head);
                --m_size;
                return true;
            }

            /**
             * @brief Checks whether the queue contains no tasks.
             */
            [[nodiscard]] bool empty() const noexcept {
                return m_size == 0;
            }
        };

        /**
         * @brief Single worker owned by a thread pool.
         *
         * Each worker owns one thread and one local task queue. The worker always
         * tries its own queue first. When no local work is available, it asks the
         * pool to steal work from another worker. If no task can be acquired, the
         * thread sleeps on a condition variable until local work or a stop request
         * becomes available.
         */
        template<typename TaskType, typename ThreadType>
        class worker {
        private:
            /// Stable index of this worker inside the owning thread pool.
            std::size_t m_index{0};

            /// Worker index from which the next steal scan should begin.
            std::size_t m_nextVictim{0};

            /// Protects the local queue and worker sleep condition.
            std::mutex m_mutex;

            /// Used to sleep while the worker has no local work.
            std::condition_variable m_cv;

            /// Native thread object executing process().
            ThreadType m_thread{};

            /// Local task queue. Owner pops from the tail, thieves steal from the head.
            ring_queue<TaskType> m_queue;

            /// Controls worker lifetime independently from the thread stop token.
            std::atomic<bool> m_running{true};

        public:
            worker() = default;
            worker(const worker&) = delete;
            worker& operator=(const worker&) = delete;
            worker(worker&&) = delete;
            worker& operator=(worker&&) = delete;

            /**
             * @brief Starts the worker thread.
             * @param pool Owning thread pool used for stealing and task execution.
             */
            template<typename PoolType>
            void start(PoolType& pool) {
                m_thread = ThreadType([this, &pool](const std::stop_token& stopToken) {
                    process(stopToken, pool);
                });
            }

            /**
             * @brief Requests worker termination and joins its thread when supported.
             *
             * This function is called only after the pool has finished all accepted
             * tasks, so stopping a worker does not intentionally discard queued work.
             */
            void stop() noexcept {
                m_running.store(false, std::memory_order_release);
                if constexpr (requires(ThreadType& thread) { thread.request_stop(); }) {
                    m_thread.request_stop();
                }
                m_cv.notify_all();
                if constexpr (requires(ThreadType& thread) { thread.joinable(); thread.join(); }) {
                    if (m_thread.joinable()) m_thread.join();
                }
            }

            /**
             * @brief Adds a task to this worker's local queue and wakes it if needed.
             */
            void enqueue(TaskType&& task) {
                {
                    const std::scoped_lock lock(m_mutex);
                    m_queue.push(std::move(task));
                }
                m_cv.notify_one();
            }

            /**
             * @brief Pops the newest task from this worker's local queue.
             */
            bool pop(TaskType& outTask) {
                const std::scoped_lock lock(m_mutex);
                return m_queue.pop(outTask);
            }

            /**
             * @brief Attempts to steal the oldest task from this worker.
             *
             * A non-blocking mutex acquisition prevents thieves from waiting on a
             * busy victim and allows them to immediately continue scanning others.
             */
            bool steal(TaskType& outTask) {
                const std::unique_lock lock(m_mutex, std::try_to_lock);
                if (!lock.owns_lock()) return false;
                return m_queue.steal(outTask);
            }

            /// Returns this worker's index in the owning pool.
            [[nodiscard]] std::size_t index() const noexcept {
                return m_index;
            }

            /// Returns the first victim index for the next steal scan.
            [[nodiscard]] std::size_t next_victim() const noexcept {
                return m_nextVictim;
            }

            /// Assigns the stable worker index during pool initialization.
            void set_index(const std::size_t index) noexcept {
                m_index = index;
            }

            /// Sets the first victim index for the next steal scan.
            void set_next_victim(const std::size_t index) noexcept {
                m_nextVictim = index;
            }

        private:
            /**
             * @brief Main worker loop.
             *
             * Work is processed in the following order:
             * 1. Pop from the local queue.
             * 2. Attempt work stealing from another worker.
             * 3. Sleep until local work or a stop request is available.
             */
            template<typename PoolType>
            void process(const std::stop_token& stopToken, PoolType& pool) {
                TaskType task;

                while (!stopToken.stop_requested() && m_running.load(std::memory_order_acquire)) {
                    if (pop(task) || pool.steal(m_index, task)) {
                        pool.execute(task);
                        task = TaskType{};
                        continue;
                    }

                    std::unique_lock lock(m_mutex);
                    m_cv.wait(lock, [&] {
                        return stopToken.stop_requested()
                            || !m_running.load(std::memory_order_acquire)
                            || !m_queue.empty();
                    });
                }
            }
        };
    }

    /**
     * @brief Fixed-size work-stealing thread pool.
     *
     * Submitted tasks are distributed to worker-local queues using round robin.
     * A worker executes its own newest tasks first and may steal the oldest tasks
     * from other workers when idle. This keeps local execution cache-friendly while
     * still balancing uneven workloads between threads.
     *
     * @tparam TaskType Move-only callable task representation. It must be default
     * constructible and move assignable. The default is std::move_only_function<void()>.
     * @tparam ThreadType Thread implementation. The default is std::jthread.
     *
     * Destruction performs a graceful shutdown: all already accepted tasks are
     * completed before worker threads are stopped and joined.
     */
    template<
        typename TaskType = std::move_only_function<void()>,
        typename ThreadType = std::jthread
    >
    class thread_pool {
    private:
        static_assert(std::default_initializable<TaskType>);
        static_assert(std::is_move_assignable_v<TaskType>);

        /// Tracks all tasks accepted by the pool and powers wait().
        task_group m_taskGroup;

        /// Fixed set of worker threads and their local queues.
        std::vector<detail::worker<TaskType, ThreadType>> m_workers;

        /// Round-robin counter used to select a worker during enqueue().
        std::atomic<std::size_t> m_index{0};

        /// Indicates whether new tasks may still be submitted to the pool.
        std::atomic<bool> m_accepting{true};

        /// Serializes explicit stop calls and destruction shutdown.
        std::mutex m_stopMutex;

    public:
        /**
         * @brief Creates and starts a fixed number of worker threads.
         * @param threadCount Number of workers. A value of zero is normalized to one.
         *
         * The default uses std::thread::hardware_concurrency(). Worker startup is
         * exception safe: already started workers are stopped if creating a later
         * worker fails.
         */
        explicit thread_pool(std::size_t threadCount = std::thread::hardware_concurrency())
            : m_workers(threadCount == 0 ? 1 : threadCount)
        {
            const std::size_t workerCount = m_workers.size();
            for (std::size_t i = 0; i < workerCount; ++i) {
                m_workers[i].set_index(i);
                m_workers[i].set_next_victim((i + workerCount / 2) % workerCount);
            }

            try {
                for (auto& worker : m_workers) {
                    worker.start(*this);
                }
            } catch (...) {
                m_accepting.store(false, std::memory_order_release);
                for (auto& worker : m_workers) {
                    worker.stop();
                }
                throw;
            }
        }

        /**
         * @brief Gracefully stops the pool and joins all workers.
         */
        ~thread_pool() {
            stop();
        }

        thread_pool(const thread_pool&) = delete;
        thread_pool& operator=(const thread_pool&) = delete;
        thread_pool(thread_pool&&) = delete;
        thread_pool& operator=(thread_pool&&) = delete;

        /**
         * @brief Enqueues a callable for asynchronous execution.
         * @tparam F Callable type constructible as TaskType.
         * @param task Callable to execute.
         * @throws std::runtime_error if the pool no longer accepts new tasks.
         *
         * Tasks are assigned to workers using round robin. Every successfully
         * accepted task is included in the pool-wide wait() counter.
         *
         * An uncaught exception escaping a regular task results in std::terminate().
         * Use enqueue_future() when task exceptions should be propagated to the caller.
         */
        template<typename F>
            requires std::constructible_from<TaskType, F>
        void enqueue(F&& task) {
            if (!m_accepting.load(std::memory_order_acquire)) {
                throw std::runtime_error("enqueue called on a stopped thread_pool");
            }

            TaskType queuedTask(std::forward<F>(task));
            m_taskGroup.add();

            try {
                const std::size_t workerIndex = m_workers.size() == 1
                    ? 0
                    : m_index.fetch_add(1, std::memory_order_relaxed) % m_workers.size();
                m_workers[workerIndex].enqueue(std::move(queuedTask));
            } catch (...) {
                m_taskGroup.done();
                throw;
            }
        }

        /**
         * @brief Enqueues a task and associates it with an additional task group.
         * @param group Group whose counter is incremented before submission and
         * decremented after task completion.
         * @param task Callable to execute.
         *
         * The task participates in both the supplied group and the pool-wide wait().
         * The group object must outlive the submitted task.
         */
        template<typename F>
            requires std::constructible_from<TaskType, F>
        void enqueue(task_group& group, F&& task) {
            group.add();

            try {
                enqueue(TaskType{
                    [queuedTask = TaskType(std::forward<F>(task)), &group]() mutable {
                        try {
                            std::invoke(queuedTask);
                        } catch (...) {
                            group.done();
                            throw;
                        }
                        group.done();
                    }
                });
            } catch (...) {
                group.done();
                throw;
            }
        }

        /**
         * @brief Enqueues a callable and returns a future for its result.
         * @tparam F Callable type.
         * @param task Callable to execute.
         * @return Future containing the returned value, or future<void> for void tasks.
         *
         * Exceptions thrown by the callable are captured by the promise and rethrown
         * by std::future::get() instead of escaping through the worker thread.
         */
        template<typename F>
        auto enqueue_future(F&& task) -> std::future<std::invoke_result_t<std::decay_t<F>&>> {
            using Function = std::decay_t<F>;
            using Result = std::invoke_result_t<Function&>;

            std::promise<Result> promise;
            std::future<Result> future = promise.get_future();

            enqueue(TaskType{
                [promise = std::move(promise), function = Function(std::forward<F>(task))]() mutable {
                    try {
                        if constexpr (std::is_void_v<Result>) {
                            std::invoke(function);
                            promise.set_value();
                        } else {
                            promise.set_value(std::invoke(function));
                        }
                    } catch (...) {
                        promise.set_exception(std::current_exception());
                    }
                }
            });

            return future;
        }

        /**
         * @brief Blocks until every task currently tracked by the pool has completed.
         *
         * This does not stop the pool. New tasks may still be submitted while the
         * pool remains in the accepting state.
         */
        void wait() const noexcept {
            m_taskGroup.wait();
        }

        /**
         * @brief Gracefully shuts down the thread pool.
         *
         * The function first waits for all accepted tasks to finish, then prevents
         * further submissions and stops and joins every worker. Repeated calls are
         * harmless after shutdown has completed.
         */
        void stop() noexcept {
            const std::scoped_lock stopLock(m_stopMutex);
            if (!m_accepting.load(std::memory_order_acquire)) return;

            wait();
            m_accepting.store(false, std::memory_order_release);

            for (auto& worker : m_workers) {
                worker.stop();
            }
        }

        /**
         * @brief Returns the fixed number of worker threads owned by the pool.
         */
        [[nodiscard]] std::size_t thread_count() const noexcept {
            return m_workers.size();
        }

        /**
         * @brief Checks whether the pool currently accepts new tasks.
         */
        [[nodiscard]] bool accepting() const noexcept {
            return m_accepting.load(std::memory_order_acquire);
        }

    private:
        /**
         * @brief Executes one task and updates the pool-wide completion counter.
         *
         * Regular tasks are not an exception transport mechanism. If a task throws,
         * its completion is recorded and the process is terminated. enqueue_future()
         * wraps task exceptions before they reach this function.
         */
        void execute(TaskType& task) noexcept {
            try {
                std::invoke(task);
            } catch (...) {
                m_taskGroup.done();
                std::terminate();
            }
            m_taskGroup.done();
        }

        /**
         * @brief Attempts to steal one task for an idle worker.
         * @param stealerIndex Index of the worker requesting work.
         * @param outTask Receives the stolen task.
         * @return true if a task was stolen, otherwise false.
         *
         * Victims are scanned starting from the worker's rotating next-victim index.
         * Each victim mutex is acquired with try_to_lock, so stealing never waits on
         * another worker's queue lock. The start position is rotated after each scan
         * to avoid repeatedly favoring the same victim.
         */
        bool steal(const std::size_t stealerIndex, TaskType& outTask) {
            const std::size_t workerCount = m_workers.size();
            if (workerCount <= 1) return false;

            auto& stealer = m_workers[stealerIndex];
            const std::size_t start = stealer.next_victim();
            std::size_t victimIndex = start;

            for (std::size_t checked = 0; checked < workerCount; ++checked) {
                if (victimIndex != stealerIndex && m_workers[victimIndex].steal(outTask)) {
                    stealer.set_next_victim(victimIndex + 1 == workerCount ? 0 : victimIndex + 1);
                    return true;
                }
                if (++victimIndex == workerCount) victimIndex = 0;
            }

            stealer.set_next_victim(start + 1 == workerCount ? 0 : start + 1);
            return false;
        }

        template<typename, typename>
        friend class detail::worker;
    };
}
