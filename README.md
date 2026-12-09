## Thread Pool

Thread Pool is a general-purpose header-only C++26 library for executing asynchronous and parallel workloads across multiple worker threads.

The implementation uses per-worker task queues with work stealing to distribute workloads while minimizing synchronization overhead.

### Features

* Configurable number of worker threads
* Automatic hardware concurrency detection
* Per-worker task queues
* Round robin task distribution
* Local LIFO task execution for improved locality
* FIFO work stealing between workers
* Non-blocking stealing attempts using `try_lock`
* Rotating work stealing targets
* Worker sleeping and wake-up notifications
* Move-only task support
* Task groups
* Futures with return values
* Exception propagation through futures
* Graceful shutdown
* Dynamically growing internal task queues
* No external dependencies

### Basic Usage

Add the `include` directory to the compiler's include paths.

```cpp
#include <threadpool/thread_pool.h>

te::thread_pool pool;

pool.enqueue([] {
    // Execute asynchronous work.
});

pool.wait();
```

By default, the pool uses `std::thread::hardware_concurrency()` to determine the number of workers. If the requested or detected count is zero, one worker is created.

A custom number of workers can also be specified:

```cpp
te::thread_pool pool(8);
```

### Task Groups

Task groups allow selected tasks to be tracked and synchronized independently from the entire thread pool.

```cpp
te::thread_pool pool;
te::task_group group;

for (std::size_t i = 0; i < 100; ++i) {
    pool.enqueue(group, [i] {
        // Execute grouped work.
    });
}

group.wait();
```

Each group must remain alive until its associated tasks have completed. A group wait does not require waiting for unrelated tasks.

### Futures

Tasks returning values can be submitted using `enqueue_future()`.

```cpp
te::thread_pool pool;

auto future = pool.enqueue_future([] {
    return 42;
});

const auto result = future.get();
```

Both value-returning and `void` tasks are supported. Exceptions thrown by future tasks are propagated through `std::future::get()`. An uncaught exception escaping an ordinary task terminates the process.

### Work Distribution

New tasks are assigned to workers using round robin scheduling. Each worker executes tasks from the local end of its queue in LIFO order. Idle workers attempt to steal older tasks from other queues in FIFO order.

Stealing uses opportunistic locking and rotating victim selection to reduce contention. Worker-local queues grow dynamically as needed.

### Waiting

```cpp
pool.wait();
```

Pending work is tracked through atomic counters and atomic wait/notify synchronization. Waiting does not stop the pool or prevent new submissions. For a defined batch of work, finish submitting the batch before waiting for completion.

### Shutdown

The pool waits for pending tasks and joins its worker threads when destroyed. It can also be stopped explicitly:

```cpp
pool.stop();
```

Do not submit tasks concurrently with shutdown. Coordinate all producers before stopping or destroying the pool. Do not call pool-wide `wait()` or `stop()` from a task running in the same pool, since that task contributes to the pending-work counter.

### Task Storage

By default, tasks and worker threads use:

```cpp
std::move_only_function<void()>
std::jthread
```

Move-only callables are supported. Compatible task and thread implementations can also be supplied through template parameters:

```cpp
te::thread_pool<MyTaskType, MyThreadType> pool;
```

### Intended Use

* Resource processing
* Asset loading
* Data preparation
* Scene processing
* Animation updates
* Visibility processing
* CPU-side rendering preparation
* Background serialization
* Parallel game systems
* Independent asynchronous jobs
