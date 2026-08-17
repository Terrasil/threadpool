## Thread Pool

Tale Engine provides a built-in general purpose thread pool for executing asynchronous and parallel workloads across multiple worker threads.

The implementation uses per-worker task queues with work stealing to distribute workloads efficiently while keeping synchronization overhead low.

### Features

* Configurable number of worker threads
* Automatic hardware concurrency detection
* Per-worker task queues
* Round robin task distribution
* Local LIFO task execution for improved locality
* FIFO work stealing between workers
* Non-blocking stealing attempts using `try_lock`
* Rotating work stealing targets
* Worker sleeping when no work is available
* Efficient wake-up when new tasks are submitted
* Move-only task support
* Task groups
* Futures with return values
* Exception propagation through futures
* Graceful shutdown
* Waiting for all submitted work to complete
* Dynamically growing internal task queues

### Basic Usage

```cpp
#include <te/utils/ThreadPool.hpp>

te::thread_pool pool;

pool.enqueue([] {
    // Execute asynchronous work.
});

pool.wait();
```

By default, the pool creates a number of worker threads based on:

```cpp
std::thread::hardware_concurrency()
```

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

Waiting on a task group does not require waiting for unrelated tasks submitted to the same pool.

### Futures

Tasks returning values can be submitted using `enqueue_future()`.

```cpp
te::thread_pool pool;

auto future = pool.enqueue_future([] {
    return 42;
});

const auto result = future.get();
```

Tasks returning `void` are also supported:

```cpp
auto future = pool.enqueue_future([] {
    // Execute asynchronous work.
});

future.get();
```

Exceptions thrown by future tasks are captured and propagated through `std::future::get()`.

### Work Distribution

New tasks are distributed between workers using round robin scheduling.

Each worker processes its own queue from the local end, providing LIFO behavior that favors recently submitted work and improves data locality.

When a worker runs out of local work, it attempts to steal older tasks from other worker queues.

```text
Worker 0                Worker 1                Worker 2

Local queue             Local queue             Local queue
    |                       |                       |
    v                       v                       v
 Local LIFO              Local LIFO              Local LIFO
    |                       |                       |
    +---------- Work stealing between queues -----+
```

Work stealing uses opportunistic locking, preventing idle workers from unnecessarily blocking workers that are actively accessing their own queues.

### Waiting

To wait until all tasks submitted to the pool have completed:

```cpp
pool.wait();
```

Internally, pending work is tracked using atomic counters and atomic wait/notify synchronization.

This avoids continuous polling while waiting for task completion.

### Shutdown

The thread pool performs graceful shutdown automatically when destroyed.

```cpp
{
    te::thread_pool pool;

    pool.enqueue([] {
        // Work.
    });
}
```

Queued work is completed before worker threads are stopped and joined.

The pool can also be stopped explicitly:

```cpp
pool.stop();
```

### Task Storage

Tasks use:

```cpp
std::move_only_function<void()>
```

by default.

This allows tasks to own move-only resources and avoids requiring submitted callables to be copyable.

The task and thread implementations can also be customized through template parameters:

```cpp
te::thread_pool<MyTaskType, MyThreadType> pool;
```

### Intended Use

The thread pool is suitable for general engine workloads such as:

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
