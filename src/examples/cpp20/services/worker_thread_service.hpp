//
// worker_thread_service.hpp
// ~~~~~~~~~~~~~~~~~~~~~~~~~
//
// Copyright (c) 2003-2026 Christopher M. Kohlhoff (chris at kohlhoff dot com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//

#ifndef SERVICES_WORKER_THREAD_SERVICE_HPP
#define SERVICES_WORKER_THREAD_SERVICE_HPP

#include <asio.hpp>
#include <algorithm>
#include <thread>

namespace services {

// Service that provides a private pool of worker threads, so that expensive
// work can be performed without blocking the threads that run the main I/O
// execution context.
class worker_thread_service
  : public asio::execution_context::service
{
public:
  // The type used to identify this service in the execution context.
  using key_type = worker_thread_service;

  // The type of the executor used to submit work to the worker threads.
  using executor_type = asio::thread_pool::executor_type;

  // Constructor creates one worker thread per hardware thread.
  explicit worker_thread_service(asio::execution_context& context)
    : asio::execution_context::service(context),
      thread_pool_(std::max(std::thread::hardware_concurrency(), 1u))
  {
  }

  worker_thread_service(const worker_thread_service&) = delete;
  worker_thread_service& operator=(const worker_thread_service&) = delete;

  // Obtain the executor used to submit work to the worker threads.
  executor_type get_executor() noexcept
  {
    return thread_pool_.get_executor();
  }

private:
  // Destroy all user-defined handler objects owned by the service.
  void shutdown() noexcept override
  {
    // Prevent any queued work from starting, and wait for any work that is
    // currently in progress to finish.
    thread_pool_.stop();
    thread_pool_.join();

    // The service requirements stipulate that the shutdown function shall
    // destroy all copies of user-defined function objects that are held by the
    // service. This includes any abandoned work, and the completion handlers
    // that it owns, which must be destroyed now rather than when the thread
    // pool itself is destroyed, as they may refer to other services in the
    // execution context.
    thread_pool_.shutdown();
  }

  // The thread pool's shutdown() function is protected, so we derive from it
  // to make it accessible to the service.
  class private_thread_pool
    : public asio::thread_pool
  {
  public:
    using asio::thread_pool::thread_pool;
    using asio::thread_pool::shutdown;
  };

  // Private thread pool used to run the worker threads.
  private_thread_pool thread_pool_;
};

} // namespace services

#endif // SERVICES_WORKER_THREAD_SERVICE_HPP
