//
// timer.cpp
// ~~~~~~~~~
//
// Copyright (c) 2003-2026 Christopher M. Kohlhoff (chris at kohlhoff dot com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//

#include <iostream>
#include <thread>
#include <asio.hpp>

asio::awaitable<void> print(int id, int* count)
{
  asio::steady_timer t(co_await asio::this_coro::executor,
      asio::chrono::milliseconds(100));

  co_await t.async_wait();
  while (*count < 10)
  {
    std::cout << "Timer " << id << ": " << *count << std::endl;
    ++(*count);

    t.expires_at(t.expiry() + asio::chrono::milliseconds(100));
    co_await t.async_wait();
  }
}

int main()
{
  asio::io_context io;

  int count = 0;
  asio::strand<asio::io_context::executor_type> s = asio::make_strand(io);
  asio::co_spawn(s, print(1, &count), asio::detached);
  asio::co_spawn(s, print(2, &count), asio::detached);

  std::thread t([&]{ io.run(); });
  io.run();
  t.join();

  std::cout << "Final count is " << count << std::endl;

  return 0;
}
