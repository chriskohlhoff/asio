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
#include <asio.hpp>

asio::awaitable<void> print()
{
  asio::steady_timer t(co_await asio::this_coro::executor,
      asio::chrono::milliseconds(100));

  int count = 0;
  co_await t.async_wait();
  while (count < 5)
  {
    std::cout << count << std::endl;
    ++count;

    t.expires_at(t.expiry() + asio::chrono::milliseconds(100));
    co_await t.async_wait();
  }

  std::cout << "Final count is " << count << std::endl;
}

int main()
{
  asio::io_context io;

  asio::co_spawn(io, print(), asio::detached);

  io.run();

  return 0;
}
