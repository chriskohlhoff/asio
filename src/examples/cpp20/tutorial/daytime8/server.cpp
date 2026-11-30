//
// server.cpp
// ~~~~~~~~~~
//
// Copyright (c) 2003-2026 Christopher M. Kohlhoff (chris at kohlhoff dot com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//

#include <ctime>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <asio.hpp>

using asio::ip::tcp;

std::string make_daytime_string()
{
  using namespace std; // For time_t, time and ctime;
  time_t now = time(0);
  return ctime(&now);
}

asio::awaitable<void> serve(tcp::socket socket)
{
  std::string message = make_daytime_string();

  co_await asio::async_write(socket, asio::buffer(message));
}

asio::awaitable<void> listener()
{
  auto executor = co_await asio::this_coro::executor;
  tcp::acceptor acceptor(executor, tcp::endpoint(tcp::v4(), 13));

  for (;;)
  {
    tcp::socket socket = co_await acceptor.async_accept();

    asio::co_spawn(executor, serve(std::move(socket)), asio::detached);
  }
}

int main()
{
  try
  {
    asio::io_context io_context;

    asio::co_spawn(io_context, listener(),
        [](std::exception_ptr e)
        {
          if (e)
            std::rethrow_exception(e);
        });

    io_context.run();
  }
  catch (std::exception& e)
  {
    std::cerr << e.what() << std::endl;
  }

  return 0;
}
