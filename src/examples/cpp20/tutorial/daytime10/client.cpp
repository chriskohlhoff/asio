//
// client.cpp
// ~~~~~~~~~~
//
// Copyright (c) 2003-2026 Christopher M. Kohlhoff (chris at kohlhoff dot com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//

#include <array>
#include <exception>
#include <iostream>
#include <string>
#include <asio.hpp>

using asio::ip::tcp;

asio::awaitable<void> get_daytime(std::string host)
{
  auto executor = co_await asio::this_coro::executor;

  tcp::resolver resolver(executor);
  tcp::resolver::results_type endpoints =
    co_await resolver.async_resolve(host, "daytime");

  tcp::socket socket(executor);
  co_await asio::async_connect(socket, endpoints,
      asio::cancel_after(asio::chrono::seconds(10)));

  for (;;)
  {
    std::array<char, 128> buf;

    auto [error, len] = co_await socket.async_read_some(asio::buffer(buf),
        asio::as_tuple(asio::cancel_after(asio::chrono::seconds(10))));

    if (error == asio::error::eof)
      break; // Connection closed cleanly by peer.
    else if (error)
      throw std::system_error(error); // Some other error.

    std::cout.write(buf.data(), len);
  }
}

int main(int argc, char* argv[])
{
  try
  {
    if (argc != 2)
    {
      std::cerr << "Usage: client <host>" << std::endl;
      return 1;
    }

    asio::io_context io_context;

    asio::co_spawn(io_context, get_daytime(argv[1]),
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
