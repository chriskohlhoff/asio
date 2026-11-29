//
// sort_server.cpp
// ~~~~~~~~~~~~~~~
//
// Copyright (c) 2003-2026 Christopher M. Kohlhoff (chris at kohlhoff dot com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//

#include <asio.hpp>
#include <cstdio>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#include "async_sort.hpp"

using asio::ip::tcp;
using asio::awaitable;
using asio::co_spawn;
using asio::detached;
namespace this_coro = asio::this_coro;

awaitable<void> sort_words(tcp::socket socket)
{
  constexpr std::size_t max_line_length = 65536;
  std::string data;
  for (;;)
  {
    // Read a line containing words separated by spaces.
    std::size_t n = co_await asio::async_read_until(socket,
        asio::dynamic_buffer(data, max_line_length), '\n');

    std::istringstream line(data.substr(0, n));
    data.erase(0, n);
    std::vector<std::string> words{
      std::istream_iterator<std::string>(line),
      std::istream_iterator<std::string>()};

    // Sort the words on the worker pool.
    co_await services::async_sort(
        co_await this_coro::executor,
        words.begin(), words.end());

    std::string reply;
    for (const std::string& word : words)
      reply += (reply.empty() ? "" : " ") + word;
    reply += '\n';

    co_await asio::async_write(socket, asio::buffer(reply));
  }
}

awaitable<void> listener()
{
  auto executor = co_await this_coro::executor;
  tcp::acceptor acceptor(executor, {tcp::v4(), 55599});
  for (;;)
  {
    tcp::socket socket = co_await acceptor.async_accept();
    co_spawn(executor, sort_words(std::move(socket)), detached);
  }
}

int main()
{
  try
  {
    asio::io_context io_context(1);

    // Stopping the io_context abandons all outstanding operations. When the
    // io_context is destroyed, the worker thread service waits for any sorts
    // in progress to finish, and destroys those that have not yet started.
    asio::signal_set signals(io_context, SIGINT, SIGTERM);
    signals.async_wait([&](auto, auto){ io_context.stop(); });

    co_spawn(io_context, listener(), detached);

    io_context.run();
  }
  catch (std::exception& e)
  {
    std::printf("Exception: %s\n", e.what());
  }
}
