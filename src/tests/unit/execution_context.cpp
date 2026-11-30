//
// execution_context.cpp
// ~~~~~~~~~~~~~~~~~~~~~
//
// Copyright (c) 2003-2026 Christopher M. Kohlhoff (chris at kohlhoff dot com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//

// Disable autolinking for unit tests.
#if !defined(BOOST_ALL_NO_LIB)
#define BOOST_ALL_NO_LIB 1
#endif // !defined(BOOST_ALL_NO_LIB)

// Test that header file is self-contained.
#include "asio/execution_context.hpp"

#include "unit_test.hpp"

#if !defined(ASIO_NO_EXCEPTIONS)

struct service_events
{
  int shutdown_count;
  int destroy_count;
  int shutdown_order[2];
  int destroy_order[2];
};

template <int Number>
class tracked_service : public asio::execution_context::service
{
public:
  static asio::execution_context::id id;

  tracked_service(asio::execution_context& ctx, service_events& events)
    : asio::execution_context::service(ctx),
      events_(events)
  {
  }

  ~tracked_service()
  {
    events_.destroy_order[events_.destroy_count++] = Number;
  }

private:
  void shutdown() override
  {
    events_.shutdown_order[events_.shutdown_count++] = Number;
  }

  service_events& events_;
};

template <int Number>
asio::execution_context::id tracked_service<Number>::id;

struct maker_error
{
  int value;
};

class throwing_service_maker :
  public asio::execution_context::service_maker
{
public:
  throwing_service_maker(service_events& events, int service_count)
    : events_(events),
      service_count_(service_count)
  {
  }

  void make(asio::execution_context& ctx) const override
  {
    if (service_count_ > 0)
      asio::make_service<tracked_service<1>>(ctx, events_);
    if (service_count_ > 1)
      asio::make_service<tracked_service<2>>(ctx, events_);
    throw maker_error{42};
  }

private:
  service_events& events_;
  int service_count_;
};

template <typename T>
class counting_allocator
{
public:
  using value_type = T;

  counting_allocator(int& live_count, int& total_count)
    : live_count_(&live_count),
      total_count_(&total_count)
  {
  }

  template <typename U>
  counting_allocator(const counting_allocator<U>& other) noexcept
    : live_count_(other.live_count_),
      total_count_(other.total_count_)
  {
  }

  bool operator==(const counting_allocator& other) const noexcept
  {
    return live_count_ == other.live_count_ &&
      total_count_ == other.total_count_;
  }

  bool operator!=(const counting_allocator& other) const noexcept
  {
    return !(*this == other);
  }

  T* allocate(std::size_t n) const
  {
    T* p = static_cast<T*>(::operator new(sizeof(T) * n));
    ++*live_count_;
    ++*total_count_;
    return p;
  }

  void deallocate(T* p, std::size_t) const
  {
    --*live_count_;
    ::operator delete(p);
  }

private:
  template <typename> friend class counting_allocator;

  int* live_count_;
  int* total_count_;
};

void check_failed_construction(int service_count, bool use_allocator)
{
  service_events events = {};
  int live_count = 0;
  int total_count = 0;
  throwing_service_maker maker(events, service_count);
  bool caught = false;

  try
  {
    if (use_allocator)
    {
      asio::execution_context ctx(std::allocator_arg,
          counting_allocator<char>(live_count, total_count), maker);
    }
    else
    {
      asio::execution_context ctx(maker);
    }
    ASIO_ERROR("service maker did not throw");
  }
  catch (const maker_error& error)
  {
    caught = true;
    ASIO_CHECK(error.value == 42);
  }
  catch (...)
  {
    ASIO_ERROR("unexpected exception from service maker");
  }

  ASIO_CHECK(caught);
  ASIO_CHECK(events.shutdown_count == service_count);
  ASIO_CHECK(events.destroy_count == service_count);
  for (int i = 0; i < service_count; ++i)
  {
    ASIO_CHECK(events.shutdown_order[i] == service_count - i);
    ASIO_CHECK(events.destroy_order[i] == service_count - i);
  }
  if (use_allocator)
  {
    ASIO_CHECK(total_count >= 2);
    ASIO_CHECK(live_count == 0);
  }
}

void execution_context_constructor_exception_test()
{
  for (int service_count = 0; service_count <= 2; ++service_count)
  {
    check_failed_construction(service_count, false);
    check_failed_construction(service_count, true);
  }
}

ASIO_TEST_SUITE
(
  "execution_context",
  ASIO_TEST_CASE(execution_context_constructor_exception_test)
)

#else // defined(ASIO_NO_EXCEPTIONS)

ASIO_TEST_SUITE
(
  "execution_context",
  ASIO_TEST_CASE(null_test)
)

#endif // !defined(ASIO_NO_EXCEPTIONS)
