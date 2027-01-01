module;
#ifdef __MINGW64__
# include <cwchar> // work around ODR problems with the C standard library
#endif

#include "asio-gmf.h"

#ifdef _MSC_VER
# pragma warning(disable : 4180)
#endif

export module asio;

#ifdef ASIO_HAS_IMPORT_STD
import std;
#endif
#define ASIO_IN_MODULE_PURVIEW

#ifdef _MSC_VER
# pragma comment(lib, "asio.lib")
#endif

#ifdef ASIO_ATTACH_TO_GLOBAL_MODULE
extern "C++" {
#endif

export {
#include "asio.hpp"

#include "asio/ts/buffer.hpp"
#include "asio/ts/executor.hpp"
#include "asio/ts/internet.hpp"
#include "asio/ts/io_context.hpp"
#include "asio/ts/net.hpp"
#include "asio/ts/netfwd.hpp"
#include "asio/ts/socket.hpp"
#include "asio/ts/timer.hpp"

#include "asio/experimental/as_single.hpp"
#include "asio/experimental/awaitable_operators.hpp"
#include "asio/experimental/cancellation_condition.hpp"
#include "asio/experimental/channel.hpp"
#include "asio/experimental/co_composed.hpp"
#include "asio/experimental/co_spawn.hpp"
#include "asio/experimental/concurrent_channel.hpp"
#include "asio/experimental/coro.hpp"
#include "asio/experimental/parallel_group.hpp"
#include "asio/experimental/promise.hpp"
#include "asio/experimental/use_coro.hpp"
#include "asio/experimental/use_promise.hpp"

// TODO(CK): consider moving that directive before the module declaration
#if defined(ASIO_USE_SSL)
# include <asio/ssl.hpp>
#endif
} // export

// XXX module :private;

#include "asio/impl/src.hpp"

#if defined(ASIO_USE_SSL)
# include "asio/ssl/impl/src.hpp"
#endif

#ifdef ASIO_ATTACH_TO_GLOBAL_MODULE
} // extern "C++"
#endif
