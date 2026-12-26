#ifndef EZLOCALAI_WORKER_LIFECYCLE_HTTP_HPP
#define EZLOCALAI_WORKER_LIFECYCLE_HTTP_HPP

#include <functional>
#include <memory>
#include <string>

namespace ezlocalai {

// Outcome of one lifecycle POST (register / heartbeat / deregister).
// `transport_ok` distinguishes "the exchange completed with an HTTP answer"
// from a socket-level failure; `status` is the response code when received.
struct LifecyclePostResult {
    bool transport_ok = false;
    int status = 0;
    std::string error;
};

// Keep-alive POST channel for the worker's lifecycle traffic to the router
// (XT-E3, DeepOpt r5). Consecutive POSTs to the same origin reuse one TCP/TLS
// connection instead of paying a fresh handshake per beat, built entirely on
// the http_deadline.hpp primitives (HttpDeadline / http_resolve / http_connect
// / http_tls_connect / http_read / http_write). Structural guards against the
// discarded round-1 prototype's defect classes:
//   - Stale pooled sockets are detected with a zero-timeout readiness probe
//     plus, on OpenSSL 3.x, SSL_has_pending for records already decrypted
//     but not yet handed up (invisible to poll); otherwise the next
//     deadline-bound write/read fails, so an idle peer can never hang the
//     exchange.
//   - SIGPIPE: all writes go through http_write (MSG_NOSIGNAL for plain
//     sockets, thread-scoped signal blocking for TLS operations).
//   - Double close: LifecycleConnection owns its fd/SSL/SSL_CTX handles and
//     releases each exactly once in its destructor; no other path closes them.
//   - Chunked-encoder runaway: responses are framed with HttpChunkedFramingProbe
//     under an explicit buffer cap and the shared total HttpDeadline, so a
//     non-terminating encoder ends at the deadline or the cap.
//   - Pool poisoning: a connection is pooled only after a fully framed
//     exchange, any transport failure destroys the connection and retries at
//     most once on a freshly connected socket, and the pool holds at most one
//     connection which is discarded (never retried) before reuse when the
//     peer has closed it.
// Single-threaded use (the heartbeat thread owns one instance).
class WorkerLifecycleHttp {
public:
    WorkerLifecycleHttp();
    ~WorkerLifecycleHttp();
    WorkerLifecycleHttp(const WorkerLifecycleHttp &) = delete;
    WorkerLifecycleHttp &operator=(const WorkerLifecycleHttp &) = delete;

    LifecyclePostResult post(const std::string &url,
                             const std::string &path,
                             const std::string &authorization,
                             const std::string &content_type,
                             const std::string &body,
                             const std::string &user_agent,
                             double total_seconds,
                             const std::function<bool()> &cancelled = {});

    // Drop any pooled connection (router URL change, shutdown, test isolation).
    void clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}

#endif
