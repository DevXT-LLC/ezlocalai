#include "ezlocalai/worker_lifecycle_http.hpp"

#include "ezlocalai/http_chunked_framing.hpp"
#include "ezlocalai/http_deadline.hpp"
#include "ezlocalai/http_url.hpp"

#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace ezlocalai {
namespace {

constexpr double kDefaultTimeoutSeconds = 10.0;
// Keep pooled connections well inside hyper's 90 s default keep-alive idle
// timeout so a peer close cannot race a reused POST (macro audit #1).
constexpr double kMaxIdleSeconds = 30.0;
constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 8 * 1024 * 1024;

std::string lower_copy(std::string value) {
    for (auto &ch : value) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return value;
}

std::string trimmed(const std::string &value) {
    const auto begin = value.find_first_not_of(" \t");
    if (begin == std::string::npos) return {};
    return value.substr(begin, value.find_last_not_of(" \t") - begin + 1);
}

bool host_is_ip_address(const std::string &host) {
    in_addr v4{};
    in6_addr v6{};
    return inet_pton(AF_INET, host.c_str(), &v4) == 1 || inet_pton(AF_INET6, host.c_str(), &v6) == 1;
}

bool parse_content_length_decimal(const std::string &value, size_t *out);

struct LifecycleHeader {
    std::string name;
    std::string value;
};

std::vector<LifecycleHeader> parse_headers(const std::string &block) {
    std::vector<LifecycleHeader> out;
    std::istringstream input(block);
    for (std::string line; std::getline(input, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const auto start = line.find_first_not_of(" \t", colon + 1);
        out.push_back({lower_copy(line.substr(0, colon)), start == std::string::npos ? std::string() : line.substr(start)});
    }
    return out;
}

std::string header_value(const std::vector<LifecycleHeader> &headers, const std::string &name) {
    for (const auto &entry : headers) {
        if (entry.name == name) return entry.value;
    }
    return {};
}

// One socket plus its optional TLS session. Every handle is released exactly
// once, in this destructor, and nothing outside the class ever closes the fd
// or frees the SSL objects: double-close and descriptor leaks are structural
// impossibilities. http_connect leaves the descriptor nonblocking, which the
// http_read/http_write deadline primitives are written to expect.
class LifecycleConnection {
public:
    LifecycleConnection(int fd, bool tls) : fd_(fd), tls_(tls) {}
    ~LifecycleConnection() {
        if (ssl_) {
            // Nonblocking descriptor: a best-effort close_notify only; an
            // unanswered shutdown returns immediately and is ignored.
            SSL_shutdown(ssl_);
            SSL_free(ssl_);
            ssl_ = nullptr;
        }
        if (ctx_) {
            SSL_CTX_free(ctx_);
            ctx_ = nullptr;
        }
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
    }
    LifecycleConnection(const LifecycleConnection &) = delete;
    LifecycleConnection &operator=(const LifecycleConnection &) = delete;

    bool start_tls(const std::string &host, const HttpDeadline &deadline, std::string *error) {
        if (!tls_) return true;
        OPENSSL_init_ssl(0, nullptr);
        ctx_ = SSL_CTX_new(TLS_client_method());
        if (!ctx_) { *error = "Failed to create lifecycle TLS context"; return false; }
#if OPENSSL_VERSION_NUMBER >= 0x30500000L
        (void)SSL_CTX_set1_groups_list(
            ctx_,
            "?*X25519MLKEM768:?SecP256r1MLKEM768:*X25519:prime256v1:secp384r1"
        );
#endif
        SSL_CTX_set_verify(ctx_, SSL_VERIFY_PEER, nullptr);
        SSL_CTX_set_default_verify_paths(ctx_);
        const char *cert_file = getenv("SSL_CERT_FILE");
        const char *cert_dir = getenv("SSL_CERT_DIR");
        if ((cert_file && *cert_file) || (cert_dir && *cert_dir)) {
            SSL_CTX_load_verify_locations(
                ctx_,
                cert_file && *cert_file ? cert_file : nullptr,
                cert_dir && *cert_dir ? cert_dir : nullptr
            );
        }
        ssl_ = SSL_new(ctx_);
        if (!ssl_) { *error = "Failed to create lifecycle TLS connection"; return false; }
        auto tls_host = host;
        while (!tls_host.empty() && tls_host.back() == '.') tls_host.pop_back();
        if (!host_is_ip_address(tls_host)) {
            SSL_set_tlsext_host_name(ssl_, tls_host.c_str());
            X509_VERIFY_PARAM_set1_host(SSL_get0_param(ssl_), tls_host.c_str(), 0);
        } else {
            X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(ssl_), tls_host.c_str());
        }
        SSL_set_fd(ssl_, fd_);
        if (!http_tls_connect(ssl_, fd_, deadline)) {
            *error = "Failed to establish TLS connection to router";
            return false;
        }
        const long verify_result = SSL_get_verify_result(ssl_);
        if (verify_result != X509_V_OK) {
            *error = std::string("Lifecycle TLS certificate verification failed: ")
                + X509_verify_cert_error_string(verify_result);
            return false;
        }
        return true;
    }

    int fd() const { return fd_; }
    SSL *ssl() const { return ssl_; }

private:
    int fd_ = -1;
    bool tls_;
    SSL_CTX *ctx_ = nullptr;
    SSL *ssl_ = nullptr;
};

std::unique_ptr<LifecycleConnection> connect_lifecycle(const HttpUrl &parsed,
                                                       const HttpDeadline &deadline,
                                                       std::string *error) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    const std::string port = std::to_string(parsed.port());
    auto resolved = http_resolve(parsed.host, port, hints, deadline);
    if (resolved.timed_out) { *error = "Lifecycle request timed out"; return nullptr; }
    if (resolved.error != 0 || !resolved.addresses) {
        *error = "Failed to resolve the router host for the lifecycle channel";
        return nullptr;
    }
    for (addrinfo *item = resolved.addresses.get(); item; item = item->ai_next) {
        const int fd = socket(item->ai_family, item->ai_socktype, item->ai_protocol);
        if (fd < 0) continue;
        const int on = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
        if (http_connect(fd, item->ai_addr, item->ai_addrlen, deadline)) {
            auto connection = std::make_unique<LifecycleConnection>(fd, parsed.scheme == "https");
            if (connection->start_tls(parsed.host, deadline, error)) return connection;
            return nullptr; // The destructor closes fd exactly once.
        }
        close(fd);
        if (deadline.expired()) break;
    }
    if (deadline.expired()) { *error = "Lifecycle request timed out"; return nullptr; }
    *error = "Failed to connect to the router for the lifecycle channel";
    return nullptr;
}

struct LifecycleExchange {
    bool transport_ok = false;
    int status = 0;
    std::string error;
    bool reusable = false;
};

// One request/response exchange on an established connection. Framing rules
// mirror the worker's reference behavior: the response body carries no data
// the lifecycle channel consumes, so only complete framing (or a bounded read
// to EOF) matters. `reusable` is set only when the response was fully framed,
// the peer did not signal Connection: close, and the response was HTTP/1.1.
LifecycleExchange exchange_lifecycle(LifecycleConnection &connection,
                                     const HttpUrl &parsed,
                                     const std::string &target,
                                     const std::string &authorization,
                                     const std::string &content_type,
                                     const std::string &body,
                                     const std::string &user_agent,
                                     const HttpDeadline &deadline) {
    LifecycleExchange outcome;
    {
        std::ostringstream request;
        request << "POST " << target << " HTTP/1.1\r\n"
                << "Host: " << parsed.host_header() << "\r\n"
                << "Connection: keep-alive\r\n"
                << "Content-Length: " << body.size() << "\r\n"
                << "Content-Type: " << content_type << "\r\n"
                << "User-Agent: " << user_agent << "\r\n";
        if (!authorization.empty()) request << "Authorization: " << authorization << "\r\n";
        request << "\r\n" << body;
        const std::string raw = request.str();
        size_t sent = 0;
        while (sent < raw.size()) {
            const ssize_t written = http_write(connection.fd(), connection.ssl(), raw.data() + sent, raw.size() - sent, deadline);
            if (written <= 0) {
                outcome.error = "Failed to send lifecycle request";
                return outcome;
            }
            sent += static_cast<size_t>(written);
        }
    }

    std::string buffer;
    auto read_more = [&]() -> bool {
        char chunk[4096];
        const auto count = http_read(connection.fd(), connection.ssl(), chunk, sizeof(chunk), deadline);
        if (count <= 0) return false; // 0 = peer EOF, <0 = deadline/socket error.
        buffer.append(chunk, static_cast<size_t>(count));
        return true;
    };

    // Response headers, capped and 1xx-skipping.
    std::string header_block;
    int status = 0;
    std::string version;
    for (;;) {
        size_t scan = 0;
        bool have_headers = false;
        while (!have_headers) {
            const auto end = buffer.find("\r\n\r\n", scan);
            if (end != std::string::npos) {
                have_headers = true;
                break;
            }
            scan = buffer.empty() ? 0 : buffer.size() - 1;
            if (buffer.size() > kMaxHeaderBytes) {
                outcome.error = "Lifecycle response headers exceeded limit";
                return outcome;
            }
            if (!read_more()) {
                outcome.error = "Connection closed before lifecycle response headers";
                return outcome;
            }
        }
        const auto header_end = buffer.find("\r\n\r\n");
        header_block = buffer.substr(0, header_end);
        std::istringstream status_line(header_block);
        std::string code_text;
        if (!(status_line >> version >> code_text) || code_text.size() != 3
            || !std::all_of(code_text.begin(), code_text.end(), [](char ch) { return ch >= '0' && ch <= '9'; })) {
            outcome.error = "Malformed lifecycle response status line";
            return outcome;
        }
        status = std::atoi(code_text.c_str());
        const auto consumed = header_end + 4;
        buffer.erase(0, consumed);
        if (status < 200) continue; // Informational responses do not end the exchange.
        break;
    }
    outcome.status = status;

    const std::vector<LifecycleHeader> headers = parse_headers(header_block);
    const auto connection_header = lower_copy(header_value(headers, "connection"));
    const bool server_close = connection_header.find("close") != std::string::npos;
    const std::string transfer_encoding = lower_copy(header_value(headers, "transfer-encoding"));
    const bool chunked = transfer_encoding.find("chunked") != std::string::npos;
    const std::string length_text = header_value(headers, "content-length");
    size_t content_length = 0;
    const bool has_length = parse_content_length_decimal(length_text, &content_length);
    if (has_length && content_length > kMaxBodyBytes) {
        outcome.error = "Lifecycle response body exceeded limit";
        return outcome;
    }

    if (chunked) {
        HttpChunkedFramingProbe probe;
        size_t encoded_total = 0;
        for (;;) {
            const auto result = probe.update(buffer);
            if (result == ChunkedDecodeResult::Malformed) {
                outcome.error = "Malformed chunked lifecycle response";
                return outcome;
            }
            if (result == ChunkedDecodeResult::Complete) break;
            // Chunked-encoder runaway guard: the deadline bounds time and this
            // cap bounds memory, so a never-terminating encoder cannot loop.
            if (encoded_total > kMaxBodyBytes) {
                outcome.error = "Chunked lifecycle response exceeded limit";
                return outcome;
            }
            encoded_total += 4096;
            if (!read_more()) {
                outcome.error = "Connection closed before chunked lifecycle response completed";
                return outcome;
            }
        }
        outcome.transport_ok = true;
        outcome.reusable = !server_close && version == "HTTP/1.1";
        return outcome;
    }
    if (has_length) {
        while (buffer.size() < content_length) {
            if (!read_more()) {
                outcome.error = "Connection closed before lifecycle response body completed";
                return outcome;
            }
        }
        outcome.transport_ok = true;
        outcome.reusable = !server_close && version == "HTTP/1.1";
        return outcome;
    }

    // No framing at all: read to EOF; the connection cannot be reused.
    for (;;) {
        char chunk[4096];
        const auto got = http_read(connection.fd(), connection.ssl(), chunk, sizeof(chunk), deadline);
        if (got < 0) {
            outcome.error = "Failed reading unframed lifecycle response";
            return outcome;
        }
        if (got == 0) break;
    }
    outcome.transport_ok = true;
    outcome.reusable = false;
    return outcome;
}

bool parse_content_length_decimal(const std::string &value, size_t *out) {
    const auto text = trimmed(value);
    if (text.empty()) return false;
    size_t parsed = 0;
    for (char ch : text) {
        if (ch < '0' || ch > '9') return false;
        if (parsed > (std::numeric_limits<size_t>::max() - static_cast<size_t>(ch - '0')) / 10U) return false;
        parsed = parsed * 10U + static_cast<size_t>(ch - '0');
    }
    if (out) *out = parsed;
    return true;
}

// True when the pooled socket is provably dead or has been idle too long.
// Deliberately avoids SSL_pending-style engine probes: for plain sockets a
// readable-with-EOF readiness hit is conclusive; for TLS the next
// deadline-bound write/read reports peer close instead.
bool pooled_connection_stale(const LifecycleConnection &connection, double idle_seconds) {
    if (idle_seconds >= kMaxIdleSeconds) return true;
    pollfd probe{connection.fd(), POLLIN, 0};
    const auto ready = poll(&probe, 1, 0);
    if (ready <= 0) return false; // Error or silence: assume healthy; failures still recover via retry.
    if (connection.ssl()) return false;
    char byte;
    const auto peeked = recv(connection.fd(), &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (peeked == 0) return true; // Peer FIN queued: the response stream is over.
    return peeked < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

}

struct WorkerLifecycleHttp::Impl {
    std::unique_ptr<LifecycleConnection> pooled_;
    std::string pooled_origin_;
    double pooled_since_ = 0.0;
};

WorkerLifecycleHttp::WorkerLifecycleHttp() : impl_(std::make_unique<Impl>()) {}
WorkerLifecycleHttp::~WorkerLifecycleHttp() = default;

void WorkerLifecycleHttp::clear() {
    impl_->pooled_.reset();
    impl_->pooled_origin_.clear();
}

LifecyclePostResult WorkerLifecycleHttp::post(const std::string &url,
                                              const std::string &path,
                                              const std::string &authorization,
                                              const std::string &content_type,
                                              const std::string &body,
                                              const std::string &user_agent,
                                              double total_seconds,
                                              const std::function<bool()> &cancelled) {
    HttpUrl parsed;
    try {
        parsed = HttpUrl::parse(url);
    } catch (const std::exception &) {
        return {false, 0, "Lifecycle URL is not a supported http:// or https:// URL"};
    }
    if (parsed.scheme != "http" && parsed.scheme != "https") {
        return {false, 0, "Lifecycle URL is not a supported http:// or https:// URL"};
    }
    const std::string origin = parsed.scheme + "://" + parsed.host + ":" + std::to_string(parsed.port());
    const HttpDeadline deadline(total_seconds > 0 ? total_seconds : kDefaultTimeoutSeconds, true, cancelled);

    std::string base = parsed.request_target();
    const std::string target = base == "/" || base.empty() ? path : base + path;

    for (int attempt = 0; attempt < 2; ++attempt) {
        bool used_pooled = false;
        std::unique_ptr<LifecycleConnection> connection;
        if (attempt == 0 && impl_->pooled_ && impl_->pooled_origin_ == origin) {
            if (pooled_connection_stale(*impl_->pooled_, http_monotonic_time() - impl_->pooled_since_)) {
                // Poison guard: a stale or expired pooled connection is
                // discarded before reuse and never retried on this attempt.
                impl_->pooled_.reset();
                impl_->pooled_origin_.clear();
            } else {
                connection = std::move(impl_->pooled_);
                impl_->pooled_origin_.clear();
                used_pooled = true;
            }
        }
        if (!connection) {
            std::string error;
            connection = connect_lifecycle(parsed, deadline, &error);
            if (!connection) return {false, 0, error};
        }
        auto outcome = exchange_lifecycle(*connection, parsed, target, authorization, content_type, body, user_agent, deadline);
        if (outcome.transport_ok) {
            if (outcome.reusable && !impl_->pooled_) {
                // Pool only after a fully framed exchange with no close signal.
                impl_->pooled_ = std::move(connection);
                impl_->pooled_origin_ = origin;
                impl_->pooled_since_ = http_monotonic_time();
            }
            return {true, outcome.status, std::string()};
        }
        // Transport failure: the connection is destroyed here and never pooled.
        connection.reset();
        // The lifecycle endpoints are idempotent router upserts, so retrying a
        // failed POST once on a fresh socket is safe. A pooled socket racing
        // the peer's close is retried; a fresh-connection failure is reported.
        if (used_pooled) continue;
        return {false, 0, outcome.error};
    }
    return {false, 0, "Lifecycle request failed"};
}

}
