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
#include <pthread.h>
#include <signal.h>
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

const char *const kBase64Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64_encode_bytes(const unsigned char *data, size_t length) {
    std::string out;
    out.reserve(((length + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < length) {
        const unsigned triple = (static_cast<unsigned>(data[i]) << 16)
            | (static_cast<unsigned>(data[i + 1]) << 8) | data[i + 2];
        out += kBase64Alphabet[(triple >> 18) & 63];
        out += kBase64Alphabet[(triple >> 12) & 63];
        out += kBase64Alphabet[(triple >> 6) & 63];
        out += kBase64Alphabet[triple & 63];
        i += 3;
    }
    const size_t rest = length - i;
    if (rest == 1) {
        const unsigned triple = static_cast<unsigned>(data[i]) << 16;
        out += kBase64Alphabet[(triple >> 18) & 63];
        out += kBase64Alphabet[(triple >> 12) & 63];
        out += "==";
    } else if (rest == 2) {
        const unsigned triple = (static_cast<unsigned>(data[i]) << 16)
            | (static_cast<unsigned>(data[i + 1]) << 8);
        out += kBase64Alphabet[(triple >> 18) & 63];
        out += kBase64Alphabet[(triple >> 12) & 63];
        out += kBase64Alphabet[(triple >> 6) & 63];
        out += "=";
    }
    return out;
}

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

// Strict RFC 9112 header-field parse: one field-line per CRLF; an empty field
// name or an observed obsolete line-fold (leading SP/HTAB continuation) is
// malformed rather than silently skipped. On failure `out` is left empty so no
// caller can consume a partial header set.
bool parse_lifecycle_headers(const std::string &block, std::vector<LifecycleHeader> *out) {
    out->clear();
    std::istringstream input(block);
    std::string line;
    // The block's first line is the status line (validated separately); only
    // subsequent lines are header fields.
    if (!std::getline(input, line)) return false;
    for (; std::getline(input, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && (line.front() == ' ' || line.front() == '\t')) return false; // obs-fold
        const auto colon = line.find(':');
        if (colon == std::string::npos) return false;
        const auto name = line.substr(0, colon);
        if (name.empty()) return false;
        for (char ch : name) {
            if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '_') return false;
        }
        const auto start = line.find_first_not_of(" \t", colon + 1);
        out->push_back({lower_copy(name), start == std::string::npos ? std::string() : trimmed(line.substr(start))});
    }
    return true;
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
            // Best-effort close_notify only; SSL_shutdown writes through the
            // OpenSSL socket BIO with plain write(), which would raise
            // SIGPIPE (SIG_DFL in the worker's main thread) on a reset peer.
            // Block the signal around the shutdown and restore it exactly,
            // so teardown can never kill the process; the return value is
            // ignored (an unanswered shutdown completes at close()).
            sigset_t blocked;
            sigemptyset(&blocked);
            sigaddset(&blocked, SIGPIPE);
            sigset_t previous;
            const bool masked = pthread_sigmask(SIG_BLOCK, &blocked, &previous) == 0;
            SSL_shutdown(ssl_);
            if (masked) pthread_sigmask(SIG_SETMASK, &previous, nullptr);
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
        // Protocol floor: the lifecycle channel is a trusted-control plane;
        // refuse sub-TLS-1.2 negotiation explicitly rather than trusting the
        // library default.
        if (!SSL_CTX_set_min_proto_version(ctx_, TLS1_2_VERSION)) {
            *error = "Failed to pin the lifecycle TLS protocol floor";
            return false;
        }
        SSL_CTX_set_verify(ctx_, SSL_VERIFY_PEER, nullptr);
        SSL_CTX_set_default_verify_paths(ctx_);
        const char *const cert_file_env = getenv("SSL_CERT_FILE");
        const char *const cert_dir_env = getenv("SSL_CERT_DIR");
        std::string cert_file = cert_file_env && *cert_file_env ? cert_file_env : "";
        std::string cert_dir = cert_dir_env && *cert_dir_env ? cert_dir_env : "";
        if (!cert_file.empty() || !cert_dir.empty()) {
            if (!SSL_CTX_load_verify_locations(
                    ctx_,
                    cert_file.empty() ? nullptr : cert_file.c_str(),
                    cert_dir.empty() ? nullptr : cert_dir.c_str())) {
                *error = "Failed to load lifecycle TLS trust anchors";
                return false;
            }
        }
        ssl_ = SSL_new(ctx_);
        if (!ssl_) { *error = "Failed to create lifecycle TLS connection"; return false; }
        auto tls_host = host;
        while (!tls_host.empty() && tls_host.back() == '.') tls_host.pop_back();
        if (!host_is_ip_address(tls_host)) {
            SSL_set_tlsext_host_name(ssl_, tls_host.c_str());
            if (X509_VERIFY_PARAM_set1_host(SSL_get0_param(ssl_), tls_host.c_str(), 0) != 1) {
                *error = "Failed to pin the lifecycle TLS hostname";
                return false;
            }
        } else if (X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(ssl_), tls_host.c_str()) != 1) {
            *error = "Failed to pin the lifecycle TLS IP address";
            return false;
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
    std::string location; // Location/URI answer header when a redirect arrived.
};

// One request/response exchange on an established connection. Framing rules
// mirror the worker's reference behavior: the response body carries no data
// the lifecycle channel consumes, so only complete framing (or a bounded read
// to EOF) matters. `reusable` is set only when the response was fully framed,
// the peer did not signal Connection: close, and the response was HTTP/1.1.
LifecycleExchange exchange_lifecycle(LifecycleConnection &connection,
                                     const HttpUrl &parsed,
                                     const std::string &target,
                                     const std::string &method,
                                     const std::string &authorization,
                                     const std::string &content_type,
                                     const std::string &body,
                                     const std::string &user_agent,
                                     const HttpDeadline &deadline) {
    LifecycleExchange outcome;
    {
        std::ostringstream request;
        request << method << " " << target << " HTTP/1.1\r\n"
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
    int informational = 0;
    for (;;) {
        size_t scan = 0;
        bool have_headers = false;
        while (!have_headers) {
            const auto end = buffer.find("\r\n\r\n", scan);
            if (end != std::string::npos) {
                have_headers = true;
                break;
            }
            // A \r\n\r\n delimiter can begin up to 3 bytes before the old
            // end, so the rescan must back up 3 bytes, not 1 — otherwise a
            // delimiter split across two reads is skipped forever (F4).
            scan = buffer.size() >= 3 ? buffer.size() - 3 : 0;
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
        // Strict response version: anything but HTTP/1.x is not an answer
        // this channel may interpret (guards HTTP/0.9, upgrade junk, and
        // garbage that would otherwise frame as a valid status line).
        if (version != "HTTP/1.1" && version != "HTTP/1.0") {
            outcome.error = "Unsupported lifecycle response version";
            return outcome;
        }
        status = std::atoi(code_text.c_str());
        if (status < 100 || status > 599) {
            outcome.error = "Out-of-range lifecycle response status";
            return outcome;
        }
        const auto consumed = header_end + 4;
        buffer.erase(0, consumed);
        if (status >= 100 && status < 200) {
            // Informational responses do not end the exchange; bound them so
            // a 1xx dribble cannot consume the whole POST deadline.
            if (++informational > 10) {
                outcome.error = "Too many informational lifecycle responses";
                return outcome;
            }
            continue;
        }
        break;
    }
    outcome.status = status;

    std::vector<LifecycleHeader> headers;
    if (!parse_lifecycle_headers(header_block, &headers)) {
        outcome.error = "Malformed lifecycle response headers";
        return outcome;
    }
    // Scan EVERY occurrence: duplicate Connection/Transfer-Encoding headers
    // and conflicting Content-Length values must not hide behind the first
    // match (F10).
    bool server_close = false;
    bool chunked = false;
    std::vector<std::string> length_values;
    for (const auto &entry : headers) {
        const std::string value = lower_copy(entry.value);
        if (entry.name == "connection" && value.find("close") != std::string::npos) server_close = true;
        if (entry.name == "transfer-encoding" && value.find("chunked") != std::string::npos) chunked = true;
        if (entry.name == "content-length") length_values.push_back(trimmed(entry.value));
    }
    std::string location;
    for (const auto &entry : headers) {
        if (location.empty() && entry.name == "location") location = trimmed(entry.value);
    }
    if (location.empty()) {
        for (const auto &entry : headers) {
            if (location.empty() && entry.name == "uri") location = trimmed(entry.value);
        }
    }
    outcome.location = std::move(location);
    if (!length_values.empty()) {
        const bool uniform = std::all_of(length_values.begin() + 1, length_values.end(),
            [&](const std::string &value) { return value == length_values.front(); });
        if (!uniform) {
            outcome.error = "Conflicting Content-Length headers in lifecycle response";
            return outcome;
        }
    }
    const std::string length_text = length_values.empty() ? std::string() : length_values.front();
    const bool has_length_header = !length_text.empty();
    size_t content_length = 0;
    const bool length_ok = parse_content_length_decimal(length_text, &content_length);
    if (has_length_header && !length_ok) {
        // A malformed Content-Length makes the framing untrustworthy; treating
        // it as absent could mask framing-attack desynchronization. Refuse.
        outcome.error = "Malformed Content-Length in lifecycle response";
        return outcome;
    }
    const bool has_length = has_length_header && length_ok;
    if (has_length && content_length > kMaxBodyBytes) {
        outcome.error = "Lifecycle response body exceeded limit";
        return outcome;
    }
    // F8: 204/304 never carry a body — framing them to EOF would block a
    // keep-alive connection until the deadline for no reason.
    if (status == 204 || status == 304) {
        outcome.transport_ok = true;
        outcome.reusable = !server_close && version == "HTTP/1.1";
        return outcome;
    }

    if (chunked) {
        HttpChunkedFramingProbe probe;
        for (;;) {
            const auto result = probe.update(buffer);
            if (result == ChunkedDecodeResult::Malformed) {
                outcome.error = "Malformed chunked lifecycle response";
                return outcome;
            }
            if (result == ChunkedDecodeResult::Complete) break;
            // Chunked-encoder runaway guard: the deadline bounds time and
            // this cap bounds the ACTUAL accumulated encoded bytes, so a
            // never-terminating encoder cannot loop or grow the buffer.
            if (buffer.size() > kMaxBodyBytes) {
                outcome.error = "Chunked lifecycle response exceeded limit";
                return outcome;
            }
            if (!read_more()) {
                outcome.error = "Connection closed before chunked lifecycle response completed";
                return outcome;
            }
        }
        outcome.transport_ok = true;
        // F7: any buffered bytes past the chunked terminator desynchronize
        // the next exchange — the socket is not reusable.
        const bool trailing = buffer.size() > probe.consumed();
        outcome.reusable = !server_close && version == "HTTP/1.1" && !trailing;
        return outcome;
    }
    if (has_length) {
        while (buffer.size() < content_length) {
            if (!read_more()) {
                if (status >= 200 && status < 300) {
                    // F3 parity with fallback_http_request: a 2xx answer
                    // stands once its headers arrived even when the optional
                    // body is truncated or times out; the connection is NOT
                    // reusable because the stream is desynchronized.
                    outcome.transport_ok = true;
                    return outcome;
                }
                outcome.error = "Connection closed before lifecycle response body completed";
                return outcome;
            }
        }
        outcome.transport_ok = true;
        // F7: bytes beyond the framed body mean the peer's stream has moved
        // on (or the framing lied) — never hand a desynchronized socket back.
        const bool trailing = buffer.size() > content_length;
        outcome.reusable = !server_close && version == "HTTP/1.1" && !trailing;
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
    pollfd probe{connection.fd(), POLLIN | POLLERR | POLLHUP | POLLNVAL, 0};
    const auto ready = poll(&probe, 1, 0);
    if (ready <= 0) return false; // Timeout or poll error: assume healthy.
    // F7: an error/hangup flag means the socket is done — including TLS,
    // where the old code blindly returned "healthy" on POLLERR|POLLHUP.
    if (probe.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
    if (probe.revents & POLLIN) {
        if (connection.ssl()) return true; // An unsolicited TLS record on an idle socket.
        // Any readable state is stale: EOF (FIN) ends the response stream and
        // any queued bytes (e.g., an unsolicited 408) must not poison the next
        // exchange — discard and reconnect instead.
        return true;
    }
    return false;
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

// Request-line and header values travel on a reused keep-alive connection, so
// any CR/LF/NUL in them could split the request or inject headers.
bool lifecycle_value_is_sendable(const std::string &value) {
    return value.find_first_of("\r\n\0") == std::string::npos;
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
    if (!lifecycle_value_is_sendable(path) || !lifecycle_value_is_sendable(authorization)
        || !lifecycle_value_is_sendable(content_type) || !lifecycle_value_is_sendable(user_agent)) {
        return {false, 0, "Lifecycle request field contains illegal control characters"};
    }
    // Reference parity: URL userinfo supplies Basic auth when no explicit
    // Authorization header is passed (and is stripped from the wire URL).
    std::string header_authorization = authorization;
    if (header_authorization.empty()) {
        if (const auto credentials = parsed.credentials()) {
            const std::string bytes = credentials->first + ":" + credentials->second;
            header_authorization = "Basic " + base64_encode_bytes(
                reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size());
        }
    }
    if (!lifecycle_value_is_sendable(header_authorization)) {
        return {false, 0, "Lifecycle request field contains illegal control characters"};
    }
    const HttpDeadline deadline(total_seconds > 0 ? total_seconds : kDefaultTimeoutSeconds, true, cancelled);
    std::string method = "POST";
    std::string request_body = body;
    std::string request_content_type = content_type;

    for (int redirect = 0;; ++redirect) {
    const std::string origin = parsed.scheme + "://" + parsed.host + ":" + std::to_string(parsed.port());
    if (impl_->pooled_ && impl_->pooled_origin_ != origin) {
        // F11: the pooled slot belongs to a previous origin; release it so
        // the new origin's connection can be pooled instead of squatting.
        impl_->pooled_.reset();
        impl_->pooled_origin_.clear();
    }
    // Join `path` onto the URL path normalizing a single separator, keeping
    // any query string re-attached (no double slashes, no path-after-query).
    std::string joined_path = parsed.path;
    if (!path.empty()) {
        if (joined_path.empty() && path.front() != '/') joined_path = "/" + path;
        else if (!joined_path.empty() && joined_path.back() == '/' && path.front() == '/') joined_path += path.substr(1);
        else joined_path += path;
    }
    HttpUrl target_url = parsed;
    target_url.path = joined_path;
    target_url.remove_credentials();
    const std::string target = target_url.request_target();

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
        auto outcome = exchange_lifecycle(*connection, parsed, target, method, header_authorization,
                                          request_content_type, request_body, user_agent, deadline);
        if (outcome.transport_ok) {
            // Redirect parity with fallback_http_request: follow 301/302/303/
            // 307/308 with a Location/URI header, capped at 10 hops, applying
            // the method/body rules and stripping auth across origins.
            const int status = outcome.status;
            if ((status == 301 || status == 302 || status == 303 || status == 307 || status == 308)
                && !outcome.location.empty()) {
                HttpUrl next;
                try {
                    next = parsed.resolve(outcome.location);
                    next.require_http();
                } catch (const std::exception &) {
                    return {true, status, std::string()};
                }
                if (redirect >= 9) return {false, 0, "Too many lifecycle redirects"};
                if (status == 303 || status == 301 || status == 302) {
                    method = "GET";
                    request_body.clear();
                    if (request_content_type.rfind("multipart/", 0) == 0) request_content_type.clear();
                }
                const bool same_origin = parsed.same_origin(next);
                if (!same_origin) header_authorization.clear();
                if (same_origin && outcome.reusable) {
                    // A same-origin hop legitimately keeps the pooled socket
                    // (origin unchanged); a cross-origin hop drops it.
                    impl_->pooled_ = std::move(connection);
                    impl_->pooled_origin_ = origin;
                    impl_->pooled_since_ = http_monotonic_time();
                }
                parsed = std::move(next);
                break; // Restart the attempt loop against the resolved target.
            }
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
    }
    return {false, 0, "Lifecycle request failed"};
}

}
