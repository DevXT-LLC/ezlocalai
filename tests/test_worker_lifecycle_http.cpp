// DeepOpt r5 E3: lifecycle connection reuse gates — one test per discarded
// round-1 (f4a134d) defect class plus the happy path, over loopback sockets.
// usage: test_worker_lifecycle_http (TLS fixture generated in-memory)
#include "ezlocalai/http_chunked_framing.hpp"
#include "ezlocalai/http_deadline.hpp"
#include "ezlocalai/worker_lifecycle_http.hpp"

#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

#include <arpa/inet.h>
#include <atomic>
#include <mutex>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace std::chrono_literals;

namespace {

int failures = 0;
void check(bool condition, const std::string &name) {
    std::printf("%s %s\n", condition ? "PASS" : "FAIL", name.c_str());
    if (!condition) ++failures;
}

bool write_all(int fd, const std::string &data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const auto n = send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string read_request_headers(int fd) {
    std::string buffer;
    for (;;) {
        const auto end = buffer.find("\r\n\r\n");
        if (end != std::string::npos) return buffer.substr(0, end + 4);
        char chunk[4096];
        const auto n = recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) return {};
        buffer.append(chunk, static_cast<size_t>(n));
    }
}

bool header_present(const std::string &block, const std::string &name) {
    std::istringstream input(block);
    for (std::string line; std::getline(input, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        for (auto &c : line) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (line.compare(0, name.size() + 1, name + ":") == 0) return true;
    }
    return false;
}

// In-memory self-signed localhost TLS material (Gemini review of PR #185):
// the certificate and private key are generated with OpenSSL and never
// written to disk, so no private key material can be baked into build
// directories or shipped image layers. The client trust anchor
// (SSL_CERT_FILE) must be a readable file, so only the PUBLIC certificate
// is written to a mkstemp temporary file and unlinked on destruction.
// Pattern mirrors the Certificate helper in tests/test_tunnel_redirects.cpp.
struct TlsMaterial {
    X509 *cert = nullptr;
    EVP_PKEY *key = nullptr;
    std::string cert_path; // temporary file holding ONLY the public certificate
    TlsMaterial() {
        key = EVP_PKEY_Q_keygen(nullptr, nullptr, "EC", "P-256");
        cert = X509_new();
        if (!key || !cert) return;
        X509_set_version(cert, 2);
        ASN1_INTEGER_set(X509_get_serialNumber(cert), 1);
        X509_gmtime_adj(X509_getm_notBefore(cert), -60);
        X509_gmtime_adj(X509_getm_notAfter(cert), 3600);
        X509_set_pubkey(cert, key);
        auto *name = X509_get_subject_name(cert);
        X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC,
                                   reinterpret_cast<const unsigned char *>("127.0.0.1"), -1, -1, 0);
        X509_set_issuer_name(cert, name);
        X509V3_CTX extensions{};
        X509V3_set_ctx(&extensions, cert, cert, nullptr, nullptr, 0);
        for (const auto &item :
             {std::pair<int, const char *>{NID_subject_alt_name, "IP:127.0.0.1"},
              {NID_basic_constraints, "critical,CA:TRUE"}}) {
            auto *extension =
                X509V3_EXT_conf_nid(nullptr, &extensions, item.first, const_cast<char *>(item.second));
            if (extension && X509_add_ext(cert, extension, -1)) X509_EXTENSION_free(extension);
        }
        if (X509_sign(cert, key, EVP_sha256()) <= 0) return;
        char path[] = "/tmp/ezlocalai-lifecycle-cert-XXXXXX";
        const auto fd = mkstemp(path);
        if (fd < 0) return;
        auto *output = fdopen(fd, "w");
        if (!output || !PEM_write_X509(output, cert)) {
            if (output) fclose(output); else close(fd);
            return;
        }
        fclose(output);
        cert_path = path;
    }
    ~TlsMaterial() {
        if (cert) X509_free(cert);
        if (key) EVP_PKEY_free(key);
        if (!cert_path.empty()) unlink(cert_path.c_str());
    }
    TlsMaterial(const TlsMaterial &) = delete;
    TlsMaterial &operator=(const TlsMaterial &) = delete;
    // Fresh server-side context per test server; SSL_CTX_use_* duplicates
    // the cert/key, so each caller owns and frees its own ctx.
    SSL_CTX *server_context() const {
        SSL_CTX *ctx = SSL_CTX_new(TLS_server_method());
        if (!ctx || !cert || !key) return ctx;
        SSL_CTX_use_certificate(ctx, cert);
        SSL_CTX_use_PrivateKey(ctx, key);
        return ctx;
    }
    bool valid() const { return cert && key && !cert_path.empty(); }
};

struct TestServer {
    int listener = -1;
    int port = 0;
    std::atomic<int> accepted{0};
    std::atomic<bool> running{true};
    std::function<std::string(const std::string &, int)> on_request;
    // Close the FIRST accepted connection immediately after answering it —
    // a deterministic idle keep-alive drop (FIN) for poison-pool controls.
    bool close_first_after_answer = false;
    std::thread thread;
    // Round-2 review (detached-thread UAF class): handler threads and their
    // fds were detached and could outlive stop(), racing `running` and the
    // stack object. Handlers are tracked and joined instead; the handler
    // OWNS its fd (closing it there is the deterministic peer FIN the
    // poison-pool control depends on) and deregisters it under `conn_mutex`,
    // so stop() shuts down exactly the fds still open, then joins every
    // handler before this stack object is destroyed. No double-close and no
    // recycled-fd shutdown.
    std::vector<std::thread> handlers;
    std::mutex conn_mutex;
    std::vector<int> connections;

    int start(const std::function<std::string(const std::string &, int)> &handler) {
        on_request = handler;
        listener = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = 0;
        if (bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0) return -1;
        socklen_t length = sizeof(address);
        getsockname(listener, reinterpret_cast<sockaddr *>(&address), &length);
        port = ntohs(address.sin_port);
        if (listen(listener, 8) != 0) return -1;
        thread = std::thread([this]() {
            while (running) {
                pollfd probe{listener, POLLIN, 0};
                const auto ready = poll(&probe, 1, 50);
                if (!running) break;
                if (ready <= 0) continue;
                const int fd = accept(listener, nullptr, nullptr);
                if (fd < 0) continue;
                const int index = ++accepted;
                {
                    std::lock_guard<std::mutex> lock(conn_mutex);
                    connections.push_back(fd);
                }
                handlers.emplace_back([this, fd, index]() {
                    for (;;) {
                        const auto block = read_request_headers(fd);
                        if (block.empty()) break;
                        const auto response = on_request ? on_request(block, index) : std::string();
                        if (!response.empty() && !write_all(fd, response)) break;
                        if (close_first_after_answer && index == 1) break; // FIN the first pooled socket
                    }
                    // The handler owns its fd: closing it here IS the
                    // deterministic peer FIN/RST the controls rely on.
                    // Deregistering under the same lock keeps stop() from
                    // shutting down a fd it may already have recycled.
                    {
                        std::lock_guard<std::mutex> lock(conn_mutex);
                        for (auto it = connections.begin(); it != connections.end(); ++it) {
                            if (*it == fd) { connections.erase(it); break; }
                        }
                    }
                    close(fd);
                });
            }
        });
        return port;
    }
    void stop() {
        running = false;
        if (thread.joinable()) thread.join();
        // Unblock any handler parked in recv (its fd is still open: the
        // handler only closes its fd after deregistering it), then join
        // every handler before this stack object is destroyed.
        {
            std::lock_guard<std::mutex> lock(conn_mutex);
            for (int fd : connections) shutdown(fd, SHUT_RDWR);
        }
        for (auto &handler : handlers) if (handler.joinable()) handler.join();
        handlers.clear();
        {
            std::lock_guard<std::mutex> lock(conn_mutex);
            connections.clear();
        }
        if (listener >= 0) close(listener);
        listener = -1;
    }
};

std::string ok_response(bool close_connection = false) {
    return std::string("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n")
        + (close_connection ? "Connection: close" : "Connection: keep-alive") + "\r\n\r\n{}";
}

long elapsed_ms(const std::chrono::steady_clock::time_point &start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
}

int open_fd_count() {
    DIR *dir = opendir("/proc/self/fd");
    if (!dir) return -1;
    int count = 0;
    while (dirent *entry = readdir(dir)) {
        if (strcmp(entry->d_name, ".") && strcmp(entry->d_name, "..")) ++count;
    }
    closedir(dir);
    return count;
}

std::string url_for(int port) { return "http://127.0.0.1:" + std::to_string(port) + "/"; }

// ---------------------------------------------------------------------------
// Happy path: consecutive POSTs to one origin reuse a single connection.
// ---------------------------------------------------------------------------
void test_reuse_single_connection() {
    TestServer server;
    auto port = server.start([](const std::string &block, int) {
        check(header_present(block, "connection"), "reuse_request_announces_keep_alive");
        return ok_response(false);
    });
    ezlocalai::WorkerLifecycleHttp channel;
    bool all_ok = true;
    for (int i = 0; i < 3; ++i) {
        const auto result = channel.post(url_for(port), "/v1/router/heartbeat", "Bearer key",
                                         "application/json", "{\"beat\":" + std::to_string(i) + "}", "test-agent", 5);
        all_ok = all_ok && result.transport_ok && result.status == 200;
    }
    check(all_ok, "reuse_all_posts_succeed");
    check(server.accepted.load() == 1, "reuse_single_connection");
    server.stop();
}

// ---------------------------------------------------------------------------
// Pool-poisoning + peer-close race: the pooled socket died after its framed
// response; reuse must detect it and succeed via a fresh connection.
// ---------------------------------------------------------------------------
void test_poisoned_pool_recovers() {
    TestServer server;
    server.close_first_after_answer = true; // FIN the first pooled socket (hyper-style idle drop).
    auto port = server.start([](const std::string &, int) { return ok_response(false); });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto first = channel.post(url_for(port), "/v1/router/register", "", "application/json", "{}", "test-agent", 5);
    check(first.transport_ok && first.status == 200, "poison_first_post_ok");
    std::this_thread::sleep_for(80ms); // let the FIN land before the reuse
    const auto second = channel.post(url_for(port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
    check(second.transport_ok && second.status == 200, "poison_pool_recovery_succeeds");
    check(server.accepted.load() == 2, "poison_pool_forces_real_reconnect");
    server.stop();
}

void test_server_close_never_reused() {
    TestServer server;
    auto port = server.start([](const std::string &, int) { return ok_response(true); });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto first = channel.post(url_for(port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
    const auto second = channel.post(url_for(port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
    check(first.transport_ok && first.status == 200, "close_first_ok");
    check(second.transport_ok && second.status == 200, "close_second_ok");
    check(server.accepted.load() == 2, "close_connection_not_reused");
    server.stop();
}

// ---------------------------------------------------------------------------
// SIGPIPE class: writing on a pooled socket the peer reset with RST must not
// kill the process, and the thread's signal mask must be restored untouched.
// ---------------------------------------------------------------------------
void test_sigpipe_guard() {
    TestServer server;
    auto port = server.start([](const std::string &, int) { return ok_response(false); });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto first = channel.post(url_for(port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
    check(first.transport_ok && first.status == 200, "sigpipe_first_ok");
    const auto second = channel.post(url_for(port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
    check(second.transport_ok && second.status == 200, "sigpipe_process_survived_and_post_ok");
    sigset_t current;
    pthread_sigmask(0, nullptr, &current);
    check(!sigismember(&current, SIGPIPE), "sigpipe_handler_state_restored");
    server.stop();

    // Deterministic write-to-dead-peer at the guarded primitive the channel
    // shares: a plain socket whose peer is gone must surface EPIPE through
    // http_write, never SIGPIPE. Without the MSG_NOSIGNAL guard this test
    // process would die on the write.
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address));
    socklen_t length = sizeof(address);
    getsockname(listener, reinterpret_cast<sockaddr *>(&address), &length);
    listen(listener, 1);
    const int client = socket(AF_INET, SOCK_STREAM, 0);
    connect(client, reinterpret_cast<sockaddr *>(&address), sizeof(address));
    int accepted = accept(listener, nullptr, nullptr);
    close(accepted); // Peer fully gone; the next writes eventually RST.
    ezlocalai::HttpDeadline deadline(3.0, false);
    bool saw_write_error = false;
    const std::string payload(64, 'x');
    for (int i = 0; i < 40 && !saw_write_error; ++i) {
        const auto n = ezlocalai::http_write(client, nullptr, payload.data(), payload.size(), deadline);
        if (n < 0) { saw_write_error = errno == EPIPE || errno == ECONNRESET || errno == ECANCELED || deadline.expired(); break; }
        std::this_thread::sleep_for(50ms);
    }
    check(saw_write_error, "sigpipe_primitive_reports_error_not_signal");
    close(client);
    close(listener);
}

// ---------------------------------------------------------------------------
// Chunked-encoder class: a never-terminating chunked body must end at the
// total deadline (bounded time) instead of looping forever; malformed
// framing must fail immediately. Framing uses the shared
// HttpChunkedFramingProbe / decode_http_chunked_body.
// ---------------------------------------------------------------------------
void test_chunked_framing_pure() {
    std::string decoded;
    check(ezlocalai::decode_http_chunked_body("5\r\nhello\r\n0\r\n\r\n", &decoded) && decoded == "hello",
          "chunked_decode_complete");
    check(!ezlocalai::decode_http_chunked_body("5\r\nhel", &decoded), "chunked_decode_incomplete");
    std::string malformed;
    check(!ezlocalai::decode_http_chunked_body("zz\r\n\r\n0\r\n\r\n", &malformed), "chunked_decode_malformed");
    // The probe consumes the cumulative encoded buffer, as the receive loop does.
    ezlocalai::HttpChunkedFramingProbe probe;
    std::string encoded;
    encoded += "5\r\nhel";
    check(probe.update(encoded) == ezlocalai::ChunkedDecodeResult::Incomplete, "probe_incomplete");
    encoded += "lo\r\n";
    check(probe.update(encoded) == ezlocalai::ChunkedDecodeResult::Incomplete, "probe_after_data");
    encoded += "0\r";
    check(probe.update(encoded) == ezlocalai::ChunkedDecodeResult::Incomplete, "probe_trailer_cr");
    encoded += "\n\r\n";
    check(probe.update(encoded) == ezlocalai::ChunkedDecodeResult::Complete, "probe_complete");
    // F7 regression control: consumed() was 2 bytes short of the encoded
    // stream, which made the pooled-socket trailing check read EVERY chunked
    // response as carrying trailing garbage and killed keep-alive reuse.
    check(probe.consumed() == encoded.size(), "probe_consumed_matches_stream");
    ezlocalai::HttpChunkedFramingProbe bad;
    check(bad.update("zz\r\n") == ezlocalai::ChunkedDecodeResult::Malformed, "probe_malformed_size");
}

void test_chunked_runaway_bounded() {
    TestServer server;
    server.start([](const std::string &, int) {
        return std::string("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n5\r\nhello");
    });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto start = std::chrono::steady_clock::now();
    const auto result = channel.post(url_for(server.port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 1.0);
    const auto took = elapsed_ms(start);
    check(!result.transport_ok, "chunked_runaway_fails");
    check(took < 5000, "chunked_runaway_deadline_bounded");
    // Malformed chunked framing must fail without waiting for the deadline.
    TestServer bad_server;
    bad_server.start([](const std::string &, int) {
        return std::string("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n");
    });
    const auto malformed_start = std::chrono::steady_clock::now();
    const auto malformed = channel.post(url_for(bad_server.port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
    check(!malformed.transport_ok && elapsed_ms(malformed_start) < 4000, "chunked_malformed_rejected");
    bad_server.stop();
    server.stop();
}

// ---------------------------------------------------------------------------
// Deadline/cancellation contract preserved from worker_router_post: a
// cancelled request fails promptly with no HTTP answer.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// F7 end-to-end control: chunked 200 keep-alive answers must reuse ONE
// pooled connection. Before the probe.consumed() fix the 2-byte shortfall
// marked every chunked response as carrying trailing garbage, so the second
// post silently reconnected (accepted == 2).
// ---------------------------------------------------------------------------
void test_chunked_reuse_single_connection() {
    TestServer server;
    server.start([](const std::string &, int) {
        return std::string("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n5\r\nhello\r\n0\r\n\r\n");
    });
    ezlocalai::WorkerLifecycleHttp channel;
    bool all_ok = true;
    for (int i = 0; i < 3; ++i) {
        const auto result = channel.post(url_for(server.port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
        all_ok = all_ok && result.transport_ok && result.status == 200;
    }
    check(all_ok, "chunked_posts_all_succeed");
    check(server.accepted.load() == 1, "chunked_reuse_single_connection");
    server.stop();
}

void test_cancellation_deadline() {
    TestServer server;
    server.start([](const std::string &, int) { return ok_response(false); });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto start = std::chrono::steady_clock::now();
    const auto result = channel.post(url_for(server.port), "/v1/router/heartbeat", "", "application/json", "{}",
                                     "test-agent", 5, [] { return true; });
    const auto took = elapsed_ms(start);
    check(!result.transport_ok && result.status == 0, "cancelled_post_fails");
    check(took < 2000, "cancelled_post_fast");
    server.stop();
}

// ---------------------------------------------------------------------------
// Double-close / leak class: single-owner RAII release. Repeated
// channel+connection lifecycles must not leak or double-release descriptors
// (a double close would either fail here or close an unrelated recycled fd).
// ---------------------------------------------------------------------------
void test_single_owner_release() {
    const int baseline = open_fd_count();
    for (int i = 0; i < 25; ++i) {
        TestServer server;
        server.start([](const std::string &, int) { return ok_response(true); });
        ezlocalai::WorkerLifecycleHttp channel;
        channel.post(url_for(server.port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
        server.stop();
    }
    // F14: error-path teardown (server answers 503 then closes mid-exchange)
    // exercises the same single-owner release on failure branches, where
    // the old check only covered plain happy paths.
    for (int i = 0; i < 10; ++i) {
        TestServer server;
        server.start([](const std::string &, int) {
            return std::string("HTTP/1.1 503 Gone\r\nContent-Length: 9999\r\nConnection: close\r\n\r\nx");
        });
        ezlocalai::WorkerLifecycleHttp channel;
        channel.post(url_for(server.port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 1);
        server.stop();
    }
    check(open_fd_count() - baseline <= 1, "no_fd_leak_single_owner_release");
}

// ---------------------------------------------------------------------------
// TLS class: reuse works over TLS, and an idle-but-open peer can never hang
// the exchange — the shared HttpDeadline bounds every wait (the guard that
// replaces the round-1 prototype's SSL_pending probes).
// ---------------------------------------------------------------------------
struct TlsServer {
    int listener = -1;
    int port = 0;
    std::atomic<int> accepted{0};
    std::atomic<bool> running{true};
    SSL_CTX *ctx = nullptr;
    std::thread thread;
    // When non-empty, stall after the first response (peer idle-open test).
    std::atomic<int> requests{0};
    std::atomic<bool> stall{false};
    // Round-2 review (detached-thread UAF class): tracked + joined in stop()
    // exactly as in TestServer, so no handler can touch the stack object
    // (or the freed ctx) after stop() returns.
    std::vector<std::thread> handlers;
    std::vector<int> connections;

    int start(const TlsMaterial &material) {
        listener = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = 0;
        bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address));
        socklen_t length = sizeof(address);
        getsockname(listener, reinterpret_cast<sockaddr *>(&address), &length);
        port = ntohs(address.sin_port);
        listen(listener, 8);
        ctx = material.server_context();
        thread = std::thread([this]() {
            while (running) {
                pollfd probe{listener, POLLIN, 0};
                if (poll(&probe, 1, 50) <= 0) continue;
                const int fd = accept(listener, nullptr, nullptr);
                if (fd < 0) continue;
                ++accepted;
                connections.push_back(fd);
                handlers.emplace_back([this, fd]() {
                    SSL *ssl = SSL_new(ctx);
                    SSL_set_fd(ssl, fd);
                    // The fd is registered in `connections` and closed by
                    // stop() after joining this handler: closing it here too
                    // would be a double-close (or a shutdown/close of a
                    // recycled fd). Just release the SSL object and return.
                    if (SSL_accept(ssl) != 1) { SSL_free(ssl); return; }
                    for (;;) {
                        std::string buffer;
                        bool eof = false;
                        for (;;) {
                            if (buffer.find("\r\n\r\n") != std::string::npos) break;
                            char chunk[4096];
                            const auto n = SSL_read(ssl, chunk, sizeof(chunk));
                            if (n <= 0) { eof = true; break; }
                            buffer.append(chunk, static_cast<size_t>(n));
                        }
                        if (eof) break;
                        ++requests;
                        if (stall) {
                            // Idle-open peer that NEVER answers (negative
                            // control): hold the connection without closing
                            // or writing; the client must fail only via the
                            // total deadline, never hang.
                            while (running) std::this_thread::sleep_for(20ms);
                            break;
                        }
                        const std::string response = ok_response(false);
                        if (SSL_write(ssl, response.data(), static_cast<int>(response.size())) <= 0) break;
                    }
                    SSL_free(ssl);
                    // fd closed by stop() after join — never here.
                });
            }
        });
        return port;
    }
    void stop() {
        running = false;
        stall = false;
        if (thread.joinable()) thread.join();
        for (int fd : connections) shutdown(fd, SHUT_RDWR);
        for (auto &handler : handlers) if (handler.joinable()) handler.join();
        handlers.clear();
        for (int fd : connections) close(fd);
        connections.clear();
        if (listener >= 0) close(listener);
        listener = -1;
        if (ctx) { SSL_CTX_free(ctx); ctx = nullptr; } // no dangling ctx
    }
};

void test_tls_reuse_and_idle_bound(const TlsMaterial &material) {
    // The fixture is an in-memory self-signed localhost certificate: it is
    // not trusted by the system store, so the client is pointed at the
    // temporary PUBLIC-cert file via SSL_CERT_FILE (the supported override
    // the channel honors), mirroring the worker's SSL_CERT_FILE-driven
    // verification path. The private key never touches disk.
    setenv("SSL_CERT_FILE", material.cert_path.c_str(), 1);
    TlsServer server;
    server.start(material);
    const std::string url = "https://127.0.0.1:" + std::to_string(server.port) + "/";
    ezlocalai::WorkerLifecycleHttp channel;
    const auto first = channel.post(url, "/v1/router/register", "Bearer key", "application/json", "{}", "test-agent", 5);
    const auto second = channel.post(url, "/v1/router/heartbeat", "Bearer key", "application/json", "{}", "test-agent", 5);
    check(first.transport_ok && first.status == 200, "tls_first_ok");
    check(second.transport_ok && second.status == 200, "tls_second_ok");
    check(server.accepted.load() == 1, "tls_single_connection_reused");

    // SSL_pending-hang class: with the peer idle-open, the exchange must
    // end at the total deadline (or recover within it) — never hang.
    server.stall = true;
    const auto start = std::chrono::steady_clock::now();
    const auto stalled = channel.post(url, "/v1/router/heartbeat", "Bearer key", "application/json", "{}", "test-agent", 1.0);
    const auto took = elapsed_ms(start);
    // Negative control: the peer never answers, so BOTH the pooled retry and
    // the fresh-socket retry must fail via the 1.0 s total deadline — the
    // exchange is bounded AND reported as failed (the old test asserted only
    // an unbounded upper limit and ignored the verdict).
    check(!stalled.transport_ok && stalled.status == 0, "tls_idle_open_exchange_fails");
    check(took < 4000, "tls_idle_open_bounded_by_deadline");
    // Fully tear down the never-answering peer before the TLS-RST gate.
    server.stall = false;
    std::this_thread::sleep_for(50ms);
    server.stop();
    unsetenv("SSL_CERT_FILE"); // do not leak the trust anchor into later runs
}

}

// ---------------------------------------------------------------------------
// F4 negative control: a \r\n\r\n delimiter split across two TCP reads. The
// old header scan rewound only one byte, so the terminator spanning the read
// boundary was skipped forever and the exchange ran to the deadline.
// ---------------------------------------------------------------------------
void test_split_header_delimiter() {
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address));
    socklen_t length = sizeof(address);
    getsockname(listener, reinterpret_cast<sockaddr *>(&address), &length);
    listen(listener, 1);
    std::thread server([listener]() {
        const int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) return;
        char chunk[4096];
        recv(fd, chunk, sizeof(chunk), 0); // request line/headers arrive together
        const std::string head = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n";
        const std::string tail = "\r\n{}";
        write_all(fd, head);
        std::this_thread::sleep_for(60ms); // split inside the delimiter
        write_all(fd, tail);
        std::this_thread::sleep_for(200ms);
        close(fd);
    });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto start = std::chrono::steady_clock::now();
    const auto result = channel.post(url_for(ntohs(address.sin_port)), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 3);
    const auto took = elapsed_ms(start);
    check(result.transport_ok && result.status == 200, "split_delimiter_exchange_ok");
    check(took < 2500, "split_delimiter_no_deadline_stall");
    server.join();
    close(listener);
}

// ---------------------------------------------------------------------------
// F3 negative control: a 2xx answer stands when the optional body is
// truncated by an early close (fallback_http_request parity); a non-2xx
// truncated body is still a failure.
// ---------------------------------------------------------------------------
void test_2xx_truncated_body_ok() {
    TestServer server;
    server.start([](const std::string &, int) {
        return std::string("HTTP/1.1 200 OK\r\nContent-Length: 20\r\nConnection: close\r\n\r\n{}");
    });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
    check(result.transport_ok && result.status == 200, "2xx_truncated_body_acknowledged");
    TestServer error_server;
    error_server.start([](const std::string &, int) {
        return std::string("HTTP/1.1 500 Fail\r\nContent-Length: 20\r\nConnection: close\r\n\r\n{}");
    });
    const auto error_result = channel.post(url_for(error_server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
    check(!error_result.transport_ok, "non2xx_truncated_body_fails");
    server.stop();
    error_server.stop();
}

// ---------------------------------------------------------------------------
// F3 redirect parity: 307 replays the POST, 303 flips to GET, an endless
// loop fails at the 10-request cap (1 initial + 9 followed hops).
// ---------------------------------------------------------------------------
std::string redirect_response(int status, const std::string &location) {
    return "HTTP/1.1 " + std::to_string(status) + " Redirect\r\nContent-Length: 0\r\nConnection: keep-alive\r\nLocation: "
        + location + "\r\n\r\n";
}

std::string target_method(const std::string &block) {
    const auto line_end = block.find("\r\n");
    const auto line = block.substr(0, line_end == std::string::npos ? std::string::npos : line_end);
    const auto space = line.find(' ');
    return space == std::string::npos ? std::string() : line.substr(0, space);
}

std::string target_path(const std::string &block) {
    const auto line_end = block.find("\r\n");
    const auto line = block.substr(0, line_end == std::string::npos ? std::string::npos : line_end);
    const auto space = line.find(' ');
    if (space == std::string::npos) return {};
    auto rest = line.substr(space + 1);
    const auto next = rest.find(' ');
    return next == std::string::npos ? rest : rest.substr(0, next);
}

std::string target_of(const std::string &block) {
    // Same as target_path; kept as a named alias for the 307/303 tests.
    return target_path(block);
}

// ---------------------------------------------------------------------------
// Round-3 review controls (job bcae016b findings): duplicate Transfer-Encoding
// headers must not bypass the single-chunked trust check, a 204/304 carrying
// Transfer-Encoding must not be marked reusable, an unframed 2xx whose body
// stream errors mid-flight must FAIL (not stand on a success fallback), and
// 301/308 must follow with verbatim targets and the correct method rules.
// ---------------------------------------------------------------------------
void test_round3_framing_controls() {
    // (1) Duplicate Transfer-Encoding headers: gzip + chunked must be
    // rejected, not trusted because the second header looked chunked.
    {
        TestServer server;
        server.start([](const std::string &, int) {
            return std::string("HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n");
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(!result.transport_ok, "duplicate_te_headers_rejected");
        server.stop();
    }
    // (1b) Duplicated chunked + chunked must also be rejected (two fields).
    {
        TestServer server;
        server.start([](const std::string &, int) {
            return std::string("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n");
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(!result.transport_ok, "duplicated_chunked_te_rejected");
        server.stop();
    }
    // (2) A 204 with Transfer-Encoding is never reusable: the second post
    // must open a NEW connection rather than reuse the desynced one.
    {
        TestServer server;
        server.start([](const std::string &, int) {
            return std::string("HTTP/1.1 204 No Content\r\nTransfer-Encoding: chunked\r\n\r\n");
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto first = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(first.transport_ok && first.status == 204, "204_with_te_transport_ok");
        const auto second = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(second.transport_ok, "204_with_te_second_post_ok");
        check(server.accepted.load() == 2, "204_with_te_not_reused");
        server.stop();
    }
    // (3) Unframed 2xx with a clean peer EOF after a partial body (no
    // Content-Length, no chunked): the answer STANDS via the clean-EOF path
    // (got == 0), and the connection is not reusable. close_first_after_answer
    // makes the peer actually close after the partial body — without it the
    // socket stays open and the test would burn the whole deadline. The ERROR
    // path (deadline expiry with the stream open) is the stall test below.
    {
        TestServer server;
        server.close_first_after_answer = true;
        server.start([](const std::string &, int) {
            return "HTTP/1.1 200 OK\r\n\r\npartial";
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 5);
        check(result.transport_ok && result.status == 200, "unframed_clean_eof_succeeds");
        server.stop();
    }
    // (3b) Unframed 2xx whose stream stays OPEN past the total deadline: the
    // client must FAIL via the deadline, never hang and never falsely succeed.
    // The handler writes headers + a partial body and then holds the socket
    // open WITHOUT closing it — a clean EOF here would make the answer stand
    // by design, so the fd is parked (tracked in `held`) rather than closed.
    {
        struct StallServer {
            int listener = -1, port = 0;
            std::thread thread;
            std::atomic<bool> stop_flag{false};
            std::mutex mutex;
            std::vector<int> held;
            // Round-4 review (detached-thread UAF regression): handler
            // threads are tracked and joined in stop(), and their fds are
            // closed exactly once by stop() after joining.
            std::vector<std::thread> handlers;
            void start() {
                listener = socket(AF_INET, SOCK_STREAM, 0);
                sockaddr_in a{};
                a.sin_family = AF_INET;
                a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                a.sin_port = 0;
                bind(listener, reinterpret_cast<sockaddr *>(&a), sizeof(a));
                socklen_t length = sizeof(a);
                getsockname(listener, reinterpret_cast<sockaddr *>(&a), &length);
                port = ntohs(a.sin_port);
                listen(listener, 1);
                thread = std::thread([this]() {
                    while (!stop_flag.load()) {
                        pollfd probe{listener, POLLIN, 0};
                        if (poll(&probe, 1, 50) <= 0) continue;
                        const int fd = accept(listener, nullptr, nullptr);
                        if (fd < 0) continue;
                        {
                            std::lock_guard<std::mutex> lock(mutex);
                            held.push_back(fd);
                        }
                        handlers.emplace_back([fd]() {
                            char buf[4096];
                            const ssize_t n = recv(fd, buf, sizeof(buf), 0);
                            if (n > 0) {
                                const std::string headers = "HTTP/1.1 200 OK\r\n\r\n";
                                send(fd, headers.data(), headers.size(), MSG_NOSIGNAL);
                                const std::string partial = "partial-body";
                                send(fd, partial.data(), partial.size(), MSG_NOSIGNAL);
                            }
                            // The fd stays OPEN: the stream is held until
                            // stop() force-closes it after joining this
                            // handler. The handler never closes the fd.
                        });
                    }
                });
            }
            void stop() {
                stop_flag = true;
                if (thread.joinable()) thread.join();
                // Unblock any handler parked in recv, join every handler,
                // then close each fd exactly once.
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    for (int fd : held) shutdown(fd, SHUT_RDWR);
                }
                for (auto &handler : handlers) if (handler.joinable()) handler.join();
                handlers.clear();
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    for (int fd : held) close(fd);
                    held.clear();
                }
                if (listener >= 0) close(listener);
                listener = -1;
            }
        };
        StallServer server;
        server.start();
        ezlocalai::WorkerLifecycleHttp channel;
        const auto started = std::chrono::steady_clock::now();
        const auto result = channel.post("http://127.0.0.1:" + std::to_string(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 1.0);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        check(!result.transport_ok, "unframed_open_stall_midbody_fails");
        check(elapsed >= 0.9 && elapsed < 4.0, "unframed_open_stall_bounded_by_deadline");
        server.stop();
    }
    // (5) Round-4 strict-framing controls: a bare LF inside the header block
    // (no CR) and an embedded NUL/CR in a header VALUE must both be rejected,
    // not silently split or smuggled into the status line.
    {
        TestServer server;
        server.start([](const std::string &, int) {
            // Complete framed 200 with a bare LF between fields: WITHOUT the
            // strict-CRLF guard both headers parse and the body is read, so
            // the assertion below can only pass when the guard rejects it.
            return std::string("HTTP/1.1 200 OK\r\nX-A: 1\nX-B: 2\r\nContent-Length: 2\r\n\r\n{}");
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(!result.transport_ok && result.error == "Malformed lifecycle response headers",
              "bare_lf_header_delimiter_rejected");
        server.stop();
    }
    {
        TestServer server;
        server.start([](const std::string &, int) {
            // Explicit length: the one-argument ctor would truncate at the
            // NUL and never send the terminating CRLFCRLF, so the old control
            // failed on the deadline instead of the guard.
            return std::string("HTTP/1.1 200 OK\r\nX-Evil: /land\0evil\r\nContent-Length: 2\r\n\r\n{}", 60);
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(!result.transport_ok && result.error == "Malformed lifecycle response headers",
              "nul_in_header_value_rejected");
        server.stop();
    }
    {
        TestServer server;
        // Line-0 bare-LF smuggling: without the strict status-text guard the
        // parser accepts 200, swallows 'X-Smuggle' into line 0, honors
        // Content-Length and marks the socket reusable. With the guard the
        // bare LF inside the status line is rejected outright.
        server.start([](const std::string &, int) {
            return std::string("HTTP/1.1 200 OK\nX-Smuggle: 1\r\nContent-Length: 2\r\n\r\n{}");
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto smuggle = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(!smuggle.transport_ok && smuggle.error == "Malformed lifecycle response status line",
              "line0_bare_lf_smuggle_rejected");
        server.stop();
    }
    {
        TestServer server;
        // A bare CR smuggled between the status code and the first CRLF: the
        // old loose parser swallowed it into the status line; strict CRLF
        // splitting leaves it inside the status text and the code token then
        // carries the CR junk -> malformed.
        server.start([](const std::string &, int) {
            return std::string("HTTP/1.1 200\rOK\r\nContent-Length: 2\r\n\r\n{}");
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(!result.transport_ok, "bare_cr_status_smuggle_rejected");
        server.stop();
    }
    // (6) Round-5 MEDIUM control: a provisional 103 block terminated by a
    // bare \n\n must be rejected by the strict provisional-header parse, not
    // skipped past into the final 200 OK (the desync/smuggling class). The
    // block carries a bare LF between its header fields, which
    // parse_lifecycle_headers must reject even though the status line itself
    // is well formed.
    {
        TestServer server;
        server.start([](const std::string &, int) {
            return std::string("HTTP/1.1 103 Early Hints\r\nLink: </a.css>\n\n"
                               "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
        check(!result.transport_ok && result.error == "Malformed lifecycle response headers",
              "provisional_bare_lf_block_rejected");
        server.stop();
    }
    // (4) 301/308 follow with verbatim targets: 301 flips POST->GET, 308
    // preserves the method; neither re-appends the caller's path.
    {
        std::mutex mutex;
        std::vector<std::string> methods;
        std::vector<std::string> targets;
        TestServer server;
        auto port = server.start([&](const std::string &block, int) {
            std::lock_guard<std::mutex> lock(mutex);
            methods.push_back(target_method(block));
            targets.push_back(target_path(block));
            if (methods.size() == 1) return redirect_response(301, "/land301");
            return ok_response(false);
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
        check(result.transport_ok && result.status == 200, "redirect_301_followed");
        check(methods.size() == 2 && methods[0] == "POST" && methods[1] == "GET", "redirect_301_flips_to_get");
        check(targets.size() == 2 && targets[1] == "/land301", "redirect_301_target_verbatim");
        server.stop();
    }
    {
        std::mutex mutex;
        std::vector<std::string> methods;
        std::vector<std::string> targets;
        TestServer server;
        auto port = server.start([&](const std::string &block, int) {
            std::lock_guard<std::mutex> lock(mutex);
            methods.push_back(target_method(block));
            targets.push_back(target_path(block));
            if (methods.size() == 1) return redirect_response(308, "/land308");
            return ok_response(false);
        });
        ezlocalai::WorkerLifecycleHttp channel;
        const auto result = channel.post(url_for(port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
        check(result.transport_ok && result.status == 200, "redirect_308_followed");
        check(methods.size() == 2 && methods[0] == "POST" && methods[1] == "POST", "redirect_308_preserves_method");
        check(targets.size() == 2 && targets[1] == "/land308", "redirect_308_target_verbatim");
        server.stop();
    }
}

// Round-2 review (F3): the redirect tests must assert the REQUEST TARGET,
// not just the method — the path re-append bug shipped POST /land/v1/router/
// register and every method-only check passed right through it.
void test_redirect_307_same_origin() {
    std::mutex mutex;
    std::vector<std::string> methods;
    std::vector<std::string> targets;
    TestServer server;
    auto port = server.start([&](const std::string &block, int) {
        const auto line = block.substr(0, block.find("\r\n"));
        std::lock_guard<std::mutex> lock(mutex);
        methods.push_back(line.substr(0, line.find(' ')));
        targets.push_back(target_of(block));
        if (methods.size() == 1) return redirect_response(307, "/land");
        return ok_response(false);
    });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto result = channel.post(url_for(port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
    check(result.transport_ok && result.status == 200, "redirect_307_followed");
    check(methods.size() == 2 && methods[0] == "POST" && methods[1] == "POST", "redirect_307_replays_post");
    // The followed hop targets the Location verbatim — the caller's path is
    // NOT re-appended onto it.
    check(targets.size() == 2 && targets[0] == "/v1/router/register" && targets[1] == "/land",
          "redirect_307_target_not_double_appended");
    server.stop();
}

void test_redirect_303_get() {
    std::mutex mutex;
    std::vector<std::string> methods;
    std::vector<std::string> targets;
    TestServer server;
    auto port = server.start([&](const std::string &block, int) {
        const auto line = block.substr(0, block.find("\r\n"));
        std::lock_guard<std::mutex> lock(mutex);
        methods.push_back(line.substr(0, line.find(' ')));
        targets.push_back(target_of(block));
        if (methods.size() == 1) return redirect_response(303, "/land");
        return ok_response(false);
    });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto result = channel.post(url_for(port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
    check(result.transport_ok && result.status == 200, "redirect_303_followed");
    check(methods.size() == 2 && methods[0] == "POST" && methods[1] == "GET", "redirect_303_flips_to_get");
    check(targets.size() == 2 && targets[1] == "/land", "redirect_303_target_verbatim");
    server.stop();
}

void test_redirect_loop_capped() {
    std::atomic<int> requests{0};
    TestServer server;
    auto port = server.start([&](const std::string &, int) {
        ++requests;
        return redirect_response(307, "/loop");
    });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto result = channel.post(url_for(port), "/v1/router/register", "", "application/json", "{}", "test-agent", 5);
    check(!result.transport_ok, "redirect_loop_fails");
    check(requests.load() == 10, "redirect_loop_cap_matches_reference");
    server.stop();
}

// ---------------------------------------------------------------------------
// F10/F1 negative controls: malformed Content-Length, obs-fold continuation,
// unsupported response version, and header-injection fields must be rejected,
// not absorbed.
// ---------------------------------------------------------------------------
void test_malformed_framing_rejections() {
    TestServer bad_length;
    bad_length.start([](const std::string &, int) {
        return std::string("HTTP/1.1 200 OK\r\nContent-Length: twelve\r\nConnection: keep-alive\r\n\r\n{}");
    });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto length_result = channel.post(url_for(bad_length.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
    check(!length_result.transport_ok, "malformed_content_length_rejected");
    bad_length.stop();

    TestServer obs_fold;
    obs_fold.start([](const std::string &, int) {
        return std::string("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\tobs: folded\r\nConnection: keep-alive\r\n\r\n{}");
    });
    const auto fold_result = channel.post(url_for(obs_fold.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
    check(!fold_result.transport_ok, "obs_fold_header_rejected");
    obs_fold.stop();

    TestServer junk_version;
    junk_version.start([](const std::string &, int) {
        return std::string("HTTP/0.9 200 OK\r\nContent-Length: 2\r\n\r\n{}");
    });
    const auto version_result = channel.post(url_for(junk_version.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 3);
    check(!version_result.transport_ok, "unsupported_version_rejected");
    junk_version.stop();

    // A router key smuggled with CR LF must be rejected before any socket
    // write (header-injection guard on the reused connection). No connect is
    // attempted, so any port works.
    const auto injection_result = channel.post(url_for(1), "/v1/router/register", "Bearer k\r\nX-Evil: 1", "application/json", "{}", "test-agent", 1);
    check(!injection_result.transport_ok && injection_result.error.find("illegal control") != std::string::npos,
          "header_injection_field_rejected");
}

// ---------------------------------------------------------------------------
// Round-2 review (F5/HIGH cluster) controls: framing ambiguities that the
// r5 head absorbed must now be REJECTED — TE+CL conflict, non-chunked or
// multi-coding Transfer-Encoding, empty Content-Length, and a 101 that is
// not a skippable provisional response.
// ---------------------------------------------------------------------------
void test_round2_framing_rejections() {
    struct Case { const char *name; std::string response; };
    const std::vector<Case> cases = {
        {"te_cl_conflict_rejected",
         "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n5\r\nhello\r\n0\r\n\r\n"},
        {"te_gzip_first_rejected",
         "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n"},
        {"te_lookalike_rejected",
         "HTTP/1.1 200 OK\r\nTransfer-Encoding: xchunked\r\n\r\nzz"},
        {"empty_content_length_rejected",
         "HTTP/1.1 200 OK\r\nContent-Length:\r\n\r\n{}"},
        {"switching_protocols_not_skipped",
         "HTTP/1.1 101 Switching\r\n\r\n"},
    };
    ezlocalai::WorkerLifecycleHttp channel;
    for (const auto &tc : cases) {
        TestServer server;
        const std::string response = tc.response;
        server.start([&](const std::string &, int) { return response; });
        const auto result = channel.post(url_for(server.port), "/v1/router/register", "", "application/json", "{}", "test-agent", 2);
        check(!result.transport_ok, tc.name);
        server.stop();
    }
}

// Round-2 review (F3/F15/F16 controls): malformed userinfo must fail cleanly
// (never an uncaught std::invalid_argument), a space or embedded NUL in a
// request field must be rejected before any socket write, and an infinite
// timeout must not throw inside the deadline primitive.
void test_round2_input_rejections() {
    ezlocalai::WorkerLifecycleHttp channel;
    // Username carrying a percent-encoded colon: HttpUrl::credentials()
    // throws std::invalid_argument; the channel must convert that into a
    // failed result instead of propagating the exception out of post().
    const auto userinfo = channel.post("http://us%3Aer@127.0.0.1:1/v1/router/register", "", "",
                                       "application/json", "{}", "test-agent", 2);
    check(!userinfo.transport_ok, "userinfo_colon_rejected_not_thrown");
    // Space in the path would split the request line on a reused connection.
    const auto spaced = channel.post(url_for(1), "/v1/router register", "Bearer k", "application/json", "{}", "test-agent", 2);
    check(!spaced.transport_ok && spaced.error.find("illegal control") != std::string::npos,
          "path_space_rejected_before_write");
    // Embedded NUL: find_first_of with a C string stops at the terminator and
    // misses it; std::string::find must catch it.
    const std::string nul_path = std::string("/v1/router\0/register", 18);
    const auto nul = channel.post(url_for(1), nul_path, "Bearer k", "application/json", "{}", "test-agent", 2);
    check(!nul.transport_ok && nul.error.find("illegal control") != std::string::npos,
          "path_nul_rejected_before_write");
    // +inf total: the deadline contract rejects infinite totals; post() must
    // report a failure rather than throwing std::invalid_argument.
    const auto infinite = channel.post(url_for(1), "/v1/router/register", "Bearer k", "application/json", "{}",
                                       "test-agent", std::numeric_limits<double>::infinity());
    check(!infinite.transport_ok, "infinite_timeout_rejected_not_thrown");
}

// ---------------------------------------------------------------------------
// F2/F5 negative control: TLS teardown of a pooled connection whose peer
// vanished (RST). Under SIGPIPE=SIG_DFL (set in main) an unguarded
// SSL_shutdown write on a reset socket kills the whole test process — the
// death IS the failing control; survival to the next line is the pass.
// ---------------------------------------------------------------------------
void test_tls_rst_teardown(const TlsMaterial &material) {
    struct TlsHoldRstServer {
        int listener = -1, port = 0;
        SSL_CTX *ctx = nullptr;
        std::thread thread;
        std::atomic<bool> hold{true};
        void start(const TlsMaterial &material) {
            listener = socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            a.sin_port = 0;
            bind(listener, reinterpret_cast<sockaddr *>(&a), sizeof(a));
            socklen_t length = sizeof(a);
            getsockname(listener, reinterpret_cast<sockaddr *>(&a), &length);
            port = ntohs(a.sin_port);
            listen(listener, 1);
            ctx = material.server_context();
            thread = std::thread([this]() {
                const int fd = accept(listener, nullptr, nullptr);
                if (fd < 0) return;
                SSL *ssl = SSL_new(ctx);
                SSL_set_fd(ssl, fd);
                if (SSL_accept(ssl) <= 0) { SSL_free(ssl); close(fd); return; }
                char buf[4096];
                SSL_read(ssl, buf, sizeof(buf)); // consume the request
                // Answer 200 keep-alive so the client pools the socket, hold
                // it idle briefly, then kill it with a forced-RST close.
                const std::string response = ok_response(false);
                SSL_write(ssl, response.data(), static_cast<int>(response.size()));
                while (hold) std::this_thread::sleep_for(20ms);
                const linger dead{1, 0};
                setsockopt(fd, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char *>(&dead), sizeof(dead));
                SSL_free(ssl);
                close(fd);
            });
        }
        void reset_now() { hold = false; }
        void stop() {
            hold = false;
            if (thread.joinable()) thread.join();
            if (ctx) { SSL_CTX_free(ctx); ctx = nullptr; }
            if (listener >= 0) close(listener);
            listener = -1;
        }
    };
    setenv("SSL_CERT_FILE", material.cert_path.c_str(), 1);
    TlsHoldRstServer server;
    server.start(material);
    const std::string url = "https://127.0.0.1:" + std::to_string(server.port) + "/";
    ezlocalai::WorkerLifecycleHttp channel;
    const auto first = channel.post(url, "/v1/router/heartbeat", "Bearer key", "application/json", "{}", "test-agent", 5);
    check(first.transport_ok && first.status == 200, "tls_rst_pool_seeded");
    server.reset_now(); // RST the idle pooled socket right now.
    std::this_thread::sleep_for(100ms); // let the RST land in the kernel
    // No reuse POST in between: clear() destroys the pooled SSL object whose
    // fd is reset. Without the masked SSL_shutdown the process dies by
    // SIGPIPE here; reaching the next line IS the negative control passing.
    channel.clear();
    check(true, "tls_reset_teardown_survived_sigpipe_dfl");
    server.stop();
    unsetenv("SSL_CERT_FILE"); // do not leak the trust anchor into later runs
}

// ---------------------------------------------------------------------------
// F2 EFFECTIVE negative control (round-2 review): the discriminating
// teardown order is close_notify followed IMMEDIATELY by a forced-RST close.
// The client never reads the close_notify, so its kernel answers the peer's
// FIN with RST; the destructor's SSL_shutdown then writes into a socket that
// raises SIGPIPE. Measured on this host: the mask/restore-only destructor
// (no post-unmask drain) is killed by that pending SIGPIPE at the mask
// restore (probe exit 141), while mask + drain survives (probe exit 0).
// The pre-existing RST control used a DIFFERENT order (linger-RST with no
// close_notify), whose write fails with ECONNRESET and never raises SIGPIPE —
// which is exactly why it passed against unguarded code. Under SIGPIPE=SIG_DFL
// the undrained variant dies HERE by signal: the death is the failing control.
// ---------------------------------------------------------------------------
void test_tls_close_notify_rst_teardown(const TlsMaterial &material) {
    struct TlsHoldCloseNotifyRstServer {
        int listener = -1, port = 0;
        SSL_CTX *ctx = nullptr;
        std::thread thread;
        void start(const TlsMaterial &material) {
            listener = socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            a.sin_port = 0;
            bind(listener, reinterpret_cast<sockaddr *>(&a), sizeof(a));
            socklen_t length = sizeof(a);
            getsockname(listener, reinterpret_cast<sockaddr *>(&a), &length);
            port = ntohs(a.sin_port);
            listen(listener, 1);
            ctx = material.server_context();
            thread = std::thread([this]() {
                const int fd = accept(listener, nullptr, nullptr);
                if (fd < 0) return;
                SSL *ssl = SSL_new(ctx);
                SSL_set_fd(ssl, fd);
                if (SSL_accept(ssl) <= 0) { SSL_free(ssl); close(fd); return; }
                char buf[4096];
                SSL_read(ssl, buf, sizeof(buf)); // consume the request
                const std::string response = ok_response(false);
                SSL_write(ssl, response.data(), static_cast<int>(response.size()));
                // Hold briefly so the client consumes the answer and POOLS
                // the socket (an instant RST would discard unread receive-
                // queue bytes and fail the seed POST itself — a seeding
                // race, not the teardown order under test).
                std::this_thread::sleep_for(std::chrono::milliseconds(120));
                // Effective teardown order for this control: send
                // close_notify, HOLD 120ms so the client pools the socket,
                // then close with SO_LINGER{1,0} (RST). Measured on this
                // host (probe job): a mask/restore-only destructor dies at
                // the unmask with pending SIGPIPE (exit 141) in exactly
                // this order, while mask + post-shutdown drain survives.
                // The original linger-RST order without close_notify only
                // ever produced ECONNRESET — that is why the pre-existing
                // RST control passed against unguarded code.
                SSL_shutdown(ssl);
                const linger dead{1, 0};
                setsockopt(fd, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char *>(&dead), sizeof(dead));
                SSL_free(ssl);
                close(fd);
            });
        }
        void stop() {
            if (thread.joinable()) thread.join();
            if (ctx) { SSL_CTX_free(ctx); ctx = nullptr; }
            if (listener >= 0) close(listener);
            listener = -1;
        }
    };
    setenv("SSL_CERT_FILE", material.cert_path.c_str(), 1);
    TlsHoldCloseNotifyRstServer server;
    server.start(material);
    const std::string url = "https://127.0.0.1:" + std::to_string(server.port) + "/";
    ezlocalai::WorkerLifecycleHttp channel;
    const auto first = channel.post(url, "/v1/router/heartbeat", "Bearer key", "application/json", "{}", "test-agent", 5);
    check(first.transport_ok && first.status == 200, "tls_close_notify_pool_seeded");
    std::this_thread::sleep_for(150ms); // FIN + client RST land before teardown
    // Destroy the pooled SSL object: SSL_shutdown writes into the reset
    // socket. Without the destructor's pending-SIGPIPE drain this process
    // dies at the mask restore; surviving to this line IS the control.
    channel.clear();
    check(true, "tls_close_notify_rst_teardown_survived_sigpipe_dfl");
    server.stop();
    unsetenv("SSL_CERT_FILE");
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0); // unbuffered: crash points stay visible
    signal(SIGPIPE, SIG_DFL); // A guard failure must kill the test loudly.
    test_reuse_single_connection();
    test_poisoned_pool_recovers();
    test_server_close_never_reused();
    test_sigpipe_guard();
    test_split_header_delimiter();
    test_2xx_truncated_body_ok();
    test_redirect_307_same_origin();
    test_redirect_303_get();
    test_redirect_loop_capped();
    test_malformed_framing_rejections();
    test_round2_framing_rejections();
    test_round2_input_rejections();
    test_round3_framing_controls();
    test_chunked_framing_pure();
    test_chunked_reuse_single_connection();
    test_chunked_runaway_bounded();
    test_cancellation_deadline();
    test_single_owner_release();
    // TLS fixtures are generated in-memory (no on-disk key material).
    TlsMaterial material;
    if (!material.valid()) {
        std::printf("FAIL tls_material_generation\n");
        ++failures;
    } else {
        test_tls_reuse_and_idle_bound(material);
        test_tls_rst_teardown(material);
        test_tls_close_notify_rst_teardown(material);
    }
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
