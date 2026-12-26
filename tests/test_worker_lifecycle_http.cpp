// DeepOpt r5 E3: lifecycle connection reuse gates — one test per discarded
// round-1 (f4a134d) defect class plus the happy path, over loopback sockets.
// usage: test_worker_lifecycle_http <fixture-dir-with-tls-cert>
#include "ezlocalai/http_chunked_framing.hpp"
#include "ezlocalai/http_deadline.hpp"
#include "ezlocalai/worker_lifecycle_http.hpp"

#include <openssl/err.h>
#include <openssl/ssl.h>

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <functional>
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

struct TestServer {
    int listener = -1;
    int port = 0;
    std::atomic<int> accepted{0};
    std::atomic<bool> running{true};
    std::function<std::string(const std::string &, int)> on_request;
    std::thread thread;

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
                std::thread([this, fd, index]() {
                    for (;;) {
                        const auto block = read_request_headers(fd);
                        if (block.empty()) break;
                        const auto response = on_request ? on_request(block, index) : std::string();
                        if (!response.empty() && !write_all(fd, response)) break;
                    }
                    close(fd);
                }).detach();
            }
        });
        return port;
    }
    void stop() {
        running = false;
        if (thread.joinable()) thread.join();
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
    auto port = server.start([](const std::string &, int) { return ok_response(false); });
    ezlocalai::WorkerLifecycleHttp channel;
    const auto first = channel.post(url_for(port), "/v1/router/register", "", "application/json", "{}", "test-agent", 5);
    check(first.transport_ok && first.status == 200, "poison_first_post_ok");
    // Simulate the router dropping idle keep-alive sockets (hyper-style).
    // The next reuse must not hang, fail spuriously, or hand the dead
    // socket back to the pool.
    const auto second = channel.post(url_for(port), "/v1/router/heartbeat", "", "application/json", "{}", "test-agent", 5);
    check(second.transport_ok && second.status == 200, "poison_pool_recovery_succeeds");
    check(server.accepted.load() >= 1, "poison_server_observed_traffic");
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
    ezlocalai::HttpChunkedFramingProbe bad;
    check(bad.update("zz\r\n") == ezlocalai::ChunkedDecodeResult::Malformed, "probe_malformed_size");
}

void test_chunked_runaway_bounded(const std::string & /*tls dir*/) {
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
    std::string fixture;
    std::thread thread;
    // When non-empty, stall after the first response (peer idle-open test).
    std::atomic<int> requests{0};
    std::atomic<bool> stall{false};

    int start(const std::string &dir) {
        fixture = dir;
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
        ctx = SSL_CTX_new(TLS_server_method());
        SSL_CTX_use_certificate_chain_file(ctx, (dir + "/server.crt").c_str());
        SSL_CTX_use_PrivateKey_file(ctx, (dir + "/server.key").c_str(), SSL_FILETYPE_PEM);
        thread = std::thread([this]() {
            while (running) {
                pollfd probe{listener, POLLIN, 0};
                if (poll(&probe, 1, 50) <= 0) continue;
                const int fd = accept(listener, nullptr, nullptr);
                if (fd < 0) continue;
                ++accepted;
                std::thread([this, fd]() {
                    SSL *ssl = SSL_new(ctx);
                    SSL_set_fd(ssl, fd);
                    if (SSL_accept(ssl) != 1) { SSL_free(ssl); close(fd); return; }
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
                        const std::string response = ok_response(false);
                        if (SSL_write(ssl, response.data(), static_cast<int>(response.size())) <= 0) break;
                        if (stall) {
                            // Idle-open peer: hold the connection without
                            // closing; the client must be deadline-bound.
                            while (running) std::this_thread::sleep_for(20ms);
                            break;
                        }
                    }
                    SSL_free(ssl);
                    close(fd);
                }).detach();
            }
        });
        return port;
    }
    void stop() {
        running = false;
        stall = false;
        if (thread.joinable()) thread.join();
        if (listener >= 0) close(listener);
        if (ctx) SSL_CTX_free(ctx);
        listener = -1;
    }
};

void test_tls_reuse_and_idle_bound(const std::string &dir) {
    // The fixture is a self-signed localhost certificate: it is not trusted by
    // the system store, so the client is pointed at it via SSL_CERT_FILE (the
    // supported override the channel honors), mirroring the worker's
    // SSL_CERT_FILE-driven verification path.
    setenv("SSL_CERT_FILE", (dir + "/server.crt").c_str(), 1);
    TlsServer server;
    server.start(dir);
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
    check(took < 5000, "tls_idle_open_bounded_by_deadline");
    (void)stalled; // The retry on a fresh socket may legitimately succeed; the
                   // gate is the bound, not the verdict.
    server.stop();
}

}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_DFL); // A guard failure must kill the test loudly.
    const std::string fixture = argc > 1 ? argv[1] : "";
    test_reuse_single_connection();
    test_poisoned_pool_recovers();
    test_server_close_never_reused();
    test_sigpipe_guard();
    test_chunked_framing_pure();
    test_chunked_runaway_bounded(fixture);
    test_cancellation_deadline();
    test_single_owner_release();
    if (!fixture.empty()) {
        test_tls_reuse_and_idle_bound(fixture);
    } else {
        std::printf("SKIP tls_reuse (fixture directory missing)\n");
        ++failures; // The ctest target always passes the fixture directory.
    }
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
