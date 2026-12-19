#include "ezlocalai/process.hpp"
#include "fixture_ports.hpp"
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using Json = nlohmann::json;
void check(bool ok, const std::string &message) { if (!ok) throw std::runtime_error(message); }
std::string read_tail(const fs::path &path, size_t max_bytes = 4096) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::string content{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (content.size() > max_bytes) content = "...[truncated]\n" + content.substr(content.size() - max_bytes);
    return content;
}
std::string describe_wait_status(int status) {
    if (WIFEXITED(status)) return "exit=" + std::to_string(WEXITSTATUS(status));
    if (WIFSIGNALED(status)) return "signal=" + std::to_string(WTERMSIG(status));
    return "status=" + std::to_string(status);
}
struct Child {
    pid_t pid = -1;
    ~Child() {
        if (pid <= 0) return;
        kill(pid, SIGTERM);
        int status;
        for (int i = 0; i < 150; ++i) {
            if (waitpid(pid, &status, WNOHANG) == pid) { pid = -1; return; }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
        pid = -1;
    }
};
int main(int argc, char **argv) {
    const auto original = fs::current_path();
    fs::path directory;
    try {
        check(argc == 2, "worker executable required");
        const auto binary = fs::absolute(argv[1]);
        const auto library_path = std::getenv("LD_LIBRARY_PATH") ? std::getenv("LD_LIBRARY_PATH") : "";
        const std::string libraries(library_path);
        const int port = fixture_ports();
        std::string pattern = "/tmp/ezlocalai-dotenv-startup-XXXXXX";
        const auto created = mkdtemp(pattern.data());
        check(created != nullptr, "temporary directory");
        directory = created;
        fs::current_path(directory);
        clearenv();
        setenv("PATH", "/usr/bin:/bin", 1);
        setenv("LD_LIBRARY_PATH", libraries.c_str(), 1);
        setenv("TEST_PORT", std::to_string(port).c_str(), 1);
        setenv("SECRET_SUFFIX", "process", 1);
        {
            std::ofstream file(".env");
            file << "HOST=127.0.0.1\nPORT=${TEST_PORT}\n"
                "SECRET_SUFFIX=file\nEZLOCALAI_API_KEY='fixture-${SECRET_SUFFIX}'\n"
                "PRESET_MODEL=initial-model\nDEFAULT_MODEL=${PRESET_MODEL}\n"
                "PRESET_MODEL=final-model\nDEFAULT_MODEL=${PRESET_MODEL}\n"
                "EZLOCALAI_NATIVE_BACKEND=echo\nEZLOCALAI_PRELOAD_MODEL_ON_START=false\n"
                "EZLOCALAI_MODEL_STATUS_ON_START=false\nCUDA_VISIBLE_DEVICES=\nN_PARALLEL=1\n"
                "TTS_ENABLED=false\nSTT_ENABLED=false\nEMBEDDING_ENABLED=false\n"
                "IMAGE_ENABLED=false\nVIDEO_ENABLED=false\nMUSIC_ENABLED=false\nROUTER_URL=\n";
        }
        {
            Child worker;
            worker.pid = fork();
            check(worker.pid >= 0, "fork worker");
            if (!worker.pid) {
                const int fd = open("worker.log", O_WRONLY | O_CREAT | O_TRUNC, 0600);
                if (fd < 0) _exit(126);
                dup2(fd, 1); dup2(fd, 2); close(fd);
                execl(binary.c_str(), binary.c_str(), nullptr);
                _exit(127);
            }
            const auto url = "http://127.0.0.1:" + std::to_string(port);
            // dotenv_startup is the first CTest binary to exec ezlocalai-native,
            // which dynamically links ~4.1 GiB of CUDA/libtorch/cuBLAS/NCCL
            // shared libraries. On HDD-backed BuildKit storage under concurrent
            // build I/O, cold .init_array page faults can stall in disk wait
            // (folio_wait_bit_common) for >90s before main() runs. Allow 240s
            // wall-clock headroom while failing fast if the child exits.
            const auto started = std::chrono::steady_clock::now();
            const auto deadline = started + std::chrono::seconds(240);
            bool ready = false;
            while (std::chrono::steady_clock::now() < deadline) {
                int status = 0;
                const pid_t exited = waitpid(worker.pid, &status, WNOHANG);
                if (exited == worker.pid) {
                    worker.pid = -1;
                    check(false, "worker exited before binding interpolated port (" + describe_wait_status(status) + ")");
                }
                if (ezlocalai::run_process({"/usr/bin/curl", "-fsS", "--max-time", "2", url + "/health"}, true, true).status == 0) {
                    ready = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - started).count();
            if (!ready) {
                const auto proc_dir = fs::path("/proc") / std::to_string(worker.pid);
                const auto wchan = read_tail(proc_dir / "wchan", 256);
                const auto stat = read_tail(proc_dir / "stat", 256);
                std::string detail = "worker did not bind interpolated port within " + std::to_string(elapsed_ms) + "ms";
                if (!wchan.empty()) detail += " (wchan=" + wchan + ")";
                if (!stat.empty()) detail += " (stat=" + stat + ")";
                check(false, detail);
            }
            auto denied = ezlocalai::run_process({"/usr/bin/curl", "-sS", "--max-time", "30", "-o", "/dev/null", "-w", "%{http_code}", url + "/v1/models"}, true, true);
            check(denied.status == 0 && denied.output == "401",
                "dotenv API key not enforced (curl_status=" + std::to_string(denied.status) + ", http_code=" + denied.output + ")");
            auto result = ezlocalai::run_process({"/usr/bin/curl", "-fsS", "--max-time", "30", "-H", "Authorization: Bearer fixture-process", "-H", "Content-Type: application/json", "-d", R"({"messages":[{"role":"user","content":"ok"}]})", url + "/v1/chat/completions"}, true, true);
            check(result.status == 0, "interpolated API key was rejected (curl_status=" + std::to_string(result.status) + ")");
            check(Json::parse(result.output).at("model") == "final-model", "dotenv model profile/duplicate precedence not used");
        }
        { std::ofstream file(".env", std::ios::binary); file << "KEY=" << static_cast<char>(0xff) << "\n"; }
        auto invalid = ezlocalai::run_process_to_files({binary.string(), "--help"}, "invalid.log", "", 180, true);
        const std::string diagnostic = read_tail("invalid.log");
        check(!invalid.timed_out && invalid.status != 0 && diagnostic.find("Failed to load .env") != std::string::npos,
            "invalid UTF-8 did not stop startup (timed_out=" + std::to_string(invalid.timed_out) + ", status=" + std::to_string(invalid.status) + ")");
        setenv("PYTHON_DOTENV_DISABLED", "true", 1);
        auto disabled = ezlocalai::run_process_to_files({binary.string(), "--help"}, "disabled.log", "", 180, true);
        check(!disabled.timed_out && disabled.status == 0,
            "dotenv disable switch ignored at startup (timed_out=" + std::to_string(disabled.timed_out) + ", status=" + std::to_string(disabled.status) + ")");
        fs::current_path(original);
        fs::remove_all(directory);
        std::cout << "dotenv startup: port, model, auth, process precedence, invalid encoding and disable switch passed\n";
        return 0;
    } catch (const std::exception &error) {
        fs::current_path(original);
        std::cerr << error.what() << "\nArtifacts: " << directory << '\n';
        if (!directory.empty()) {
            for (const char *name : {"worker.log", "invalid.log", "disabled.log"}) {
                const auto content = read_tail(directory / name);
                if (!content.empty()) std::cerr << "--- " << name << " ---\n" << content << "\n";
            }
        }
        return 1;
    }
}
