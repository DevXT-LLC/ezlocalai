#include "ezlocalai/llm_video.hpp"
#include "ezlocalai/image_processing.hpp"
#include "ezlocalai/stt_input.hpp"
#include "ezlocalai/process.hpp"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace ezlocalai {
namespace {
std::string temporary(const char *suffix) {
    auto pattern = (std::filesystem::temp_directory_path() / (std::string("ezlocalai-video-XXXXXX") + suffix)).string();
    const auto fd = mkstemps(pattern.data(), std::char_traits<char>::length(suffix));
    if (fd < 0) throw std::runtime_error("Cannot create video temporary file");
    close(fd); return pattern;
}
struct Remove { std::string path; ~Remove() { std::error_code error; if (!path.empty()) std::filesystem::remove(path, error); } };
std::string encode(const std::string &bytes) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    for (size_t i = 0; i < bytes.size(); i += 3) {
        uint32_t n = static_cast<unsigned char>(bytes[i]) << 16;
        if (i + 1 < bytes.size()) n |= static_cast<unsigned char>(bytes[i + 1]) << 8;
        if (i + 2 < bytes.size()) n |= static_cast<unsigned char>(bytes[i + 2]);
        output += alphabet[n >> 18]; output += alphabet[(n >> 12) & 63];
        output += i + 1 < bytes.size() ? alphabet[(n >> 6) & 63] : '='; output += i + 2 < bytes.size() ? alphabet[n & 63] : '=';
    }
    return output;
}
std::string quote(const std::string &value) {
    std::string result = "\"";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') { result += '\\'; result += c; }
        else if (c < 32) { const char digits[] = "0123456789abcdef"; result += "\\u00"; result += digits[c >> 4]; result += digits[c & 15]; }
        else result += c;
    }
    return result + '"';
}
double rounded_timestamp(double value) {
    char output[512]; const auto result = std::to_chars(output, output + sizeof(output), value, std::chars_format::fixed, 2);
    if (result.ec != std::errc{}) throw std::runtime_error("Invalid video timestamp");
    return std::stod(std::string(output, result.ptr));
}
std::string extract_audio(const std::string &path) {
    Remove audio{temporary(".wav")}, errors{temporary(".log")};
    try {
        const auto result = run_process_to_files({"ffmpeg", "-i", path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-y", audio.path}, "/dev/null", errors.path, 120);
        if (result.status || result.timed_out || std::filesystem::file_size(audio.path) < 1000) return {};
        auto output = audio.path; audio.path.clear(); return output;
    } catch (...) { return {}; }
}
double rational_to_double(AVRational r) {
    return (r.num == 0 || r.den == 0) ? 0.0 : static_cast<double>(r.num) / static_cast<double>(r.den);
}
class VideoReader {
public:
    ~VideoReader() { close(); }
    bool open(const std::string &path) {
        close();
        if (avformat_open_input(&format_, path.c_str(), nullptr, nullptr) < 0) return false;
        if (avformat_find_stream_info(format_, nullptr) < 0) { close(); return false; }
        stream_index_ = av_find_best_stream(format_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (stream_index_ < 0) { close(); return false; }
        const AVStream *stream = format_->streams[stream_index_];
        const AVCodec *decoder = avcodec_find_decoder(stream->codecpar->codec_id);
        if (!decoder) { close(); return false; }
        codec_ = avcodec_alloc_context3(decoder);
        if (!codec_) { close(); return false; }
        if (avcodec_parameters_to_context(codec_, stream->codecpar) < 0) { close(); return false; }
        if (avcodec_open2(codec_, decoder, nullptr) < 0) { close(); return false; }
        frame_ = av_frame_alloc();
        packet_ = av_packet_alloc();
        if (!frame_ || !packet_) { close(); return false; }
        flushed_ = false;
        next_index_ = 0;
        return true;
    }
    double fps() const {
        if (!format_ || stream_index_ < 0) return 0.0;
        const AVStream *stream = format_->streams[stream_index_];
        constexpr double eps_zero = 0.000025;
        double rate = rational_to_double(stream->avg_frame_rate);
        if (rate < eps_zero) rate = rational_to_double(stream->r_frame_rate);
        if (rate < eps_zero && stream->time_base.num > 0 && stream->time_base.den > 0)
            rate = 1.0 / rational_to_double(stream->time_base);
        return rate;
    }
    int64_t total_frames() const {
        if (!format_ || stream_index_ < 0) return 0;
        const AVStream *stream = format_->streams[stream_index_];
        int64_t count = stream->nb_frames;
        if (count <= 0) {
            constexpr double eps_zero = 0.000025;
            double duration = format_->duration != AV_NOPTS_VALUE
                ? static_cast<double>(format_->duration) / static_cast<double>(AV_TIME_BASE)
                : 0.0;
            if (duration < eps_zero && stream->duration != AV_NOPTS_VALUE)
                duration = static_cast<double>(stream->duration) * rational_to_double(stream->time_base);
            const double rate = fps();
            if (rate > 0.0 && duration > 0.0)
                count = static_cast<int64_t>(std::floor(duration * rate + 0.5));
        }
        return count;
    }
    bool read_next_frame() {
        if (!format_ || !codec_ || !frame_ || !packet_) return false;
        for (;;) {
            const int received = avcodec_receive_frame(codec_, frame_);
            if (received == 0) {
                if (!has_first_pts_ && frame_->best_effort_timestamp != AV_NOPTS_VALUE) {
                    first_pts_ = frame_->best_effort_timestamp;
                    has_first_pts_ = true;
                }
                ++next_index_;
                return true;
            }
            if (received == AVERROR_EOF) return false;
            if (received != AVERROR(EAGAIN)) return false;
            if (flushed_) return false;
            for (;;) {
                const int read_rc = av_read_frame(format_, packet_);
                if (read_rc == AVERROR_EOF) {
                    avcodec_send_packet(codec_, nullptr);
                    flushed_ = true;
                    break;
                }
                if (read_rc < 0) return false;
                if (packet_->stream_index == stream_index_) {
                    const int sent = avcodec_send_packet(codec_, packet_);
                    av_packet_unref(packet_);
                    if (sent < 0 && sent != AVERROR(EAGAIN) && sent != AVERROR_INVALIDDATA) return false;
                    break;
                }
                av_packet_unref(packet_);
            }
        }
    }
    bool read_frame_at(int64_t target) {
        if (!format_ || !codec_ || target < 0) return false;
        const AVStream *stream = format_->streams[stream_index_];
        const double rate = fps();
        const double tb = rational_to_double(stream->time_base);
        const int64_t start_ts = stream->start_time != AV_NOPTS_VALUE ? stream->start_time : (has_first_pts_ ? first_pts_ : 0);
        if (target < next_index_ || target - next_index_ > 64) {
            int64_t seek_ts = start_ts;
            if (rate > 0.0 && tb > 0.0)
                seek_ts = start_ts + static_cast<int64_t>(std::llround(static_cast<double>(target) / (rate * tb)));
            if (av_seek_frame(format_, stream_index_, seek_ts, AVSEEK_FLAG_BACKWARD) >= 0) {
                avcodec_flush_buffers(codec_);
                flushed_ = false;
                next_index_ = 0;
                for (;;) {
                    if (!read_next_frame()) return false;
                    const int64_t pts = frame_->best_effort_timestamp;
                    if (pts != AV_NOPTS_VALUE && rate > 0.0 && tb > 0.0) {
                        const int64_t idx = static_cast<int64_t>(std::llround(static_cast<double>(pts - start_ts) * tb * rate));
                        next_index_ = idx + 1;
                        if (idx >= target) return true;
                    } else {
                        next_index_ = target + 1;
                        return true;
                    }
                }
            }
            if (av_seek_frame(format_, stream_index_, start_ts, AVSEEK_FLAG_BACKWARD) < 0) return false;
            avcodec_flush_buffers(codec_);
            flushed_ = false;
            next_index_ = 0;
        }
        while (next_index_ <= target) {
            if (!read_next_frame()) return false;
        }
        return true;
    }
    RgbImage current_frame_rgb() {
        if (!frame_ || frame_->width <= 0 || frame_->height <= 0)
            throw std::runtime_error("Empty decoded video frame");
        const int width = frame_->width;
        const int height = frame_->height;
        sws_ = sws_getCachedContext(
            sws_, width, height, static_cast<AVPixelFormat>(frame_->format),
            width, height, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr, nullptr, nullptr);
        if (!sws_) throw std::runtime_error("Cannot create video pixel format converter");
        RgbImage image{width, height, std::vector<uint8_t>(static_cast<size_t>(width) * height * 3)};
        uint8_t *dst_data[4] = {image.pixels.data(), nullptr, nullptr, nullptr};
        int dst_linesize[4] = {width * 3, 0, 0, 0};
        sws_scale(sws_, frame_->data, frame_->linesize, 0, height, dst_data, dst_linesize);
        return image;
    }
private:
    void close() {
        sws_freeContext(sws_); sws_ = nullptr;
        av_packet_free(&packet_);
        av_frame_free(&frame_);
        avcodec_free_context(&codec_);
        avformat_close_input(&format_);
        stream_index_ = -1;
        flushed_ = false;
        next_index_ = 0;
        has_first_pts_ = false;
        first_pts_ = 0;
    }
    AVFormatContext *format_ = nullptr;
    AVCodecContext *codec_ = nullptr;
    AVFrame *frame_ = nullptr;
    AVPacket *packet_ = nullptr;
    SwsContext *sws_ = nullptr;
    int stream_index_ = -1;
    bool flushed_ = false;
    int64_t next_index_ = 0;
    bool has_first_pts_ = false;
    int64_t first_pts_ = 0;
};
std::vector<uint8_t> rgb_to_gray_resized(const RgbImage &rgb, int dst_w, int dst_h) {
    const int src_w = rgb.width, src_h = rgb.height;
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return {};
    std::vector<uint8_t> gray(static_cast<size_t>(src_w) * src_h);
    const uint8_t *src = rgb.pixels.data();
    for (size_t i = 0; i < gray.size(); ++i) {
        const int r = src[i * 3], g = src[i * 3 + 1], b = src[i * 3 + 2];
        gray[i] = static_cast<uint8_t>((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14);
    }
    std::vector<uint8_t> resized(static_cast<size_t>(dst_w) * dst_h);
    const double scale_x = static_cast<double>(src_w) / dst_w;
    const double scale_y = static_cast<double>(src_h) / dst_h;
    for (int y = 0; y < dst_h; ++y) {
        const double fy = (y + 0.5) * scale_y - 0.5;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, src_h - 1);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const double wy = std::clamp(fy - y0, 0.0, 1.0);
        const uint8_t *row0 = gray.data() + static_cast<size_t>(y0) * src_w;
        const uint8_t *row1 = gray.data() + static_cast<size_t>(y1) * src_w;
        uint8_t *dst_row = resized.data() + static_cast<size_t>(y) * dst_w;
        for (int x = 0; x < dst_w; ++x) {
            const double fx = (x + 0.5) * scale_x - 0.5;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, src_w - 1);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const double wx = std::clamp(fx - x0, 0.0, 1.0);
            const double top = row0[x0] * (1.0 - wx) + row0[x1] * wx;
            const double bottom = row1[x0] * (1.0 - wx) + row1[x1] * wx;
            const long value = std::lround(top * (1.0 - wy) + bottom * wy);
            dst_row[x] = static_cast<uint8_t>(std::clamp<long>(value, 0, 255));
        }
    }
    return resized;
}
double mean_abs_diff(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    if (a.empty() || a.size() != b.size()) return 0.0;
    uint64_t sum = 0;
    for (size_t i = 0; i < a.size(); ++i) sum += static_cast<uint64_t>(std::abs(int(a[i]) - int(b[i])));
    return static_cast<double>(sum) / static_cast<double>(a.size());
}
}
std::vector<std::pair<int64_t, double>> llm_video_frame_plan(double video_fps, int64_t total_frames,
    int64_t max_frames, const std::vector<double> &scenes, bool scene_detect) {
    if (!total_frames || video_fps <= 0) return {};
    const auto duration = total_frames / video_fps;
    std::set<double> timestamps;
    if (scene_detect && duration > 2.0) {
        auto selected = scenes;
        const auto budget = max_frames / 2 - (max_frames < 0 && max_frames % 2 != 0);
        if (static_cast<int64_t>(selected.size()) > budget) {
            if (!budget) throw std::runtime_error("division by zero");
            const auto step = static_cast<double>(selected.size()) / budget;
            selected.clear();
            for (int64_t i = 0; i < budget; ++i) selected.push_back(scenes.at(static_cast<size_t>(i * step)));
        }
        for (double timestamp : selected) if (timestamp >= 0 && timestamp <= duration) timestamps.insert(rounded_timestamp(timestamp));
    }
    const auto remaining = max_frames - static_cast<int64_t>(timestamps.size());
    const auto step = duration <= 0 ? 1 : duration / remaining;
    for (int64_t i = 0; i < remaining; ++i) {
        const auto timestamp = rounded_timestamp(i * step);
        if (timestamp <= duration) timestamps.insert(timestamp);
    }
    std::vector<double> selected(timestamps.begin(), timestamps.end());
    const auto end = max_frames < 0 ? std::max<int64_t>(0, static_cast<int64_t>(selected.size()) + max_frames) : std::min<int64_t>(selected.size(), max_frames);
    selected.resize(end);
    std::map<int64_t, double> frames;
    for (double timestamp : selected) {
        const auto position = timestamp * video_fps;
        if (!std::isfinite(position) || position > static_cast<double>(INT64_MAX)) throw std::runtime_error("Invalid video frame position");
        frames.emplace(std::min<int64_t>(static_cast<int64_t>(position), total_frames - 1), timestamp);
    }
    return {frames.begin(), frames.end()};
}
std::vector<double> llm_video_scenes(const std::string &path, double threshold) {
    VideoReader reader;
    if (!reader.open(path)) return {};
    const auto fps = reader.fps();
    if (fps <= 0) return {};
    std::vector<double> scenes{0}; std::vector<uint8_t> previous; int64_t index = 0;
    const auto interval = std::max<int64_t>(1, static_cast<int64_t>(fps * 0.5));
    while (reader.read_next_frame()) {
        if (index % interval == 0) {
            auto gray = rgb_to_gray_resized(reader.current_frame_rgb(), 160, 90);
            if (!previous.empty() && mean_abs_diff(previous, gray) > threshold) scenes.push_back(index / fps);
            previous = std::move(gray);
        }
        ++index;
    }
    return scenes;
}
LlmInputVideo extract_llm_video(const std::string &source, double fps, int64_t max_frames,
    const std::function<std::string(const std::string &)> &download, bool scene_detect) {
    (void)fps; // The source parses VIDEO_FPS but uses the decoded rate for sampling.
    LlmInputVideo result; Remove video;
    try {
        std::string bytes;
        if (source.rfind("data:", 0) == 0) {
            const auto comma = source.find(','); if (comma == std::string::npos) return result;
            bytes = stt_audio_input(quote(source.substr(comma + 1)), "\"wav\"").bytes;
        } else if (source.rfind("http://", 0) == 0 || source.rfind("https://", 0) == 0) bytes = download(source);
        else return result;
        video.path = temporary(".mp4"); std::ofstream file(video.path, std::ios::binary); file.write(bytes.data(), bytes.size()); file.close();
        if (!file) return result;
    } catch (...) { return result; }
    try {
        result.audio_path = extract_audio(video.path);
        VideoReader reader; if (!reader.open(video.path)) return result;
        const auto video_fps = reader.fps();
        const auto total_frames = reader.total_frames();
        result.duration = video_fps > 0 ? total_frames / video_fps : 0;
        if (!total_frames || video_fps <= 0) return result;
        const auto scenes = scene_detect && result.duration > 2 ? llm_video_scenes(video.path) : std::vector<double>{};
        const auto plan = llm_video_frame_plan(video_fps, total_frames, max_frames, scenes, scene_detect);
        std::vector<std::string> frames;
        std::vector<double> timestamps;
        for (const auto &[number, timestamp] : plan) {
            if (!reader.read_frame_at(number)) continue;
            try {
                auto image = reader.current_frame_rgb();
                const auto maximum = std::max(image.width, image.height);
                if (maximum > 1024) { const auto scale = 1024.0 / maximum; image = resize_rgb_lanczos(image, int(image.width * scale), int(image.height * scale)); }
                frames.push_back("data:image/jpeg;base64," + encode(encode_rgb_jpeg(image, 85)));
                timestamps.push_back(timestamp);
            } catch (...) { /* The source skips a frame that cannot be converted. */ }
        }
        result.frames = std::move(frames); result.timestamps = std::move(timestamps);
    } catch (...) { /* Extraction errors return the accumulated metadata/audio. */ }
    return result;
}
}
