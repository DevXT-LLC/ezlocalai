#ifndef EZLOCALAI_HTTP_CHUNKED_FRAMING_HPP
#define EZLOCALAI_HTTP_CHUNKED_FRAMING_HPP

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>

namespace ezlocalai {

enum class ChunkedDecodeResult {
    Complete,
    Incomplete,
    Malformed,
};

// Shared chunked transfer-coding primitives. Moved verbatim out of
// native_server.cpp so the worker's request path and the lifecycle
// connection-reuse channel frame chunked bodies with one implementation.
bool parse_http_chunk_size(const std::string &line, size_t *size_out);
ChunkedDecodeResult decode_http_chunked_body_state(const std::string &encoded, std::string *decoded_out);
bool decode_http_chunked_body(const std::string &encoded, std::string *decoded_out);

// Check framing while the receive buffer grows, without repeatedly copying or
// decoding all preceding payload bytes. Offsets survive buffer reallocations;
// the existing decoder still produces the body once the framing is complete.
class HttpChunkedFramingProbe {
public:
    ChunkedDecodeResult update(std::string_view encoded) {
        for (;;) {
            if (phase_ == Phase::Complete) return ChunkedDecodeResult::Complete;
            if (phase_ == Phase::Malformed) return ChunkedDecodeResult::Malformed;
            if (phase_ == Phase::Data) {
                if (position_ > encoded.size() || chunk_size_ > encoded.size() - position_) {
                    return ChunkedDecodeResult::Incomplete;
                }
                const auto end = position_ + chunk_size_;
                // Match the decoder's error timing: both terminator bytes must
                // arrive before either is checked, even if the first is wrong.
                if (encoded.size() - end < 2) return ChunkedDecodeResult::Incomplete;
                if (encoded.substr(end, 2) != "\r\n") {
                    phase_ = Phase::Malformed;
                    return ChunkedDecodeResult::Malformed;
                }
                position_ = end + 2;
                search_ = position_;
                phase_ = Phase::Size;
                continue;
            }

            const auto end = encoded.find("\r\n", search_);
            if (end == std::string_view::npos) {
                // Revisit a final CR when the following byte arrives.
                search_ = std::max(position_, encoded.empty() ? 0 : encoded.size() - 1);
                return ChunkedDecodeResult::Incomplete;
            }
            if (phase_ == Phase::Trailers) {
                // Round-5 review LOW: trailer lines are CRLF-delimited by
                // this scanner, but a bare CR/LF/NUL inside a trailer field
                // must be MALFORMED rather than silently skipped past.
                const std::string_view trailer_line = encoded.substr(position_, end - position_);
                if (trailer_line.find('\r') != std::string_view::npos
                    || trailer_line.find('\n') != std::string_view::npos
                    || trailer_line.find('\0') != std::string_view::npos) {
                    phase_ = Phase::Malformed;
                    return ChunkedDecodeResult::Malformed;
                }
                if (end == position_) {
                    // Step past the terminal CRLF before completing: without
                    // this, consumed() sits 2 bytes short of the encoded
                    // stream and every chunked response looks like it carries
                    // trailing garbage, killing keep-alive reuse for all of
                    // them (the pooled-socket trailing check compares sizes).
                    position_ = end + 2;
                    phase_ = Phase::Complete;
                    return ChunkedDecodeResult::Complete;
                }
                position_ = end + 2;
                search_ = position_;
                continue;
            }
            if (!parse_http_chunk_size(std::string(encoded.substr(position_, end - position_)), &chunk_size_)) {
                phase_ = Phase::Malformed;
                return ChunkedDecodeResult::Malformed;
            }
            position_ = end + 2;
            search_ = position_;
            phase_ = chunk_size_ == 0 ? Phase::Trailers : Phase::Data;
        }
    }

    // Bytes of the cumulative encoded view fully consumed by the framing
    // state machine (points past the terminal terminator when Complete).
    size_t consumed() const { return position_; }

private:
    enum class Phase { Size, Data, Trailers, Complete, Malformed };
    Phase phase_ = Phase::Size;
    size_t position_ = 0;
    size_t search_ = 0;
    size_t chunk_size_ = 0;
};

}

#endif
