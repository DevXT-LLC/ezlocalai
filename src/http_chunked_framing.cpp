#include "ezlocalai/http_chunked_framing.hpp"

#include <limits>

namespace ezlocalai {
namespace {
std::string trim_spaces(const std::string &value) {
    // Chunk-size lines are CRLF-delimited by their callers; a bare CR/LF
    // inside the line is malformed framing, not whitespace to absorb. Only
    // spaces and tabs are trimmed here — and since parse_http_chunk_size
    // validates every remaining byte against the hex/chunk-extension
    // grammar (digits, a-f, and the ';' extension boundary), a stray CR or
    // LF inside the size itself is rejected downstream rather than absorbed.
    const auto begin = value.find_first_not_of(" \t");
    if (begin == std::string::npos) {
        return "";
    }
    const auto end = value.find_last_not_of(" \t");
    return value.substr(begin, end - begin + 1);
}
}

// Implementation moved verbatim from native_server.cpp (DeepOpt r5 E3).
bool parse_http_chunk_size(const std::string &line, size_t *size_out) {
    if (!size_out) {
        return false;
    }
    // Round-5 review LOW (factual correction): the size line is CRLF-
    // delimited by its callers, but a bare CR/LF/NUL smuggled inside the
    // line (including after a ';') must be MALFORMED, not silently dropped
    // with the extension.
    if (line.find('\r') != std::string::npos || line.find('\n') != std::string::npos
        || line.find('\0') != std::string::npos) {
        return false;
    }
    std::string value = trim_spaces(line);
    const auto semi = value.find(';');
    if (semi != std::string::npos) {
        value = trim_spaces(value.substr(0, semi));
    }
    if (value.empty()) {
        return false;
    }
    size_t parsed = 0;
    for (char ch : value) {
        int digit = -1;
        if (ch >= '0' && ch <= '9') {
            digit = ch - '0';
        } else if (ch >= 'a' && ch <= 'f') {
            digit = 10 + (ch - 'a');
        } else if (ch >= 'A' && ch <= 'F') {
            digit = 10 + (ch - 'A');
        } else {
            return false;
        }
        if (parsed > (std::numeric_limits<size_t>::max() - static_cast<size_t>(digit)) / 16U) {
            return false;
        }
        parsed = parsed * 16U + static_cast<size_t>(digit);
    }
    *size_out = parsed;
    return true;
}

ChunkedDecodeResult decode_http_chunked_body_state(const std::string &encoded, std::string *decoded_out) {
    if (!decoded_out) {
        return ChunkedDecodeResult::Malformed;
    }
    std::string decoded;
    size_t pos = 0;
    while (true) {
        const auto line_end = encoded.find("\r\n", pos);
        if (line_end == std::string::npos) {
            return ChunkedDecodeResult::Incomplete;
        }
        size_t chunk_size = 0;
        if (!parse_http_chunk_size(encoded.substr(pos, line_end - pos), &chunk_size)) {
            return ChunkedDecodeResult::Malformed;
        }
        pos = line_end + 2;
        if (chunk_size == 0) {
            // The zero chunk begins the trailer section. The response is not
            // complete until its final empty line arrives, even with no trailers.
            for (;;) {
                const auto end = encoded.find("\r\n",pos);
                if (end == std::string::npos) return ChunkedDecodeResult::Incomplete;
                if (end == pos) { *decoded_out = decoded; return ChunkedDecodeResult::Complete; }
                pos = end+2;
            }
        }
        if (pos > encoded.size() || chunk_size > encoded.size() - pos) {
            return ChunkedDecodeResult::Incomplete;
        }
        decoded.append(encoded, pos, chunk_size);
        pos += chunk_size;
        if (pos + 2 > encoded.size()) {
            return ChunkedDecodeResult::Incomplete;
        }
        if (encoded.compare(pos, 2, "\r\n") != 0) {
            return ChunkedDecodeResult::Malformed;
        }
        pos += 2;
    }
}

bool decode_http_chunked_body(const std::string &encoded, std::string *decoded_out) {
    return decode_http_chunked_body_state(encoded, decoded_out) == ChunkedDecodeResult::Complete;
}
}
