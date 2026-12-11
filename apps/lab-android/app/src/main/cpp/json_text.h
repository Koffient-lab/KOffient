#pragma once

#include "json.h"
#include <string>

namespace lab {

// Tokens are byte fragments. Stop/max may leave a partial codepoint in a final answer. Preserve
// valid text and replace malformed UTF-8 once at the JSON boundary, using the backend's own parser
// library, so a strict Core parse cannot discard the partial answer and its metrics.
inline std::string escape_json_text(const std::string & text) {
    const auto quoted = common_json::make(text).dump_safe();
    return quoted.substr(1, quoted.size() - 2);
}

} // namespace lab
