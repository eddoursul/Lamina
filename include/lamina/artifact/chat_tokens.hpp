// include/lamina/artifact/chat_tokens.hpp - Qwen's chat grammar's tokens as a model file's vocabulary names them
// (GgufFile::chat_tokens: read by their text): a turn's first and last token and the pictures' and videos' pads.
// -1 where the vocabulary has none.
#pragma once

#include <cstdint>

namespace lamina {

struct ChatTokens {
    int64_t im_start = -1, im_end = -1;       ///< <|im_start|>, <|im_end|>: a turn's first and last token
    int64_t image_pad = -1, video_pad = -1;   ///< <|image_pad|>, <|video_pad|>: a picture's and a video's cells
    bool media_pad(int64_t t) const { return t >= 0 && (t == image_pad || t == video_pad); }
};

}   // namespace lamina
