// src/inkling2/inkling2_marks.cpp - the Inkling 2 path's checkpoint marks (inkling2_marks.hpp).
#include "inkling2_marks.hpp"

#include "lamina/core/prompt_marks.hpp"

namespace lamina::inkling2 {

std::vector<int64_t> checkpoint_marks(const MessageTokens& mt, std::vector<int32_t>& prev_prompt,
                                      const std::vector<int32_t>& ids, int64_t reuse, int64_t& optional) {
    // a role's token opens a message, <|end_message|> ends it (after the model's, a token that ends its sampling:
    // the role's token a cell later); its text after the role's token and two more
    lamina::core::ChatGrammar g;
    g.starts.assign(std::begin(mt.msg_start), std::end(mt.msg_start));
    g.ends = {mt.end_message};
    g.head = 3;
    return lamina::core::read_marks(g, prev_prompt, ids, reuse, optional);
}

}   // namespace lamina::inkling2
