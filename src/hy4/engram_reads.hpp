// src/hy4/engram_reads.hpp - Engram's rows (host only): the hash of a token's rows, and a prompt's rows read ahead.  A
// chunk's rows come a module at a time, each waited for just before the layer it joins, and the next chunk's are read
// while this one runs, into the places this one's modules have left.
#pragma once

#include "lamina/hy4/geometry.hpp"
#include "lamina/ngram/ple_reader.hpp"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace lamina::hy4 {

/// Whether token `t` has rows of its own (else its cells take the padding token's, and their mix is masked)
bool engram_valid(const Geometry& g, int32_t t);
/// The table rows of each Engram module for the token at `pos` of `seq` (llama.cpp's engram_hash): ids [modules]
/// [eng_heads()]
void engram_ids(const Geometry& g, const std::vector<int32_t>& seq, int64_t pos, uint32_t* ids);

class EngramReads {
public:
    /// Chunks of up to `rows` tokens.  `raw`: the caller's place for them, module e's at raw + e * module_bytes(g,
    /// rows)
    EngramReads(const Geometry& g, lamina::ngram::PleReader& reader, int rows, uint8_t* raw);
    /// Ends the reads under way first.
    ~EngramReads();
    EngramReads(const EngramReads&) = delete;
    EngramReads& operator=(const EngramReads&) = delete;

    static size_t module_bytes(const Geometry& g, int rows);

    /// The modules [lo, hi) alone from the next chunk on (at first all), module lo's rows at `raw`: a stage of a prompt
    /// reads its layers'.  A chunk named or started before is given up.
    void modules(int lo, int hi);

    /// The chunk of the T tokens that end `seq`, at position p0 of the text (`seq` may leave out all of it that the
    /// hash does not read): its reads begin, or have since follow() named it.  The chunk before must have had done()
    /// for every module.
    void start(const std::vector<int32_t>& seq, int T, int64_t p0);
    /// The chunk that comes next, T tokens after the started one.  A chunk other than it may still be started.
    void follow(const int32_t* toks, int T);
    /// Module e's rows of the started chunk, [T][eng_heads()][eng_dim] bytes, once they are read; null after a read
    /// error (`err`)
    const uint8_t* rows(int e, std::string& err);
    /// Module e's rows are no longer needed once `idle` (called on another thread, may block) returns: the next chunk's
    /// take their place
    void done(int e, std::function<void()> idle);

private:
    struct Chunk {
        std::vector<int32_t> toks;   // the tokens the hash reads: up to ngram - 1 before the chunk, then its own
        int before = 0;              // of them before it
        int64_t p0 = 0;
        std::vector<lamina::ngram::PleReader::Ticket> tickets;   // the modules' issued so far, from the first read
        size_t collected = 0;
        bool dropped = false, ended = false;   // (ended: no ticket comes any more)

        int rows() const { return (int) toks.size() - before; }
    };
    std::shared_ptr<Chunk> chunk_of(const std::vector<int32_t>& seq, int T, int64_t p0) const;
    void drop(std::shared_ptr<Chunk>& c);
    void issue_loop();
    void issue(Chunk& c, std::unique_lock<std::mutex>& lk);
    uint8_t* place(size_t e) const { return raw_ + (e - lo_) * module_bytes(g_, rows_); }

    const Geometry& g_;
    lamina::ngram::PleReader& reader_;
    const int rows_;
    uint8_t* const raw_;
    size_t lo_ = 0, hi_;          // the modules read
    std::vector<uint32_t> ids_;   // the issuing thread's
    std::mutex mu_;
    std::condition_variable cv_;
    std::shared_ptr<Chunk> now_, next_;   // the started chunk and the one after it
    std::vector<std::shared_ptr<Chunk>> to_issue_;
    std::vector<char> free_;                    // [module]: its place holds no chunk's rows
    std::vector<std::function<void()>> idle_;   // [module]: what to wait for before its place is used again
    bool quit_ = false;
    std::thread th_;
};

}   // namespace lamina::hy4
