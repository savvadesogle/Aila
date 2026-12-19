#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aila {

// Read-only 4 KiB block file: the "one block = 4 KiB, block id = offset /
// kBlockSize" layout borrowed from MFlashKV's IoLink ABI, re-implemented for a
// host CPU thread (Aila has no device-side NVMe initiator on Intel).
//
// Data reads are unbuffered by default (Windows FILE_FLAG_NO_BUFFERING |
// FILE_FLAG_OVERLAPPED, Linux O_DIRECT), so both the file offset and the
// destination buffer must be kBlockSize-aligned; BlockBuffer below provides
// such a buffer.
class BlockFile {
public:
    static constexpr uint32_t kBlockSize = 4096;
    static_assert(kBlockSize == 4096, "the block layout is defined as 4 KiB");

    struct BlockRef {
        uint32_t block_id = 0;
    };

    // `unbuffered = true` opens the file for direct I/O (no OS cache). Set it
    // to false to let the OS cache serve repeated reads; only then does
    // prefetch() have something to warm.
    explicit BlockFile(const std::string& path, bool unbuffered = true);
    ~BlockFile();

    BlockFile(const BlockFile&) = delete;
    BlockFile& operator=(const BlockFile&) = delete;

    const std::string& path() const noexcept { return path_; }
    size_t block_count() const noexcept { return block_count_; }
    uint64_t size_bytes() const noexcept { return static_cast<uint64_t>(block_count_) * kBlockSize; }
    bool unbuffered() const noexcept { return unbuffered_; }

    // Issue one read per block; block i lands at dst + i * kBlockSize.
    // Throws std::invalid_argument for an unaligned dst, a null pointer or an
    // out-of-range block. A batch must be finished before the next one starts.
    void submit_batch(const BlockRef* blocks, size_t count, uint8_t* dst);

    // Waits for the batch started by submit_batch(). Returns true when every
    // block was read, false when the batch was cancelled; a real I/O failure
    // throws std::runtime_error. Without an outstanding batch it returns true.
    bool finish_batch();

    // submit_batch + finish_batch in one call.
    bool read_blocks(const BlockRef* blocks, size_t count, uint8_t* dst);

    // Advisory readahead for a block range. An unbuffered handle bypasses the
    // OS cache by design, so there the hint is reduced to range validation and
    // nothing is issued.
    void prefetch(uint32_t block_id, size_t count);

    // Abort the outstanding batch (IExpertReader::cancel()); finish_batch()
    // then reports the cancellation instead of an I/O error.
    void cancel_pending();

private:
    struct Batch; // per-platform overlapped batch state, defined in the .cpp

    void validate_batch(const BlockRef* blocks, size_t count, const uint8_t* dst) const;

    std::string path_;
    size_t block_count_ = 0;
    bool unbuffered_ = true;
    void* handle_ = nullptr; // Windows HANDLE
    int fd_ = -1;            // POSIX descriptor
    Batch* batch_ = nullptr; // outstanding batch, consumed by finish_batch()
    bool aborted_ = false;
};

// kBlockSize-aligned staging buffer for BlockFile transfers.
class BlockBuffer {
public:
    explicit BlockBuffer(size_t bytes = 0);
    ~BlockBuffer();

    BlockBuffer(BlockBuffer&& other) noexcept;
    BlockBuffer& operator=(BlockBuffer&& other) noexcept;
    BlockBuffer(const BlockBuffer&) = delete;
    BlockBuffer& operator=(const BlockBuffer&) = delete;

    // Rounds `bytes` up to a whole number of blocks.
    void resize(size_t bytes);
    uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return bytes_; }
    bool empty() const noexcept { return bytes_ == 0; }

private:
    uint8_t* data_ = nullptr;
    size_t bytes_ = 0;
};

// Block image index (blocks.idx): a fixed-size binary table binding every
// (layer, expert) slot of an expert block image to its blocks. Written by
// tools/pack_expert_blocks.py and by tests; read by DirectBlockFileExpertReader.
struct ExpertBlockIndex {
    static constexpr uint32_t kAbsentBlock = 0xFFFFFFFFu;

    uint32_t block_size = 0;
    uint64_t slot_bytes = 0;
    uint32_t blocks_per_slot = 0;
    uint32_t num_layers = 0;
    uint32_t num_experts = 0;
    // layer * num_experts + expert -> first block of the slot / its block count.
    std::vector<uint32_t> first_block;
    std::vector<uint32_t> block_count;

    bool slot(int layer, int expert, uint32_t& first, uint32_t& count) const noexcept;
};

// Throws std::runtime_error with a path-specific message when the file is
// missing, truncated or carries an unknown format version.
ExpertBlockIndex load_expert_block_index(const std::string& index_path);
void write_expert_block_index(const std::string& index_path, const ExpertBlockIndex& index);

} // namespace aila
