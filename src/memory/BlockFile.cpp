#include "memory/BlockFile.hpp"
#include "profile/Profiling.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace aila {

namespace {

std::string io_error_text(const char* what, const std::string& path, long long code) {
    return std::string("BlockFile ") + what + " failed for '" + path + "' (error " +
           std::to_string(code) + ")";
}

// A single batch cannot describe more blocks than a 32-bit index can address;
// the cap only guards against an obviously bogus count.
constexpr size_t kMaxBatchBlocks = 1u << 20;

#ifndef _WIN32
// Reads `blocks` consecutive 4 KiB blocks from a 4 KiB-aligned offset into an
// aligned buffer as one contiguous request.
int pread_run(int fd, uint32_t first_block, size_t blocks, uint8_t* dst) {
    const off_t offset = static_cast<off_t>(static_cast<uint64_t>(first_block) * BlockFile::kBlockSize);
    const size_t total = blocks * BlockFile::kBlockSize;
    size_t done = 0;
    while (done < total) {
        const ssize_t n = ::pread(fd, dst + done, total - done, offset + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return errno != 0 ? errno : EIO;
        }
        if (n == 0) return EIO; // file shrank under us
        done += static_cast<size_t>(n);
    }
    return 0;
}
#endif

} // namespace

// ============================================================
// BlockBuffer
// ============================================================
BlockBuffer::BlockBuffer(size_t bytes) {
    if (bytes > 0) resize(bytes);
}

BlockBuffer::~BlockBuffer() {
#ifdef _WIN32
    if (data_) _aligned_free(data_);
#else
    if (data_) std::free(data_);
#endif
    data_ = nullptr;
    bytes_ = 0;
}

BlockBuffer::BlockBuffer(BlockBuffer&& other) noexcept : data_(other.data_), bytes_(other.bytes_) {
    other.data_ = nullptr;
    other.bytes_ = 0;
}

BlockBuffer& BlockBuffer::operator=(BlockBuffer&& other) noexcept {
    if (this == &other) return *this;
#ifdef _WIN32
    if (data_) _aligned_free(data_);
#else
    if (data_) std::free(data_);
#endif
    data_ = other.data_;
    bytes_ = other.bytes_;
    other.data_ = nullptr;
    other.bytes_ = 0;
    return *this;
}

void BlockBuffer::resize(size_t bytes) {
    const size_t rounded = ((bytes + BlockFile::kBlockSize - 1) / BlockFile::kBlockSize) *
                           BlockFile::kBlockSize;
    if (rounded == bytes_) return;
#ifdef _WIN32
    if (data_) _aligned_free(data_);
    data_ = nullptr;
    bytes_ = 0;
    if (rounded == 0) return;
    data_ = static_cast<uint8_t*>(_aligned_malloc(rounded, BlockFile::kBlockSize));
    if (!data_) throw std::bad_alloc();
    bytes_ = rounded;
#else
    void* fresh = nullptr;
    if (rounded > 0 && posix_memalign(&fresh, BlockFile::kBlockSize, rounded) != 0) {
        throw std::bad_alloc();
    }
    if (data_) std::free(data_);
    data_ = static_cast<uint8_t*>(fresh);
    bytes_ = rounded;
#endif
}

// ============================================================
// BlockFile
// ============================================================
struct BlockFile::Batch {
#ifdef _WIN32
    std::vector<OVERLAPPED> ov;
    std::vector<HANDLE> events;
    std::vector<DWORD> lengths;
    std::vector<DWORD> transferred;
    size_t count = 0;
    DWORD first_error = 0;
#endif
};

namespace {

struct BlockRun {
    uint32_t first_block = 0;
    size_t dst_index = 0; // index of the run's first block in the request list
    size_t length = 0;    // consecutive blocks covered by this run
};

// Merges runs of consecutive block ids. The destination is laid out in request
// order, so a run of adjacent ids is also contiguous in memory and becomes one
// transfer instead of one read per 4 KiB block.
std::vector<BlockRun> build_runs(const BlockFile::BlockRef* blocks, size_t count) {
    constexpr size_t kMaxRunBlocks = (size_t{4} << 20) / BlockFile::kBlockSize; // 4 MiB per request
    std::vector<BlockRun> runs;
    runs.reserve(std::min<size_t>(count, 64));
    for (size_t i = 0; i < count;) {
        size_t length = 1;
        while (i + length < count && length < kMaxRunBlocks &&
               blocks[i + length].block_id ==
                   blocks[i].block_id + static_cast<uint32_t>(length)) {
            ++length;
        }
        runs.push_back(BlockRun{blocks[i].block_id, i, length});
        i += length;
    }
    return runs;
}

} // namespace

BlockFile::BlockFile(const std::string& path, bool unbuffered)
    : path_(path), unbuffered_(unbuffered) {
    if (path_.empty()) throw std::runtime_error("BlockFile: empty path");
#ifdef _WIN32
    const auto native = std::filesystem::u8path(path_);
    DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
    if (unbuffered_) flags |= FILE_FLAG_NO_BUFFERING;
    HANDLE h = CreateFileW(native.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, flags, NULL);
    if (h == INVALID_HANDLE_VALUE && unbuffered_) {
        // Some volumes reject unbuffered opens. Keep the file usable through the
        // OS cache and let the caller observe the mode through unbuffered().
        const DWORD first_error = GetLastError();
        h = CreateFileW(native.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            unbuffered_ = false;
            AILA_LOG_WARN("[BlockFile] unbuffered open failed (%lu) for '%s'; falling back to the OS cache",
                          static_cast<unsigned long>(first_error), path_.c_str());
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(io_error_text("open", path_, GetLastError()));
    }
    handle_ = h;
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(h, &size)) {
        const DWORD err = GetLastError();
        CloseHandle(h);
        handle_ = nullptr;
        throw std::runtime_error(io_error_text("size", path_, err));
    }
    block_count_ = static_cast<size_t>(size.QuadPart / kBlockSize);
#else
    fd_ = ::open(path_.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0 && unbuffered_) {
        const int first_error = errno;
        fd_ = ::open(path_.c_str(), O_RDONLY);
        if (fd_ >= 0) {
            unbuffered_ = false;
            AILA_LOG_WARN("[BlockFile] O_DIRECT open failed (%d) for '%s'; falling back to the OS cache",
                          first_error, path_.c_str());
        }
    }
    if (fd_ < 0) throw std::runtime_error(io_error_text("open", path_, errno));
    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
        const int err = errno;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error(io_error_text("size", path_, err));
    }
    block_count_ = static_cast<size_t>(st.st_size) / kBlockSize;
#endif
}

BlockFile::~BlockFile() {
    if (batch_ != nullptr) {
        // Drop the outstanding batch without waiting: closing the handle below
        // aborts whatever is still in flight.
        delete batch_;
        batch_ = nullptr;
    }
#ifdef _WIN32
    if (handle_ != nullptr) {
        CloseHandle(reinterpret_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

void BlockFile::validate_batch(const BlockRef* blocks, size_t count, const uint8_t* dst) const {
    if (count == 0) return;
    if (blocks == nullptr || dst == nullptr) {
        throw std::invalid_argument("BlockFile: null block list or destination");
    }
    if (count > kMaxBatchBlocks) {
        throw std::invalid_argument("BlockFile: batch of " + std::to_string(count) +
                                    " blocks is too large");
    }
    if ((reinterpret_cast<uintptr_t>(dst) % kBlockSize) != 0) {
        throw std::invalid_argument("BlockFile: destination must be " + std::to_string(kBlockSize) +
                                    "-byte aligned");
    }
    for (size_t i = 0; i < count; ++i) {
        if (blocks[i].block_id >= block_count_) {
            throw std::invalid_argument("BlockFile: block " + std::to_string(blocks[i].block_id) +
                                        " is past the end of '" + path_ + "' (" +
                                        std::to_string(block_count_) + " blocks)");
        }
    }
}

void BlockFile::submit_batch(const BlockRef* blocks, size_t count, uint8_t* dst) {
    if (batch_ != nullptr) {
        throw std::logic_error("BlockFile: finish_batch() must consume the previous batch");
    }
    validate_batch(blocks, count, dst);
    if (count == 0) return;
    aborted_ = false;
    const std::vector<BlockRun> runs = build_runs(blocks, count);
#ifdef _WIN32
    HANDLE h = reinterpret_cast<HANDLE>(handle_);
    auto* batch = new Batch();
    batch->ov.resize(runs.size());
    batch->events.resize(runs.size(), NULL);
    batch->lengths.resize(runs.size());
    batch->transferred.assign(runs.size(), 0);
    batch->count = runs.size();
    for (size_t r = 0; r < runs.size(); ++r) {
        batch->events[r] = CreateEventA(NULL, TRUE, FALSE, NULL);
        if (batch->events[r] == NULL && batch->first_error == 0) batch->first_error = GetLastError();
    }
    batch_ = batch;
    for (size_t r = 0; r < runs.size(); ++r) {
        auto& op = batch->ov[r];
        op = OVERLAPPED{};
        op.hEvent = batch->events[r];
        const uint64_t offset = static_cast<uint64_t>(runs[r].first_block) * kBlockSize;
        op.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
        op.OffsetHigh = static_cast<DWORD>((offset >> 32) & 0xFFFFFFFFull);
        const DWORD length = static_cast<DWORD>(runs[r].length) * kBlockSize;
        batch->lengths[r] = length;
        DWORD bytes_read = 0;
        if (!ReadFile(h, dst + runs[r].dst_index * kBlockSize, length, &bytes_read, &op)) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING && batch->first_error == 0) batch->first_error = err;
        }
    }
#else
    // POSIX has no asynchronous per-batch primitive on this handle path yet: the
    // runs are read in order, and cancellation is honoured between runs.
    for (const auto& run : runs) {
        if (aborted_) break;
        const int err = pread_run(fd_, run.first_block, run.length, dst + run.dst_index * kBlockSize);
        if (err != 0) throw std::runtime_error(io_error_text("read", path_, err));
    }
#endif
}

bool BlockFile::finish_batch() {
    if (batch_ == nullptr) return !aborted_;
#ifdef _WIN32
    Batch* batch = batch_;
    batch_ = nullptr;
    HANDLE h = reinterpret_cast<HANDLE>(handle_);
    DWORD error = batch->first_error;
    bool aborted = aborted_;
    for (size_t r = 0; r < batch->count; ++r) {
        if (batch->events[r] == NULL) continue;
        DWORD transferred = 0;
        if (!GetOverlappedResult(h, &batch->ov[r], &transferred, TRUE)) {
            const DWORD err = GetLastError();
            if (err == ERROR_OPERATION_ABORTED) {
                aborted = true;
            } else if (error == 0) {
                error = err;
            }
        } else if (transferred != batch->lengths[r] && error == 0) {
            error = ERROR_HANDLE_EOF;
        }
        CloseHandle(batch->events[r]);
    }
    delete batch;
    if (error != 0) throw std::runtime_error(io_error_text("read", path_, error));
    return !aborted;
#else
    Batch* batch = batch_;
    batch_ = nullptr;
    delete batch;
    return !aborted_;
#endif
}

bool BlockFile::read_blocks(const BlockRef* blocks, size_t count, uint8_t* dst) {
    submit_batch(blocks, count, dst);
    return finish_batch();
}

void BlockFile::prefetch(uint32_t block_id, size_t count) {
    if (count == 0) return;
    if (block_id >= block_count_ || count > block_count_ - block_id) {
        throw std::invalid_argument("BlockFile: prefetch range [" + std::to_string(block_id) + ", " +
                                    std::to_string(block_id + count) + ") is past the end of '" +
                                    path_ + "'");
    }
    if (unbuffered_) {
        // The handle bypasses the OS cache, so there is nothing a readahead hint
        // could warm; the range check above is the whole contract here.
        return;
    }
#ifndef _WIN32
    const off_t offset = static_cast<off_t>(static_cast<uint64_t>(block_id) * kBlockSize);
    const off_t bytes = static_cast<off_t>(static_cast<uint64_t>(count) * kBlockSize);
    (void)::posix_fadvise(fd_, offset, bytes, POSIX_FADV_WILLNEED);
#else
    // A buffered handle reads through the OS cache, so pulling the range through
    // a scratch buffer warms it for the next batch.
    constexpr size_t kChunkBlocks = 512; // 2 MiB
    BlockBuffer scratch(static_cast<size_t>(std::min<size_t>(count, kChunkBlocks)) * kBlockSize);
    std::vector<BlockRef> refs(std::min<size_t>(count, kChunkBlocks));
    for (size_t done = 0; done < count;) {
        const size_t n = std::min<size_t>(count - done, kChunkBlocks);
        refs.resize(n);
        for (size_t i = 0; i < n; ++i) refs[i].block_id = block_id + static_cast<uint32_t>(done + i);
        (void)read_blocks(refs.data(), n, scratch.data());
        done += n;
    }
#endif
}

void BlockFile::cancel_pending() {
    aborted_ = true;
#ifdef _WIN32
    if (batch_ != nullptr && handle_ != nullptr) {
        (void)CancelIoEx(reinterpret_cast<HANDLE>(handle_), NULL);
    }
#endif
}

// ============================================================
// Expert block index (blocks.idx)
// ============================================================
namespace {

constexpr char kIndexMagic[8] = {'A', 'I', 'L', 'A', 'B', 'L', 'K', 'I'};
constexpr uint32_t kIndexVersion = 1;
constexpr size_t kIndexHeaderBytes = 8 + 4 + 4 + 8 + 4 + 4 + 4 + 4 + 8;

template <typename T>
void put_pod(std::vector<uint8_t>& out, const T& value) {
    const size_t at = out.size();
    out.resize(at + sizeof(T));
    std::memcpy(out.data() + at, &value, sizeof(T));
}

template <typename T>
void get_pod(const std::vector<uint8_t>& in, size_t& at, T& value, const std::string& path) {
    if (at + sizeof(T) > in.size()) {
        throw std::runtime_error("Block index '" + path + "' is truncated");
    }
    std::memcpy(&value, in.data() + at, sizeof(T));
    at += sizeof(T);
}

} // namespace

bool ExpertBlockIndex::slot(int layer, int expert, uint32_t& first, uint32_t& count) const noexcept {
    if (layer < 0 || expert < 0) return false;
    const size_t index = static_cast<size_t>(layer) * num_experts + static_cast<size_t>(expert);
    if (index >= first_block.size()) return false;
    if (first_block[index] == kAbsentBlock || block_count[index] == 0) return false;
    first = first_block[index];
    count = block_count[index];
    return true;
}

void write_expert_block_index(const std::string& index_path, const ExpertBlockIndex& index) {
    const size_t entries = static_cast<size_t>(index.num_layers) * index.num_experts;
    if (index.first_block.size() != entries || index.block_count.size() != entries) {
        throw std::invalid_argument("write_expert_block_index: table size does not match "
                                    "num_layers * num_experts");
    }
    std::vector<uint8_t> out;
    out.reserve(kIndexHeaderBytes + entries * 8);
    out.insert(out.end(), kIndexMagic, kIndexMagic + 8);
    put_pod<uint32_t>(out, kIndexVersion);
    put_pod<uint32_t>(out, index.block_size);
    put_pod<uint64_t>(out, index.slot_bytes);
    put_pod<uint32_t>(out, index.blocks_per_slot);
    put_pod<uint32_t>(out, index.num_layers);
    put_pod<uint32_t>(out, index.num_experts);
    put_pod<uint32_t>(out, static_cast<uint32_t>(entries));
    put_pod<uint64_t>(out, 0ull); // reserved for a future image checksum
    for (size_t i = 0; i < entries; ++i) {
        put_pod<uint32_t>(out, index.first_block[i]);
        put_pod<uint32_t>(out, index.block_count[i]);
    }
    std::ofstream file(std::filesystem::u8path(index_path), std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("Cannot open '" + index_path + "' for writing");
    file.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!file) throw std::runtime_error("Cannot write '" + index_path + "'");
}

ExpertBlockIndex load_expert_block_index(const std::string& index_path) {
    std::ifstream file(std::filesystem::u8path(index_path), std::ios::binary);
    if (!file) {
        throw std::runtime_error("Expert block index '" + index_path + "' cannot be opened");
    }
    std::vector<uint8_t> in((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (in.size() < kIndexHeaderBytes) {
        throw std::runtime_error("Expert block index '" + index_path + "' is too short");
    }
    if (std::memcmp(in.data(), kIndexMagic, 8) != 0) {
        throw std::runtime_error("Expert block index '" + index_path + "' has an unknown magic");
    }
    size_t at = 8;
    uint32_t version = 0, block_size = 0, blocks_per_slot = 0, num_layers = 0, num_experts = 0,
             entry_count = 0;
    uint64_t slot_bytes = 0, reserved = 0;
    get_pod<uint32_t>(in, at, version, index_path);
    if (version != kIndexVersion) {
        throw std::runtime_error("Expert block index '" + index_path + "' has version " +
                                 std::to_string(version) + ", expected " +
                                 std::to_string(kIndexVersion));
    }
    get_pod<uint32_t>(in, at, block_size, index_path);
    get_pod<uint64_t>(in, at, slot_bytes, index_path);
    get_pod<uint32_t>(in, at, blocks_per_slot, index_path);
    get_pod<uint32_t>(in, at, num_layers, index_path);
    get_pod<uint32_t>(in, at, num_experts, index_path);
    get_pod<uint32_t>(in, at, entry_count, index_path);
    get_pod<uint64_t>(in, at, reserved, index_path);
    (void)reserved;
    if (block_size != BlockFile::kBlockSize) {
        throw std::runtime_error("Expert block index '" + index_path + "' uses block size " +
                                 std::to_string(block_size) + ", expected " +
                                 std::to_string(BlockFile::kBlockSize));
    }
    if (entry_count != static_cast<uint64_t>(num_layers) * num_experts) {
        throw std::runtime_error("Expert block index '" + index_path + "' entry count mismatch");
    }
    if (in.size() != at + static_cast<size_t>(entry_count) * 8) {
        throw std::runtime_error("Expert block index '" + index_path +
                                 "' has an unexpected length");
    }
    ExpertBlockIndex index;
    index.block_size = block_size;
    index.slot_bytes = slot_bytes;
    index.blocks_per_slot = blocks_per_slot;
    index.num_layers = num_layers;
    index.num_experts = num_experts;
    index.first_block.resize(entry_count);
    index.block_count.resize(entry_count);
    for (uint32_t i = 0; i < entry_count; ++i) {
        get_pod<uint32_t>(in, at, index.first_block[i], index_path);
        get_pod<uint32_t>(in, at, index.block_count[i], index_path);
    }
    return index;
}

} // namespace aila
