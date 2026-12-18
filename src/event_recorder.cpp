#include "file_output_policy.h"
// EventRecorder: event-triggered raw frame recording, self-contained.
//
// Data path (all sizes for gray8 800x450):
//   PushFrame (SDK thread) --memcpy 360KB--> mmap ring file on SD card
//   OnEvent   (SDK thread) --marks window [event-300, event+300]
//   WriterLoop (background thread) --copies window--> evt_*.raw + _bg.raw
//                                                    + .meta.json + event_record.jsonl
//
// The ring lives on the SD card so no frame history is held in RAM. The ring
// keeps margin slots beyond the event window so the writer can copy while the
// SDK keeps pushing; PushFrame drops (and counts) a frame rather than
// overwrite a slot the writer has not copied yet.
//
// 生產預設路徑(async,見下方 EVENT_RECORDER_ASYNC_SPOOL):
//   PushFrame (SDK thread) --memcpy 進 RAM 佇列--> SpoolerLoop (background)
//                                                  --memcpy--> mmap ring on SD
//
// ═══════════════════════════════════════════════════════════════════════════
// 可調參數 (TUNABLE PARAMETERS) — 事件錄影效能 / 資源
// ═══════════════════════════════════════════════════════════════════════════
// 生產預設 = 非同步 spooler(async)開啟(見「事件錄影_timestamp與掉幀修復
// 說明.md」)。若某項資源或行為要調整,對應如下(常數的完整說明在其定義處):
//
//  ① 額外 RAM 用量太大(預設上限約 18MB)?
//     → 改 kMaxSpoolFrames。RAM 上限 ≈ kMaxSpoolFrames × 每幀大小
//       (gray8 800x450 ≈ 384KB)。48→24 約省一半(~9MB)、48→16 約 ~6MB。
//       注意:自適應讓路會把佇列壓在 kFinalizeYieldWatermark 附近、實際很少
//       填滿,所以縮小通常安全;但務必保持 kFinalizeYieldWatermark <
//       kMaxSpoolFrames(否則讓路失效、finalize 期間會開始丟幀)。
//
//  ② 想完全關掉 async、回到同步寫入(省掉背景執行緒與 RAM 佇列,但餵幀執行緒
//     會重新承受 SD 節流、timestamp 可能偶發長間隔)?
//     → 編譯時加 -DEVENT_RECORDER_ASYNC_SPOOL=0。
//
//  ③ finalize 存檔太慢(預設限速 6MB/s,約 36s 存完一段)或想更保守?
//     → 改 kFinalizeBytesPerSec,或編譯時 -DEVENT_RECORDER_FINALIZE_BYTES_PER_SEC
//       =<每秒位元組數>(0 = 不限速)。調慢 → 存檔更久但更不干擾餵幀;調快 → 反之。
//
//  ④ ring 檔在 SD 上太大(預設約 378MB)?
//     → 改 kMarginSlots(縮小會減少 finalize 期間能緩衝的幀數;太小會在
//       finalize 期間丟掉錄影窗口以外的連續幀)。
// ═══════════════════════════════════════════════════════════════════════════

#include "event_recorder.h"

// Perf-isolation test switch (2026-07-22): set to 1 to disable ALL SD-card
// raw-frame storage -- no hermes_frame_ring.dat, no per-frame mmap
// memcpy/msync/madvise in PushFrame(), no evt_*.raw / evt_*_bg.raw on
// finalize. Only .meta.json / .analysis.jsonl / event_record.jsonl still get
// written, so the trigger/logging pipeline stays testable while isolating
// whether the raw-frame ring I/O is what's adding delay to frame feeding.
// Leave at 0 for normal operation.
#ifndef EVENT_RECORDER_SKIP_RAW_STORAGE
#define EVENT_RECORDER_SKIP_RAW_STORAGE 0
#endif

// Perf switch (2026-07-23): moves the per-frame memcpy-into-the-mmap-ring (plus
// its msync/madvise) OFF the caller's PushFrame thread onto a dedicated spooler
// thread. On the edge board, raw storage periodically stalled the frame feeder
// ~250-800ms (confirmed genuine late arrivals, not dropped frames -- seq stayed
// contiguous), consistent with kernel balance_dirty_pages throttling the thread
// that dirties the file-backed pages when the SD card can't keep up. With this
// on, PushFrame only does a RAM->RAM copy into a small bounded queue and
// returns; the spooler thread takes the throttle hit. Costs
// ~kMaxSpoolFrames*frame_size RAM of buffering.
//
// DEFAULT ON (2026-07-26): this is now the production behavior -- see the
// TUNABLE PARAMETERS block at the top of this file. To force the original
// synchronous behavior (no spooler thread, no RAM queue, but the feeder thread
// takes the SD throttle again), build with -DEVENT_RECORDER_ASYNC_SPOOL=0.
// Auto-disabled under SKIP_RAW (no ring to spool into; they are mutually
// exclusive), so json-only diagnostic builds still compile.
#ifndef EVENT_RECORDER_ASYNC_SPOOL
#  if EVENT_RECORDER_SKIP_RAW_STORAGE
#    define EVENT_RECORDER_ASYNC_SPOOL 0
#  else
#    define EVENT_RECORDER_ASYNC_SPOOL 1
#  endif
#endif

#if EVENT_RECORDER_ASYNC_SPOOL && EVENT_RECORDER_SKIP_RAW_STORAGE
#error "EVENT_RECORDER_ASYNC_SPOOL and EVENT_RECORDER_SKIP_RAW_STORAGE are mutually exclusive"
#endif

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/statvfs.h>
#include <cstdint>

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <map>

namespace VisionSDK {

namespace {

const char* kBasePath = "/mnt/mmcblk1p1";      // SD card mount point on the edge board
const char* kFallbackDir = "./event_record";   // used when SD path is not writable (PC test)
const char* kRingFileName = "hermes_frame_ring.dat";
const char* kLogFileName = "event_record.jsonl";
const uint32_t kRingMagic = 0x48524731;        // "HRG1"
const uint32_t kRingVersion = 2;               // v2: slot index gained process_time_us
// Extra ring slots beyond the pre+1+post window, so frames arriving DURING a
// finalize (which copies the ~230MB window out, ~19s on the board's async SD)
// have somewhere to land instead of wrapping into and overwriting the window
// still being copied -- overwrite protection drops them otherwise. Bumped
// 64 -> 256 (2026-07-25): at ~7fps a 19s finalize sees ~130 new frames; 64
// only buffered ~9s so ~40 got dropped (the ring_dropped_frames seen on the
// board), which would surface as MISSING frames in a back-to-back second
// event's recording. 256 (~37s buffer) covers a full finalize with headroom.
// Cost: larger ring FILE on SD (~330MB vs 256MB); no extra RAM (resident set
// is bounded by kResidentSlots).
// 2026-07-31: 384 -> 2250. The margin now also sets how many event recordings
// can be QUEUED (waiting to finalize) without the oldest queued window being
// overwritten in the ring. With events spaced >= post_frames apart (state
// machine minimum), each additional pending recording keeps ~post_frames of
// extra oldest span alive, so the safe queue depth is:
//     max_pending_ = kMarginSlots / post_frames   (computed at InitRing)
// 2250 / 150 = 15 recordings can queue with pre300/post150. Beyond that a new
// event is saved meta-only (skipped, see OnEvent/max_pending_). Ring FILE on
// SD ~= (pre+1+post+2250) * slot_size; at 385KB/slot & pre300/post150 ~= 1.04GB
// (SD has 58GB). No extra RAM (resident set bounded by kResidentSlots).
const uint32_t kMarginSlots = 2250;            // extra slots: overwrite margin + queue depth
const size_t kPageSize = 4096;
const uint64_t kInvalidSeq = UINT64_MAX;
// madvise(DONTNEED) slots older than this.
//
// Tested bumping 32 -> 128 (2026-07-23) as a diagnostic: hypothesis was that
// madvise() on a slot whose async writeback hadn't finished yet blocks the
// calling thread, causing the periodic ~250-800ms frame-arrival stalls seen
// with raw storage enabled (~20-26 per 600 frames, irregular). Result: zero
// measurable change in stall count/frequency/magnitude at 128 vs 32 -- ruled
// out, reverted to 32. The stalls are most likely a lower-level SD
// card/kernel dirty-page characteristic, not tied to this eviction window.
const int kResidentSlots = 32;

// Max frames buffered in RAM waiting for the async spooler (EVENT_RECORDER_
// ASYNC_SPOOL). Sized to absorb a worst-case stall burst: observed stalls are
// <=~800ms and frames arrive ~every 130ms, so ~6 frames pile up per stall; 24
// gives ~4x headroom. At gray8 800x480 (~384KB/frame) this bounds the extra
// RAM to ~9MB. If the queue ever fills (spooler can't keep up on AVERAGE, not
// just in bursts) the incoming frame is dropped rather than growing RAM
// without bound -- same "drop, don't block" policy as the synchronous ring.
// 2026-07-26: 24 -> 48. During a rate-capped finalize the spooler shares SD
// bandwidth and stalls in longer bursts; 24 occasionally filled and dropped.
// 48 (~18MB RAM at 384KB/frame) absorbs those transients so queue drops -> ~0.
const size_t kMaxSpoolFrames = 24;//48;

// Adaptive back-pressure watermark for the finalize loop: whenever the spool
// queue is at/above this, finalize pauses (yields SD bandwidth) until the
// spooler drains it back below. This makes finalize automatically run only as
// fast as the spooler can keep up, so the queue never fills and continuous
// frames never drop mid-finalize -- independent of the SD's actual speed (the
// fixed kFinalizeBytesPerSec cap can't adapt to a slow/fast card, this does).
const size_t kFinalizeYieldWatermark = 8;      // out of kMaxSpoolFrames (36)

// Finalize write rate cap (bytes/sec). The finalize copies the ~216MB event
// window to the .raw as fast as write() accepts it; on the board that bursts
// the vfat dirty-page pool over balance_dirty_pages' limit, so the kernel then
// throttles EVERY writer sharing that pool -- including the spooler's ring
// msync/memcpy. The spooler falls behind, the spool queue fills, frames drop,
// and each dropped frame shows up as a ~2x frame-arrival interval (the
// "occasional long gap during a real recording" symptom). Capping finalize
// below the SD's sustained writeback keeps the dirty pool drained so neither
// thread is throttled.
// 2026-07-31: 6MB/s -> 2MB/s. On-board measurement showed the real numbers are
// much tighter than first assumed: sustained sequential write is only ~7MB/s
// (not 12), and DURING a finalize the concurrent "read the window back from the
// ring" pulls the write ceiling down to ~5MB/s. The spooler needs ~3MB/s, so
// the finalize write may use at most ~2MB/s or it starves the spooler and the
// next event's pre-window frames get dropped before they reach the ring (the
// pre-300 missing symptom). 6MB/s was ABOVE that budget => effectively no
// throttle => drops. 2MB/s leaves the spooler its 3. Cost: a 173MB (pre300/
// post150) window finalizes in ~86s; the data is already safe in the ring, only
// the .raw completes later. (To shorten this, the post window can later be
// written straight to the .raw as it arrives, skipping the ring re-read.)
// Overridable at build time (makefile can sweep values) and 0 = no throttle.
#ifndef EVENT_RECORDER_FINALIZE_BYTES_PER_SEC
#define EVENT_RECORDER_FINALIZE_BYTES_PER_SEC (2u * 1024 * 1024)
#endif
const uint64_t kFinalizeBytesPerSec = EVENT_RECORDER_FINALIZE_BYTES_PER_SEC;

// ===========================================================================
// 儲存位置安全性 (2026-08-28) — 與 event_recorder_chunk.cpp 的修正同一件事。
// ===========================================================================
// 原本只用 access(kBasePath, W_OK) 判斷。SD 沒掛載時 /mnt/mmcblk1p1 仍然是
// rootfs 上一個普通的空目錄,只要 rootfs 可寫,access() 就會通過 -> 這顆 ~1GB 的
// ring 檔就被 ftruncate/mmap 在 rootfs 上。ftruncate 出來的是稀疏檔,所以一開始
// 不會失敗,而是隨著每幀寫入慢慢長大 -> RAM/flash 被吃光 -> 板子 OOM 死掉、必須
// 重新上電。「過一段時間才死」的時間特徵就是這樣來的。
// 舊的 fallback(寫進 cwd 的 ./event_record)本來只是給 PC 測試用的便利路徑,
// 卻同時成了板子上的災難路徑。
//
// 新規則(失敗一律是「停用錄影」,絕不「換個地方寫」):
//   * kBasePath 不存在        -> PC 開發環境,沿用 ./event_record fallback
//   * kBasePath 存在但沒掛載  -> Fail
//   * kBasePath 掛載但不可寫  -> Fail
//   * 剩餘空間放不下 ring 檔  -> Fail
const uint64_t kMinFreeBytesToStart = 64ull * 1024 * 1024;   // ring 檔以外的額外餘裕

// path 是否為真正的掛載點(與其父目錄不同 st_dev)。
bool IsMountPoint(const std::string& path) {
    struct stat me, par;
    if (stat(path.c_str(), &me) != 0) return false;
    std::string p = path;
    while (p.size() > 1 && p[p.size() - 1] == '/') p.erase(p.size() - 1);
    size_t slash = p.find_last_of('/');
    std::string parent = (slash == std::string::npos) ? std::string(".")
                       : (slash == 0 ? std::string("/") : p.substr(0, slash));
    if (stat(parent.c_str(), &par) != 0) return false;
    return me.st_dev != par.st_dev;
}

uint64_t FreeBytes(const std::string& dir) {
    struct statvfs vfs;
    if (statvfs(dir.c_str(), &vfs) != 0) return 0;
    return (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
}

size_t PageAlign(size_t n) { return (n + kPageSize - 1) & ~(kPageSize - 1); }

// Pace a byte-streaming loop to at most kFinalizeBytesPerSec: given the loop's
// monotonic start time and the total bytes written so far, sleep off any lead
// over the target schedule. No-op when the cap is 0.
void PaceWrite(const struct timespec& start, uint64_t bytes_written) {
    if (kFinalizeBytesPerSec == 0) return;
    double target_s = (double)bytes_written / (double)kFinalizeBytesPerSec;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    double elapsed_s = (now.tv_sec - start.tv_sec) +
                       (now.tv_nsec - start.tv_nsec) / 1e9;
    double sleep_s = target_s - elapsed_s;
    if (sleep_s <= 0) return;
    struct timespec ts;
    ts.tv_sec = (time_t)sleep_s;
    ts.tv_nsec = (long)((sleep_s - (double)ts.tv_sec) * 1e9);
    nanosleep(&ts, nullptr);
}

bool WriteAll(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= (size_t)n;
    }
    return true;
}

void FormatTime(time_t t, char* out, size_t out_len, const char* fmt) {
    struct tm tm_buf;
    localtime_r(&t, &tm_buf);
    strftime(out, out_len, fmt, &tm_buf);
}

// IMPORTANT: All number formatting in this file goes through snprintf/printf
// (plain C stdio), never through C++ iostreams. When an old executable that
// carries its own (static) libstdc++ loads this .so, the two libstdc++
// copies fight over locale/num_put facets and `stream << integer` silently
// puts the stream into a fail state — strings still print, but the first
// integer kills the stream and everything after it is dropped. That is how
// the truncated .meta.json / .jsonl files were produced.
#if defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
void AppendF(std::string& out, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) {
        out.append(buf, (n < (int)sizeof(buf)) ? (size_t)n : sizeof(buf) - 1);
    }
}

#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
void LogF(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stdout, fmt, ap);
    va_end(ap);
    fputc('\n', stdout);
    fflush(stdout);
}

} // anonymous namespace

// On-disk layout: [header page][slot index pages][slot data]
struct RingFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t frame_size;
    uint32_t slot_size;
    uint32_t capacity;
    uint64_t write_seq;
};

struct RingSlotIndex {
    uint64_t seq;             // kInvalidSeq when the slot was never written
    uint64_t timestamp_ms;
    uint32_t process_time_us; // Detect() duration, back-filled after the frame
    uint32_t reserved0;
};

EventRecorder::EventRecorder() {}

EventRecorder::~EventRecorder() {
    Shutdown();
}

void EventRecorder::Configure(bool enable, int pre_frames, int post_frames, bool store_raw) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    if (enable) shutdown_ = false;   // allow re-enable after a Shutdown
    // v2.1.1: event recording is a product feature the system integrator turns on
    // via EventRecording_v1.enable -- NOT gated by hermes_io (that policy only
    // blocks debug logs/images; self-test / PC-analysis output stay gated below).
    enabled_ = enable;
    if (pre_frames >= 0) pre_frames_ = pre_frames;
    if (post_frames >= 0) post_frames_ = post_frames;
    store_raw_ = store_raw;
    LogF("[EventRecorder] Configure: enable=%d pre_frames=%d post_frames=%d store_raw=%d",
         (int)enable, pre_frames_, post_frames_, (int)store_raw_);

#if EVENT_RECORDER_PC_ANALYSIS
    // PC analysis-sidecar mode: pure in-RAM whole-session collector. No ring
    // file, no writer/spooler threads, no SD I/O -- everything is gathered
    // synchronously on the SDK thread and flushed once at Shutdown().
    return;
#else
    if (enabled_) StartWriterLocked();
#endif
}

void EventRecorder::SetPcOutputBase(const char* base) {
    if(!hermes_io::enabled())return;
#if EVENT_RECORDER_PC_ANALYSIS
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    if (base) pc_output_base_ = base;
#else
    (void)base;   // edge/SD build: sidecar output is not compiled in
#endif
}

void EventRecorder::StartWriterLocked() {
    if (writer_running_) return;
    stop_ = false;
    writer_ = std::thread(&EventRecorder::WriterLoop, this);
    writer_running_ = true;
#if EVENT_RECORDER_ASYNC_SPOOL
    if (!spooler_running_) {
        spooler_ = std::thread(&EventRecorder::SpoolerLoop, this);
        spooler_running_ = true;
    }
#endif
}

void EventRecorder::Fail(const std::string& why) {
    failed_ = true;
    LogF("[EventRecorder] DISABLED: %s (errno=%d %s)", why.c_str(), errno, strerror(errno));
}

bool EventRecorder::InitRing(int width, int height, int channels) {
    // Pick storage location. 見上方 kMinFreeBytesToStart 附近的說明:
    // 這裡絕不能在 SD 不可用時「退而求其次」寫到 rootfs 或 cwd。
    {
        struct stat st;
        if (stat(kBasePath, &st) != 0) {
            // 掛載點目錄本身不存在。PC 上正常;板子上代表開機腳本沒建出掛載點,
            // 此時退回 CWD 很危險:CWD 可能落在 tmpfs/rootfs 上,statvfs 量到的
            // 是 tmpfs 上限,空間門檻會通過,然後 ring 檔就直接吃光 RAM -> OOM。
            // fallback 只在 PC build 開啟。
#if defined(__PC_BUILD__) || defined(HERMES_ALLOW_CWD_FALLBACK)
            LogF("[EventRecorder] %s not present, using dev fallback %s",
                 kBasePath, kFallbackDir);
            base_dir_ = kFallbackDir;
            event_dir_ = kFallbackDir;
            if (mkdir(base_dir_.c_str(), 0755) != 0 && errno != EEXIST) {
                Fail("mkdir fallback dir failed");
                return false;
            }
#else
            Fail(std::string(kBasePath) + " does not exist (SD mount point missing) -- "
                 "refusing to fall back to the working directory");
            return false;
#endif
        } else if (!S_ISDIR(st.st_mode)) {
            Fail(std::string(kBasePath) + " exists but is not a directory");
            return false;
        } else if (!IsMountPoint(kBasePath)) {
            Fail(std::string(kBasePath) + " is not a mount point (SD not mounted?) -- "
                 "refusing to create the ring file on the rootfs");
            return false;
        } else if (access(kBasePath, W_OK) != 0) {
            Fail(std::string(kBasePath) + " is mounted but not writable (remounted read-only?)");
            return false;
        } else {
            base_dir_ = kBasePath;
            event_dir_ = std::string(kBasePath) + "/event_record";
        }
    }
    if (mkdir(event_dir_.c_str(), 0755) != 0 && errno != EEXIST) {
        Fail("mkdir event dir failed");
        return false;
    }

    width_ = width;
    height_ = height;
    channels_ = channels;
    frame_size_ = (uint32_t)(width * height * channels);
    slot_size_ = (uint32_t)PageAlign(frame_size_);
    capacity_ = (uint32_t)(pre_frames_ + 1 + post_frames_ + kMarginSlots);
    // Safe finalize-queue depth: each pending recording beyond the active one
    // keeps ~post_frames of extra oldest span alive (events are >= post_frames
    // apart), so kMarginSlots / post_frames windows fit before the oldest is
    // overwritten. Events beyond this are saved meta-only (see OnEvent).
    max_pending_ = (post_frames_ > 0) ? (int)(kMarginSlots / (uint32_t)post_frames_)
                                      : (int)(kMarginSlots / (uint32_t)(pre_frames_ > 0 ? pre_frames_ : 1));
    if (max_pending_ < 1) max_pending_ = 1;
    LogF("[EventRecorder] ring capacity=%u slots, max queued recordings=%d "
         "(margin=%u / post=%d)", capacity_, max_pending_, (unsigned)kMarginSlots, post_frames_);

#if EVENT_RECORDER_SKIP_RAW_STORAGE
    // Perf-isolation test mode: no ring file, no mmap, no per-frame SD I/O at
    // all. Only allocate the RAM-only analysis ring (needed for
    // .analysis.jsonl) and mark ourselves ready; fd_/map_/hdr_/index_/slots_
    // all stay null/-1, so every function that touches them must be (and is)
    // guarded to skip that work in this mode -- see PushFrame, RunFinalize.
    analysis_ring_.assign(capacity_, FrameAnalysis());
    write_seq_ = 0;
    ring_ready_ = true;
    LogF("[EventRecorder] PERF-TEST MODE: EVENT_RECORDER_SKIP_RAW_STORAGE=1 -- "
         "no SD ring file, no raw/bg frame storage. Only .meta.json / "
         ".analysis.jsonl / event_record.jsonl will be written, under %s",
         event_dir_.c_str());
    return true;
#else
    size_t index_bytes = PageAlign((size_t)capacity_ * sizeof(RingSlotIndex));
    size_t data_off = kPageSize + index_bytes;

    // ring 檔大小先用 64-bit 算,再確認塞得進 size_t。target 是 32-bit ARM
    // (sizeof(size_t) == 4),原本直接寫 (size_t)capacity_ * slot_size_ 是 32-bit
    // 乘法:一旦影格夠大(例如 3 channel 或更高解析度)乘積就會超過 4GB 而靜默
    // 回繞,得到一個很小的 map_size_ -> mmap 成功但 PushFrame 仍依 slot_size_ 算
    // offset 往外寫 -> 寫到映射範圍外。這裡直接擋掉。
    uint64_t want_size = (uint64_t)data_off + (uint64_t)capacity_ * (uint64_t)slot_size_;
    if (want_size > (uint64_t)SIZE_MAX) {
        char why[160];
        snprintf(why, sizeof(why),
                 "ring size %llu MB exceeds the address space (capacity=%u slot=%u)",
                 (unsigned long long)(want_size / (1024 * 1024)), capacity_, slot_size_);
        Fail(why);
        return false;
    }
    map_size_ = (size_t)want_size;

    // 空間門檻:寧可不錄,也不要把儲存裝置寫爆。ftruncate 出來的是稀疏檔,
    // 不先檢查的話它會「先成功、之後才慢慢把裝置塞滿」。
    {
        uint64_t freeb = FreeBytes(base_dir_);
        uint64_t need = want_size + kMinFreeBytesToStart;
        if (freeb < need) {
            char why[192];
            snprintf(why, sizeof(why),
                     "insufficient free space at %s: %llu MB free, ring needs %llu MB + %llu MB floor",
                     base_dir_.c_str(),
                     (unsigned long long)(freeb / (1024 * 1024)),
                     (unsigned long long)(want_size / (1024 * 1024)),
                     (unsigned long long)(kMinFreeBytesToStart / (1024 * 1024)));
            Fail(why);
            return false;
        }
    }

    std::string ring_path = base_dir_ + "/" + kRingFileName;
    fd_ = open(ring_path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd_ < 0) {
        Fail("open ring file failed: " + ring_path);
        return false;
    }

    // Resume the previous ring if its geometry matches (crash recovery keeps
    // pre-event history), otherwise rebuild from scratch.
    RingFileHeader existing;
    bool resume = false;
    ssize_t got = pread(fd_, &existing, sizeof(existing), 0);
    if (got == (ssize_t)sizeof(existing) &&
        existing.magic == kRingMagic && existing.version == kRingVersion &&
        existing.width == (uint32_t)width && existing.height == (uint32_t)height &&
        existing.channels == (uint32_t)channels &&
        existing.frame_size == frame_size_ && existing.slot_size == slot_size_ &&
        existing.capacity == capacity_) {
        struct stat st;
        if (fstat(fd_, &st) == 0 && (size_t)st.st_size >= map_size_) {
            resume = true;
        }
    }

    if (ftruncate(fd_, (off_t)map_size_) != 0) {
        Fail("ftruncate ring file failed (SD full?)");
        close(fd_);
        fd_ = -1;
        return false;
    }

    void* m = mmap(nullptr, map_size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) {
        Fail("mmap ring file failed");
        close(fd_);
        fd_ = -1;
        return false;
    }
    map_ = static_cast<uint8_t*>(m);
    hdr_ = reinterpret_cast<RingFileHeader*>(map_);
    index_ = reinterpret_cast<RingSlotIndex*>(map_ + kPageSize);
    slots_ = map_ + data_off;

    if (resume) {
        write_seq_ = hdr_->write_seq;
        LogF("[EventRecorder] Resumed ring %s at seq=%llu",
             ring_path.c_str(), (unsigned long long)write_seq_);
    } else {
        write_seq_ = 0;
        for (uint32_t i = 0; i < capacity_; ++i) {
            index_[i].seq = kInvalidSeq;
            index_[i].timestamp_ms = 0;
            index_[i].process_time_us = 0;
            index_[i].reserved0 = 0;
        }
        hdr_->magic = kRingMagic;
        hdr_->version = kRingVersion;
        hdr_->width = (uint32_t)width;
        hdr_->height = (uint32_t)height;
        hdr_->channels = (uint32_t)channels;
        hdr_->frame_size = frame_size_;
        hdr_->slot_size = slot_size_;
        hdr_->capacity = capacity_;
        hdr_->write_seq = 0;
        msync(map_, kPageSize + index_bytes, MS_ASYNC);
        LogF("[EventRecorder] Created ring %s capacity=%u slots (%llu MB)",
             ring_path.c_str(), capacity_,
             (unsigned long long)(map_size_ / (1024 * 1024)));
    }

    analysis_ring_.assign(capacity_, FrameAnalysis());

    ring_ready_ = true;
    return true;
#endif // EVENT_RECORDER_SKIP_RAW_STORAGE
}

void EventRecorder::CloseRing() {
    if (map_) {
        msync(map_, map_size_, MS_ASYNC);
        munmap(map_, map_size_);
        map_ = nullptr;
        hdr_ = nullptr;
        index_ = nullptr;
        slots_ = nullptr;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
    ring_ready_ = false;
}

void EventRecorder::PushFrame(const Image& img) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    if (shutdown_ || !enabled_ || failed_) return;
    if (!img.data || img.width <= 0 || img.height <= 0 || img.channels <= 0) return;

#if EVENT_RECORDER_PC_ANALYSIS
    // Whole-session collector: we never store frame pixels (the caller already
    // owns the input .gray), only remember geometry + advance the frame counter
    // so RecordFrameAnalysis/OnEvent can stamp the right frame index.
    pc_w_ = img.width; pc_h_ = img.height; pc_ch_ = img.channels;
    last_frame_ts_ = img.timestamp;
    pc_seq_++;
    return;
#else
    if (!ring_ready_) {
        if (!InitRing(img.width, img.height, img.channels)) return;
        // Recorder is default-on: nobody may ever call Configure, so make
        // sure the finalize worker exists once frames start flowing.
        StartWriterLocked();
    }

    if ((uint32_t)(img.width * img.height * img.channels) != frame_size_) {
        Fail("frame geometry changed after ring init");
        return;
    }

    last_frame_ts_ = img.timestamp;

#if EVENT_RECORDER_SKIP_RAW_STORAGE
    // Perf-isolation test mode: no ring, no memcpy/msync/madvise -- just
    // advance the sequence counter so OnEvent/QueueFinalize window
    // bookkeeping (and thus .meta.json/.analysis.jsonl output) keeps working.
    last_push_written_ = true;
    write_seq_++;
#elif EVENT_RECORDER_ASYNC_SPOOL
    // Async spooler mode: do NOT touch the mmap ring on this (the caller's)
    // thread. Copy the frame into a small bounded RAM queue and hand it to
    // SpoolerLoop(), which does the ring memcpy + msync/madvise -- so the
    // kernel dirty-page write throttling stalls the spooler, not the feeder.
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (spool_q_.size() >= kMaxSpoolFrames) {
            // Spooler is behind even with the buffer: drop this frame rather
            // than grow RAM without bound. seq is NOT consumed (matches the
            // synchronous ring's "retry the same seq on the next frame").
            dropped_frames_++;
            last_push_written_ = false;
            return;
        }
        SpoolFrame sf;
        sf.seq = write_seq_;
        sf.timestamp = img.timestamp;
        sf.data.assign(reinterpret_cast<const uint8_t*>(img.data),
                       reinterpret_cast<const uint8_t*>(img.data) + frame_size_);
        spool_q_.push_back(std::move(sf));
    }
    cv_.notify_one();
    last_push_written_ = true;
    write_seq_++;
#else
    // Never overwrite a slot the writer has not copied out yet: drop instead.
    if (write_seq_ >= capacity_) {
        uint64_t overwritten_seq = write_seq_ - capacity_;
        std::lock_guard<std::mutex> lk(mtx_);
        if (copy_cursor_ != kInvalidSeq &&
            overwritten_seq >= copy_cursor_ && overwritten_seq <= copy_last_) {
            dropped_frames_++;
            last_push_written_ = false;
            return;
        }
    }

    uint32_t slot = (uint32_t)(write_seq_ % capacity_);
    uint8_t* dst = slots_ + (size_t)slot * slot_size_;
    memcpy(dst, img.data, frame_size_);
    index_[slot].seq = write_seq_;
    index_[slot].timestamp_ms = img.timestamp;
    index_[slot].process_time_us = 0;   // back-filled by RecordProcessTime()
    last_push_written_ = true;
    write_seq_++;
    hdr_->write_seq = write_seq_;

    // Queue async writeback of the slot; header/index synced periodically.
    msync(dst, slot_size_, MS_ASYNC);
    if ((write_seq_ & 63) == 0) {
        msync(map_, kPageSize, MS_ASYNC);
        msync(reinterpret_cast<uint8_t*>(index_),
              PageAlign((size_t)capacity_ * sizeof(RingSlotIndex)), MS_ASYNC);
    }
    // Keep resident memory bounded on the small-RAM board: pages written
    // kResidentSlots ago have long been queued for writeback, drop them.
    if (write_seq_ > (uint64_t)kResidentSlots) {
        uint32_t old_slot = (uint32_t)((write_seq_ - 1 - kResidentSlots) % capacity_);
        madvise(slots_ + (size_t)old_slot * slot_size_, slot_size_, MADV_DONTNEED);
    }
#endif // EVENT_RECORDER_SKIP_RAW_STORAGE

    // Post-window bookkeeping: latest written seq is write_seq_ - 1.
    if (capturing_ && (write_seq_ - 1) >= event_seq_ + (uint64_t)post_frames_) {
        QueueFinalize(true);
    }
#endif // EVENT_RECORDER_PC_ANALYSIS
}

void EventRecorder::OnEvent(const VisionSDKEvent& event, std::vector<uint8_t>&& bg_image) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    if (shutdown_ || !enabled_ || failed_) return;
#if EVENT_RECORDER_PC_ANALYSIS
    PcEvent pe;
    pe.frame_index = event.frame_index;
    pe.type = event.is_fall_detected ? "fall" : (event.is_bed_exit ? "bed_exit" : "unknown");
    pe.confidence = event.confidence;
    pc_events_.push_back(std::move(pe));
    (void)bg_image;   // no background snapshot in sidecar mode
    return;
#else
    if (!ring_ready_ || write_seq_ == 0) return;

    Trigger t;
    t.seq = write_seq_ - 1;                // frame currently being processed
    t.timestamp_ms = last_frame_ts_;       // == index_[t.seq % capacity_].timestamp_ms when the ring exists
    t.frame_index = event.frame_index;
    t.is_fall = event.is_fall_detected;
    t.is_bed_exit = event.is_bed_exit;
    t.is_self_test = false;
    t.confidence = event.confidence;

    if (capturing_) {
        // Re-trigger during an active capture: merged into the trigger list,
        // window stays fixed at [event_seq_ - pre, event_seq_ + post].
        triggers_.push_back(t);
        return;
    }

    capturing_ = true;
    event_seq_ = t.seq;
    triggers_.clear();
    triggers_.push_back(t);
    event_bg_ = std::move(bg_image);
    // If the finalize queue is already at capacity, this recording can't be
    // saved as raw without risking overwrite of an older queued window. Mark it
    // a "skip capture": it still merges re-triggers over its window, but
    // finalizes meta-only (event logged, no .raw). Protects the in-flight ones.
    int pend = pending_raw_jobs_.load(std::memory_order_relaxed);
    skip_capture_ = (pend >= max_pending_);
    skip_pending_snapshot_ = pend;
    LogF("[EventRecorder] Event start: type=%s frame_index=%d seq=%llu%s "
         "(pending=%d/%d)",
         t.is_fall ? (t.is_bed_exit ? "fall+bed_exit" : "fall") : "bed_exit",
         t.frame_index, (unsigned long long)t.seq,
         skip_capture_ ? " [QUEUE FULL -> meta-only skip]" : "",
         pend, max_pending_);

    if (post_frames_ == 0) {
        QueueFinalize(true);
    }
#endif // EVENT_RECORDER_PC_ANALYSIS
}

void EventRecorder::TriggerSelfTest(std::vector<uint8_t>&& bg_image) {
    if(!hermes_io::enabled())return;
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    if (shutdown_ || !enabled_ || failed_ || !ring_ready_ || write_seq_ == 0) return;
    if (capturing_) return;

    Trigger t;
    t.seq = write_seq_ - 1;
    t.timestamp_ms = last_frame_ts_;
    t.frame_index = (int)t.seq;
    t.is_fall = false;
    t.is_bed_exit = false;
    t.is_self_test = true;
    t.confidence = 1.0f;

    capturing_ = true;
    event_seq_ = t.seq;
    triggers_.clear();
    triggers_.push_back(t);
    event_bg_ = std::move(bg_image);
    skip_capture_ = false;   // self-test always records in full (fires once at startup)
    LogF("[EventRecorder][SELF-TEST] TEST recording started (NOT a real event) at seq=%llu"
         " (pre=%d post=%d); will save after %d more frames.",
         (unsigned long long)t.seq, pre_frames_, post_frames_, post_frames_);

    if (post_frames_ == 0) {
        QueueFinalize(true);
    }
}

void EventRecorder::RecordProcessTime(uint64_t process_time_us) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    if (shutdown_ || !enabled_ || failed_ || !ring_ready_ || write_seq_ == 0) return;
    if (!last_push_written_) return;   // last frame was dropped, nothing to annotate
#if EVENT_RECORDER_ASYNC_SPOOL
    // The just-pushed frame may still be in the spool queue (not yet in the
    // ring), so we can't back-fill its ring slot here. Process time is carried
    // by the analysis snapshot (RecordFrameAnalysis stores it too) and sourced
    // from there in RunFinalize.
    (void)process_time_us;
    return;
#else
    if (!index_) return;   // no ring in EVENT_RECORDER_SKIP_RAW_STORAGE mode -- nothing to annotate
    uint32_t slot = (uint32_t)((write_seq_ - 1) % capacity_);
    index_[slot].process_time_us =
        (process_time_us > UINT32_MAX) ? UINT32_MAX : (uint32_t)process_time_us;
#endif
}

void EventRecorder::SetBedRegion(const std::vector<std::pair<int, int>>& points) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    bed_region_ = points;
}

void EventRecorder::SetMotionConfig(const MotionEstimation_v1& c) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    cfg_motion_ = c;
    has_motion_cfg_ = true;
}

void EventRecorder::SetObjectConfig(const ObjectExtraction_v1& c) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    cfg_object_ = c;
    has_object_cfg_ = true;
}

void EventRecorder::SetFallConfig(const FallDetection_v3& c) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    cfg_fall_ = c;
    has_fall_cfg_ = true;
}

void EventRecorder::SetImageConfig(const ImageRelated_v1& c) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    cfg_image_ = c;
    has_image_cfg_ = true;
}

void EventRecorder::RecordFrameAnalysis(FrameAnalysis&& fa) {
    std::lock_guard<std::mutex> api_lk(api_mtx_);
    if (shutdown_ || !enabled_ || failed_) return;
#if EVENT_RECORDER_PC_ANALYSIS
    fa.seq = pc_seq_ > 0 ? pc_seq_ - 1 : 0;   // index of the frame just pushed
    pc_frames_.push_back(std::move(fa));
    return;
#else
    if (!ring_ready_ || write_seq_ == 0) return;
    if (!last_push_written_) return;   // last frame was dropped
    uint32_t slot = (uint32_t)((write_seq_ - 1) % capacity_);
    fa.seq = write_seq_ - 1;
    analysis_ring_[slot] = std::move(fa);
#endif
}

void EventRecorder::QueueFinalize(bool complete) {
    FinalizeJob job;
    job.event_seq = event_seq_;
    job.first_seq = (event_seq_ >= (uint64_t)pre_frames_) ? event_seq_ - pre_frames_ : 0;
    uint64_t latest = write_seq_ - 1;
    uint64_t want_last = event_seq_ + (uint64_t)post_frames_;
    job.last_seq = (want_last <= latest) ? want_last : latest;
    job.complete = complete;
    job.triggers = triggers_;
    job.bg_image = std::move(event_bg_);
    job.bed_region = bed_region_;
    job.cfg_motion = cfg_motion_;
    job.cfg_object = cfg_object_;
    job.cfg_fall = cfg_fall_;
    job.cfg_image = cfg_image_;
    job.has_motion_cfg = has_motion_cfg_;
    job.has_object_cfg = has_object_cfg_;
    job.has_fall_cfg = has_fall_cfg_;
    job.has_image_cfg = has_image_cfg_;
    job.event_recording_enabled = enabled_;
    job.event_recording_pre_frames = pre_frames_;
    job.event_recording_post_frames = post_frames_;
    // meta_only when the queue was full at this capture's start (skip) -- the
    // writer then reads no ring window and writes only a .meta.json.
    job.meta_only = skip_capture_;
    job.skipped_queue_full = skip_capture_;
    job.pending_at_skip = skip_pending_snapshot_;

    // Copy the window's analysis snapshots now (caller holds api_mtx_): the
    // RAM ring keeps mutating after we return, the writer must not touch it.
    // Skip for meta_only jobs (no window is saved, keeps them cheap).
    if (!job.meta_only && !analysis_ring_.empty()) {
        job.analysis.reserve((size_t)(job.last_seq - job.first_seq + 1));
        for (uint64_t seq = job.first_seq; seq <= job.last_seq; ++seq) {
            const FrameAnalysis& fa = analysis_ring_[(uint32_t)(seq % capacity_)];
            if (fa.seq == seq) job.analysis.push_back(fa);
        }
    }

    capturing_ = false;
    skip_capture_ = false;
    triggers_.clear();
    event_bg_.clear();

    // Only real (ring-reading) jobs count toward the queue-depth limit; a
    // meta-only skip holds no ring frames.
    if (!job.meta_only) pending_raw_jobs_.fetch_add(1, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(mtx_);
        jobs_.push_back(std::move(job));
    }
    cv_.notify_one();
}

void EventRecorder::WriterLoop() {
    for (;;) {
        FinalizeJob job;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this] { return stop_ || !jobs_.empty(); });
            if (jobs_.empty()) {
                if (stop_) return;
                continue;
            }
            job = std::move(jobs_.front());
            jobs_.pop_front();
            // A meta-only job reads no ring window, so it neither protects a
            // copy range nor waits for the spooler.
            if (!job.meta_only) {
                copy_cursor_ = job.first_seq;   // protect window from overwrite
                copy_last_ = job.last_seq;
#if EVENT_RECORDER_ASYNC_SPOOL
                // Wait until the spooler has written every frame of this window
                // into the ring before we read it. The spooler advances
                // spooled_seq_ for each dequeued frame (even ones it drops for
                // overwrite protection), and the last_seq frame was enqueued
                // before this job, so spooled_seq_ is guaranteed to reach
                // last_seq+1 -- this cannot hang. Intentionally NOT gated on
                // stop_: on shutdown the spooler drains fully before it exits,
                // so waiting purely on spooled_seq_ still reads a complete window.
                cv_.wait(lk, [this, &job] { return spooled_seq_ > job.last_seq; });
#endif
            }
        }

        RunFinalize(job);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            copy_cursor_ = kInvalidSeq;
        }
        // A real recording is done reading the ring: free its queue slot so the
        // next event can be recorded (rather than skipped) again.
        if (!job.meta_only) pending_raw_jobs_.fetch_sub(1, std::memory_order_relaxed);
    }
}

void EventRecorder::SpoolerLoop() {
#if EVENT_RECORDER_ASYNC_SPOOL
    for (;;) {
        SpoolFrame sf;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this] { return stop_ || !spool_q_.empty(); });
            if (spool_q_.empty()) {
                if (stop_) return;   // fully drained and asked to stop
                continue;
            }
            sf = std::move(spool_q_.front());
            spool_q_.pop_front();
        }

        // Overwrite protection (same rule as the synchronous ring, just run on
        // this thread): writing sf.seq's slot overwrites the frame that lived
        // there capacity_ frames ago; skip (drop) if that older frame is inside
        // a window the writer is currently finalizing.
        uint32_t slot = (uint32_t)(sf.seq % capacity_);
        bool do_write = true;
        if (sf.seq >= capacity_) {
            uint64_t overwritten_seq = sf.seq - capacity_;
            std::lock_guard<std::mutex> lk(mtx_);
            if (copy_cursor_ != kInvalidSeq &&
                overwritten_seq >= copy_cursor_ && overwritten_seq <= copy_last_) {
                dropped_frames_++;
                do_write = false;
            }
        }

        if (do_write && slots_ && index_) {
            uint8_t* dst = slots_ + (size_t)slot * slot_size_;
            memcpy(dst, sf.data.data(), frame_size_);   // dirty-page throttle lands HERE now
            index_[slot].seq = sf.seq;
            index_[slot].timestamp_ms = sf.timestamp;
            index_[slot].process_time_us = 0;   // sourced from analysis in async mode
            if (hdr_) hdr_->write_seq = sf.seq + 1;
            msync(dst, slot_size_, MS_ASYNC);
            if (((sf.seq + 1) & 63) == 0) {
                msync(map_, kPageSize, MS_ASYNC);
                msync(reinterpret_cast<uint8_t*>(index_),
                      PageAlign((size_t)capacity_ * sizeof(RingSlotIndex)), MS_ASYNC);
            }
            if (sf.seq + 1 > (uint64_t)kResidentSlots) {
                uint32_t old_slot = (uint32_t)((sf.seq - kResidentSlots) % capacity_);
                madvise(slots_ + (size_t)old_slot * slot_size_, slot_size_, MADV_DONTNEED);
            }
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            spooled_seq_ = sf.seq + 1;   // advance even on drop, so WriterLoop's
                                         // spooled_seq_ wait can never hang
        }
        cv_.notify_all();
    }
#endif
}

void EventRecorder::RunFinalize(const FinalizeJob& job) {
    time_t now = time(nullptr);
    char time_compact[32], time_human[32];
    FormatTime(now, time_compact, sizeof(time_compact), "%Y%m%d_%H%M%S");
    FormatTime(now, time_human, sizeof(time_human), "%Y-%m-%d %H:%M:%S");

    int event_frame_index = job.triggers.empty() ? -1 : job.triggers.front().frame_index;
    bool started_by_self_test = !job.triggers.empty() && job.triggers.front().is_self_test;
    char base_name[96];
    snprintf(base_name, sizeof(base_name), "evt_%s%s_f%d",
             started_by_self_test ? "selftest_" : "", time_compact, event_frame_index);

    std::string raw_name = std::string(base_name) + ".raw";
    std::string bg_name = std::string(base_name) + "_bg.raw";
    std::string raw_tmp = event_dir_ + "/.tmp_" + raw_name;
    std::string raw_final = event_dir_ + "/" + raw_name;

    uint64_t written = 0;
    uint64_t missing = (job.last_seq >= job.first_seq) ? (job.last_seq - job.first_seq + 1) : 0;
    uint64_t first_ts = 0, last_ts = 0;
    // Per-frame input timestamps (from SetInputMemory) and Detect() durations,
    // same order as the frames written into the .raw file.
    std::vector<uint64_t> frame_ts;
    std::vector<uint32_t> frame_proc_us;
    bool raw_saved = false;
    bool bg_saved = false;
    // json-only (store_raw=false) or a queue-full skip (job.meta_only): do NOT
    // read the ring window or write .raw/.bg. Only .meta.json / .analysis.jsonl /
    // the global log follow. write_raw guards the whole raw+bg block below.
    bool write_raw = store_raw_ && !job.meta_only;

#if EVENT_RECORDER_SKIP_RAW_STORAGE
    (void)write_raw;
    LogF("[EventRecorder] PERF-TEST MODE: skipping raw/bg file write for %s "
         "(EVENT_RECORDER_SKIP_RAW_STORAGE=1) -- meta/analysis/log JSON still written.",
         base_name);
#else
  if (write_raw) {
    // --- 1. Frame window: ring -> .raw (write to .tmp, fsync, rename) ---
    int out = open(raw_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out < 0) {
        LogF("[EventRecorder] ERROR: finalize open %s failed: %s",
             raw_tmp.c_str(), strerror(errno));
        return;
    }

    missing = 0;
    frame_ts.reserve((size_t)(job.last_seq - job.first_seq + 1));
    frame_proc_us.reserve((size_t)(job.last_seq - job.first_seq + 1));
#if EVENT_RECORDER_ASYNC_SPOOL
    // In async mode the ring slots' process_time_us aren't back-filled (the
    // frame was already spooled by the time RecordProcessTime ran), so source
    // it from the analysis snapshots by seq instead.
    std::map<uint64_t, uint32_t> proc_by_seq;
    for (const FrameAnalysis& fa : job.analysis) proc_by_seq[fa.seq] = fa.process_time_us;
#endif
    bool ok = true;
    struct timespec pace_start;
    clock_gettime(CLOCK_MONOTONIC, &pace_start);
    uint64_t paced_bytes = 0;
    for (uint64_t seq = job.first_seq; seq <= job.last_seq; ++seq) {
#if EVENT_RECORDER_ASYNC_SPOOL
        // Adaptive back-pressure: if the spooler is backing up, pause here so it
        // gets SD bandwidth and its queue drains, then resume. Bounded (~5s/frame)
        // so a wedged spooler can't hang finalize forever.
        for (int guard = 0; guard < 500; ++guard) {
            size_t qd;
            { std::lock_guard<std::mutex> lk(mtx_); qd = spool_q_.size(); }
            if (qd <= kFinalizeYieldWatermark || stop_) break;
            struct timespec yts; yts.tv_sec = 0; yts.tv_nsec = 10 * 1000 * 1000;  // 10ms
            nanosleep(&yts, nullptr);
        }
#endif
        uint32_t slot = (uint32_t)(seq % capacity_);
        if (index_[slot].seq != seq) {  // dropped or never-written slot
            missing++;
        } else {
            if (!WriteAll(out, slots_ + (size_t)slot * slot_size_, frame_size_)) {
                LogF("[EventRecorder] ERROR: finalize write failed (SD full?): %s",
                     strerror(errno));
                ok = false;
                break;
            }
            if (written == 0) first_ts = index_[slot].timestamp_ms;
            last_ts = index_[slot].timestamp_ms;
            frame_ts.push_back(index_[slot].timestamp_ms);
#if EVENT_RECORDER_ASYNC_SPOOL
            auto pit = proc_by_seq.find(seq);
            frame_proc_us.push_back(pit != proc_by_seq.end() ? pit->second : 0);
#else
            frame_proc_us.push_back(index_[slot].process_time_us);
#endif
            written++;
            // Rate-limit the burst so it doesn't starve the spooler (see
            // kFinalizeBytesPerSec). Paced by cumulative bytes so a slow WriteAll
            // naturally shortens the sleep.
            paced_bytes += frame_size_;
            PaceWrite(pace_start, paced_bytes);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        copy_cursor_ = seq + 1;
    }
    if (ok) ok = (fsync(out) == 0);
    close(out);
    if (!ok || written == 0) {
        unlink(raw_tmp.c_str());
        return;
    }
    if (rename(raw_tmp.c_str(), raw_final.c_str()) != 0) {
        LogF("[EventRecorder] ERROR: finalize rename failed: %s", strerror(errno));
        return;
    }
    raw_saved = true;

    // --- 2. Background snapshot taken at the event start ---
    if (!job.bg_image.empty()) {
        std::string bg_tmp = event_dir_ + "/.tmp_" + bg_name;
        int bfd = open(bg_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (bfd >= 0) {
            bg_saved = WriteAll(bfd, job.bg_image.data(), job.bg_image.size());
            if (bg_saved) bg_saved = (fsync(bfd) == 0);
            close(bfd);
            if (bg_saved) {
                bg_saved = (rename(bg_tmp.c_str(), (event_dir_ + "/" + bg_name).c_str()) == 0);
            }
            if (!bg_saved) unlink(bg_tmp.c_str());
        }
    }
  } else {
    LogF("[EventRecorder] %s: json-only (store_raw=%d meta_only=%d) -- no .raw/.bg written",
         base_name, (int)store_raw_, (int)job.meta_only);
  }
#endif // EVENT_RECORDER_SKIP_RAW_STORAGE

    // Raw storage skipped (or otherwise yielded nothing): fall back to the
    // RAM-only analysis snapshots for per-frame timestamps/process-time, so
    // .meta.json's own frame_timestamps_ms/frame_process_time_us/
    // process_time_us_avg/max are populated directly instead of staying
    // empty/zero and forcing a reader to go open the sibling .analysis.jsonl.
    if (frame_ts.empty() && !job.analysis.empty()) {
        frame_ts.reserve(job.analysis.size());
        frame_proc_us.reserve(job.analysis.size());
        for (const FrameAnalysis& fa : job.analysis) {
            frame_ts.push_back(fa.timestamp_ms);
            frame_proc_us.push_back(fa.process_time_us);
        }
        first_ts = frame_ts.front();
        last_ts = frame_ts.back();
        // No .raw was written (json-only), so written/missing weren't computed by
        // the ring loop; derive them from the analysis coverage of the window.
        written = frame_ts.size();
        uint64_t win = (job.last_seq >= job.first_seq) ? (job.last_seq - job.first_seq + 1) : 0;
        missing = (win >= written) ? (win - written) : 0;
    }
    // A queue-full skip saved no window at all.
    if (job.meta_only) { written = 0; missing = 0; }

    // --- 2.5 Per-frame analysis snapshots -> <base>.analysis.jsonl ---
    // Line 1 is a header (grid geometry + window info); every following line
    // is one frame: objects with their blocks / momentum / areas etc., i.e.
    // what the detector saw when it made the fall / bed-exit decision.
    std::string analysis_name = std::string(base_name) + ".analysis.jsonl";
    bool analysis_saved = false;
    if (!job.analysis.empty()) {
        std::string a_tmp = event_dir_ + "/.tmp_" + analysis_name;
        int afd = open(a_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (afd >= 0) {
            bool a_ok = true;
            std::string buf;
            buf.reserve(8192);
            const FrameAnalysis& fr = job.analysis.front();
            AppendF(buf, "{\"type\":\"header\",\"grid_cols\":%d,\"grid_rows\":%d,"
                         "\"block_size\":%d,\"first_seq\":%llu,\"event_seq\":%llu,"
                         "\"last_seq\":%llu,\"frames\":%llu}\n",
                    fr.grid_cols, fr.grid_rows, fr.block_size,
                    (unsigned long long)job.first_seq, (unsigned long long)job.event_seq,
                    (unsigned long long)job.last_seq,
                    (unsigned long long)job.analysis.size());
            a_ok = WriteAll(afd, buf.data(), buf.size());

            for (size_t f = 0; a_ok && f < job.analysis.size(); ++f) {
                const FrameAnalysis& fa = job.analysis[f];
                buf.clear();
                AppendF(buf, "{\"seq\":%llu,\"frame_in_file\":%lld,\"ts\":%llu,"
                             "\"proc_us\":%u,\"total_fg\":%d,\"objects\":[",
                        (unsigned long long)fa.seq,
                        (long long)(fa.seq - job.first_seq),
                        (unsigned long long)fa.timestamp_ms, fa.process_time_us,
                        fa.total_fg_pixels);
                for (size_t o = 0; o < fa.objects.size(); ++o) {
                    const FrameAnalysisObject& ob = fa.objects[o];
                    AppendF(buf, "%s{\"id\":%d,\"cx\":%.2f,\"cy\":%.2f,"
                                 "\"dx\":%.2f,\"dy\":%.2f,\"strength\":%.2f,"
                                 "\"accel\":%.2f,\"pixels\":%d,\"safe_ratio\":%.3f,"
                                 "\"dir_var\":%.3f,\"obs\":%d,\"is_fall\":%d,\"is_bed_exit\":%d,\"fg_area\":%d,\"coasting\":%d,\"blocks\":[",
                            o ? "," : "", ob.id, (double)ob.cx, (double)ob.cy,
                            (double)ob.dx, (double)ob.dy, (double)ob.strength,
                            (double)ob.acceleration, ob.pixel_count,
                            (double)ob.safe_area_ratio, (double)ob.direction_variance,
                            ob.in_observation ? 1 : 0, ob.is_fall ? 1 : 0, ob.is_bed_exit ? 1 : 0, ob.fg_area, ob.is_coasting ? 1 : 0);
                    for (size_t b = 0; b < ob.blocks.size(); ++b) {
                        AppendF(buf, b ? ",%u" : "%u", (unsigned)ob.blocks[b]);
                    }
                    buf += "]}";
                }
                buf += "]}\n";
                a_ok = WriteAll(afd, buf.data(), buf.size());
            }
            if (a_ok) a_ok = (fsync(afd) == 0);
            close(afd);
            if (a_ok) {
                a_ok = (rename(a_tmp.c_str(), (event_dir_ + "/" + analysis_name).c_str()) == 0);
            }
            if (!a_ok) unlink(a_tmp.c_str());
            analysis_saved = a_ok;
        }
        if (!analysis_saved) {
            LogF("[EventRecorder] ERROR: write analysis failed (SD full?): %s : %s",
                 analysis_name.c_str(), strerror(errno));
        }
    }

    // --- 3. Event type / stats from the merged trigger list ---
    bool any_fall = false, any_bed_exit = false;
    float max_conf = 0.0f;
    for (size_t i = 0; i < job.triggers.size(); ++i) {
        if (job.triggers[i].is_fall) any_fall = true;
        if (job.triggers[i].is_bed_exit) any_bed_exit = true;
        if (job.triggers[i].confidence > max_conf) max_conf = job.triggers[i].confidence;
    }
    // Real events win over the self-test marker if both land in one window.
    const char* event_type = (any_fall && any_bed_exit) ? "fall+bed_exit"
                             : (any_fall ? "fall"
                             : (any_bed_exit ? "bed_exit" : "self_test"));

    uint64_t dropped;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        dropped = dropped_frames_;
    }

    // --- 4. Per-event .meta.json sidecar (hand-rolled JSON, flat schema).
    // Built exclusively with snprintf (see AppendF comment above): iostream
    // integer formatting is unreliable when an old exe brings its own
    // libstdc++. ---
    {
        std::string js;
        js.reserve(4096 + frame_ts.size() * 14 + job.triggers.size() * 110);
        js += "{\n";
        if (raw_saved) AppendF(js, "  \"file\": \"%s\",\n", raw_name.c_str());
        else           js += "  \"file\": null,\n";
        if (bg_saved) AppendF(js, "  \"bg_file\": \"%s\",\n", bg_name.c_str());
        else          js += "  \"bg_file\": null,\n";
        if (analysis_saved) {
            AppendF(js, "  \"analysis_file\": \"%s\",\n", analysis_name.c_str());
            AppendF(js, "  \"analysis_frames\": %llu,\n",
                    (unsigned long long)job.analysis.size());
        } else {
            js += "  \"analysis_file\": null,\n";
        }
        AppendF(js, "  \"datetime\": \"%s\",\n", time_human);
        AppendF(js, "  \"event_type\": \"%s\",\n", event_type);
        AppendF(js, "  \"event_frame_index\": %d,\n", event_frame_index);
        AppendF(js, "  \"event_timestamp_ms\": %llu,\n",
                (unsigned long long)(job.triggers.empty() ? 0 : job.triggers.front().timestamp_ms));
        AppendF(js, "  \"width\": %d,\n  \"height\": %d,\n  \"channels\": %d,\n",
                width_, height_, channels_);
        AppendF(js, "  \"frame_size\": %u,\n", frame_size_);
        AppendF(js, "  \"pre_frames\": %llu,\n  \"post_frames\": %llu,\n",
                (unsigned long long)(job.event_seq - job.first_seq),
                (unsigned long long)(job.last_seq - job.event_seq));
        AppendF(js, "  \"total_frames\": %llu,\n  \"missing_frames\": %llu,\n",
                (unsigned long long)written, (unsigned long long)missing);
        AppendF(js, "  \"complete\": %s,\n", job.complete ? "true" : "false");
        AppendF(js, "  \"store_raw\": %s,\n", store_raw_ ? "true" : "false");
        AppendF(js, "  \"skipped\": %s,\n", job.meta_only ? "true" : "false");
        if (job.meta_only) {
            AppendF(js, "  \"skipped_reason\": \"%s\",\n",
                    job.skipped_queue_full ? "queue_full" : "store_raw_off");
            AppendF(js, "  \"pending_jobs_at_skip\": %d,\n", job.pending_at_skip);
        }
        AppendF(js, "  \"ring_dropped_frames\": %llu,\n", (unsigned long long)dropped);
        AppendF(js, "  \"first_timestamp_ms\": %llu,\n  \"last_timestamp_ms\": %llu,\n",
                (unsigned long long)first_ts, (unsigned long long)last_ts);
        js += "  \"bed_region\": [";
        for (size_t i = 0; i < job.bed_region.size(); ++i) {
            AppendF(js, "%s[%d,%d]", i ? "," : "",
                    job.bed_region[i].first, job.bed_region[i].second);
        }
        js += "],\n";

        // --- Config snapshot: exactly what the caller last passed to
        // SetConfig() for each of these types, in effect when this event
        // fired. Purely informational -- EventRecorder never reads these
        // itself. A type the caller never set is written as null rather
        // than a struct of zero-valued defaults, so it is not mistaken for
        // "explicitly configured to 0/false". ---
        js += "  \"config\": {\n";
        if (job.has_motion_cfg) {
            const MotionEstimation_v1& c = job.cfg_motion;
            AppendF(js,
                "    \"motion_estimation_v1\": {\"grid_cols\": %d, \"grid_rows\": %d, "
                "\"block_size\": %d, \"search_range\": %d, \"history_size\": %d, "
                "\"search_mode\": %d, \"block_change_threshold\": %.6f, "
                "\"enable_block_decay\": %s, \"block_decay_frames\": %d, "
                "\"enable_block_dilation\": %s, \"block_dilation_threshold\": %d},\n",
                c.grid_cols, c.grid_rows, c.block_size, c.search_range, c.history_size,
                c.search_mode, c.block_change_threshold,
                c.enable_block_decay ? "true" : "false", c.block_decay_frames,
                c.enable_block_dilation ? "true" : "false", c.block_dilation_threshold);
        } else {
            js += "    \"motion_estimation_v1\": null,\n";
        }
        if (job.has_object_cfg) {
            // Split across several AppendF calls (same reason as fall_detection_v3
            // below): AppendF's buffer is 512 bytes and this struct now also carries
            // the in-frame / post-tracking merge + fg-area + kalman params, so one
            // call would truncate mid-string and corrupt the JSON after it.
            const ObjectExtraction_v1& c = job.cfg_object;
            AppendF(js,
                "    \"object_extraction_v1\": {\"object_extraction_threshold\": %.4f, "
                "\"object_merge_radius\": %d, \"foreground_merge_radius\": %d, "
                "\"tracking_overlap_threshold\": %.4f, \"tracking_mode\": %d, "
                "\"tracking_ttl\": %d, ",
                (double)c.object_extraction_threshold, c.object_merge_radius,
                c.foreground_merge_radius, (double)c.tracking_overlap_threshold,
                c.tracking_mode, c.tracking_ttl);
            AppendF(js,
                "\"merge_overlapping_enable\": %s, \"merge_overlapping_iou\": %.4f, "
                "\"merge_tracked_enable\": %s, \"merge_tracked_overlap\": %.4f, "
                "\"merge_tracked_max_dist\": %.4f, ",
                c.merge_overlapping_enable ? "true" : "false",
                (double)c.merge_overlapping_iou,
                c.merge_tracked_enable ? "true" : "false",
                (double)c.merge_tracked_overlap, (double)c.merge_tracked_max_dist);
            AppendF(js,
                "\"use_fg_area\": %s, \"min_trigger_fg_area\": %d, "
                "\"still_lying_fg_area\": %d, \"use_fg_area_trigger\": %s, "
                "\"enable_kalman_predict\": %s},\n",
                c.use_fg_area ? "true" : "false", c.min_trigger_fg_area,
                c.still_lying_fg_area, c.use_fg_area_trigger ? "true" : "false",
                c.enable_kalman_predict ? "true" : "false");
        } else {
            js += "    \"object_extraction_v1\": null,\n";
        }
        if (job.has_fall_cfg) {
            // Split across several AppendF calls: AppendF's internal buffer
            // (see its definition above) is 512 bytes, and this struct alone
            // has 31 fields -- one single call silently truncates mid-string,
            // corrupting the rest of the JSON document after it.
            const FallDetection_v3& c = job.cfg_fall;
            AppendF(js,
                "    \"fall_detection_v3\": {\"fall_movement_threshold\": %.4f, "
                "\"fall_strong_threshold\": %.4f, \"safe_area_ratio_threshold\": %.4f, "
                "\"fall_acceleration_threshold\": %.4f, \"fall_window_size\": %d, "
                "\"fall_duration\": %d, \"enable_face_detection\": %s, ",
                (double)c.fall_movement_threshold, (double)c.fall_strong_threshold,
                (double)c.safe_area_ratio_threshold, (double)c.fall_acceleration_threshold,
                c.fall_window_size, c.fall_duration,
                c.enable_face_detection ? "true" : "false");
            AppendF(js,
                "\"face_detect_interval_frames\": %d, \"enable_save_bg_mask\": %s, "
                "\"bg_init_start_frame\": %d, \"bg_init_end_frame\": %d, "
                "\"bg_diff_threshold\": %d, \"bg_update_interval_frames\": %d, "
                "\"bg_update_alpha\": %.4f, ",
                c.face_detect_interval_frames, c.enable_save_bg_mask ? "true" : "false",
                c.bg_init_start_frame, c.bg_init_end_frame, c.bg_diff_threshold,
                c.bg_update_interval_frames, (double)c.bg_update_alpha);
            AppendF(js,
                "\"bg_protect_max_frames\": %d, \"bg_protect_min_fg\": %d, ",
                c.bg_protect_max_frames, c.bg_protect_min_fg);
            AppendF(js,
                "\"fall_acceleration_upper_threshold\": %.4f, "
                "\"fall_acceleration_lower_threshold\": %.4f, "
                "\"post_fall_distance_threshold\": %.4f, \"post_fall_check_frames\": %d, "
                "\"enable_bed_exit_verification\": %s, "
                "\"enable_block_shrink_verification\": %s, ",
                (double)c.fall_acceleration_upper_threshold,
                (double)c.fall_acceleration_lower_threshold,
                (double)c.post_fall_distance_threshold, c.post_fall_check_frames,
                c.enable_bed_exit_verification ? "true" : "false",
                c.enable_block_shrink_verification ? "true" : "false");
            AppendF(js,
                "\"bed_update_alpha_multiplier\": %.4f, \"opt_flow_frame_distance\": %d, "
                "\"perspective_point_x\": %d, \"perspective_point_y\": %d, "
                "\"min_trigger_area\": %d, \"bed_pixel_ratio_threshold\": %.4f, "
                "\"momentum_calc_type\": %d, ",
                (double)c.bed_update_alpha_multiplier, c.opt_flow_frame_distance,
                c.perspective_point_x, c.perspective_point_y, c.min_trigger_area,
                (double)c.bed_pixel_ratio_threshold, c.momentum_calc_type);
            AppendF(js,
                "\"enable_post_bed_exit_threshold\": %s, "
                "\"post_bed_exit_threshold_multiplier\": %.4f, "
                "\"projection_use_foreground\": %s, \"enable_edge_drop_filter\": %s, "
                "\"enable_fall_and_bed_exit\": %s, "
                "\"enable_fall_detection\": %s, \"enable_bed_exit_detection\": %s},\n",
                c.enable_post_bed_exit_threshold ? "true" : "false",
                (double)c.post_bed_exit_threshold_multiplier,
                c.projection_use_foreground ? "true" : "false",
                c.enable_edge_drop_filter ? "true" : "false",
                c.enable_fall_and_bed_exit ? "true" : "false",
                c.enable_fall_detection ? "true" : "false",
                c.enable_bed_exit_detection ? "true" : "false");
        } else {
            js += "    \"fall_detection_v3\": null,\n";
        }
        if (job.has_image_cfg) {
            const ImageRelated_v1& c = job.cfg_image;
            AppendF(js,
                "    \"image_related_v1\": {\"expected_frame_interval_ms\": %d, "
                "\"frame_interval_tolerance_ms\": %d, \"enable_draw_bg_noise\": %s, "
                "\"enable_save_images\": %s, ",
                c.expected_frame_interval_ms, c.frame_interval_tolerance_ms,
                c.enable_draw_bg_noise ? "true" : "false",
                c.enable_save_images ? "true" : "false");
            // save_image_path is caller-controlled and unbounded in length;
            // give it its own call (with a defensive %.400s cap) rather than
            // risk overflowing AppendF's 512-byte buffer together with the
            // other fields above.
            AppendF(js, "\"save_image_path\": \"%.400s\"},\n", c.save_image_path.c_str());
        } else {
            js += "    \"image_related_v1\": null,\n";
        }
        AppendF(js,
            "    \"event_recording_v1\": {\"enable\": %s, \"pre_frames\": %d, "
            "\"post_frames\": %d}\n",
            job.event_recording_enabled ? "true" : "false",
            job.event_recording_pre_frames, job.event_recording_post_frames);
        js += "  },\n";
        uint64_t proc_sum = 0;
        uint32_t proc_max = 0;
        for (size_t i = 0; i < frame_proc_us.size(); ++i) {
            proc_sum += frame_proc_us[i];
            if (frame_proc_us[i] > proc_max) proc_max = frame_proc_us[i];
        }
        AppendF(js, "  \"process_time_us_avg\": %llu,\n  \"process_time_us_max\": %u,\n",
                (unsigned long long)(frame_proc_us.empty() ? 0 : proc_sum / frame_proc_us.size()),
                proc_max);
        js += "  \"frame_timestamps_ms\": [";
        for (size_t i = 0; i < frame_ts.size(); ++i) {
            AppendF(js, i ? ",%llu" : "%llu", (unsigned long long)frame_ts[i]);
        }
        js += "],\n  \"frame_process_time_us\": [";
        for (size_t i = 0; i < frame_proc_us.size(); ++i) {
            AppendF(js, i ? ",%u" : "%u", frame_proc_us[i]);
        }
        js += "],\n  \"triggers\": [";
        for (size_t i = 0; i < job.triggers.size(); ++i) {
            const Trigger& t = job.triggers[i];
            const char* ttype = t.is_self_test ? "self_test"
                                : (t.is_fall ? (t.is_bed_exit ? "fall+bed_exit" : "fall") : "bed_exit");
            AppendF(js, "%s\n    {\"frame_index\": %d, \"seq\": %llu, \"timestamp_ms\": %llu,"
                        " \"type\": \"%s\", \"confidence\": %.4f}",
                    i ? "," : "", t.frame_index, (unsigned long long)t.seq,
                    (unsigned long long)t.timestamp_ms, ttype, (double)t.confidence);
        }
        js += "\n  ]\n}\n";

        // tmp + rename so a power cut / full SD never leaves a half-written
        // (unparseable) .meta.json behind.
        std::string meta_path = event_dir_ + "/" + base_name + ".meta.json";
        std::string meta_tmp = event_dir_ + "/.tmp_" + base_name + ".meta.json";
        int mfd = open(meta_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        bool meta_ok = false;
        if (mfd >= 0) {
            meta_ok = WriteAll(mfd, js.data(), js.size());
            if (meta_ok) meta_ok = (fsync(mfd) == 0);
            close(mfd);
            if (meta_ok) meta_ok = (rename(meta_tmp.c_str(), meta_path.c_str()) == 0);
            if (!meta_ok) unlink(meta_tmp.c_str());
        }
        if (!meta_ok) {
            LogF("[EventRecorder] ERROR: write meta failed (SD full?): %s : %s",
                 meta_path.c_str(), strerror(errno));
        }
    }

    // --- 5. Append one line to the global JSONL event log (snprintf only) ---
    {
        std::string line;
        line.reserve(512);
        AppendF(line, "{\"datetime\":\"%s\",", time_human);
        if (raw_saved) AppendF(line, "\"file\":\"%s\",", raw_name.c_str());
        else           line += "\"file\":null,";
        if (bg_saved) AppendF(line, "\"bg_file\":\"%s\",", bg_name.c_str());
        else          line += "\"bg_file\":null,";
        uint64_t proc_sum = 0;
        uint32_t proc_max = 0;
        for (size_t i = 0; i < frame_proc_us.size(); ++i) {
            proc_sum += frame_proc_us[i];
            if (frame_proc_us[i] > proc_max) proc_max = frame_proc_us[i];
        }
        AppendF(line, "\"event_type\":\"%s\",\"first_trigger_frame\":%d,"
                      "\"event_timestamp_ms\":%llu,\"trigger_count\":%llu,"
                      "\"max_confidence\":%.4f,\"total_frames\":%llu,"
                      "\"process_time_us_avg\":%llu,\"process_time_us_max\":%u,"
                      "\"skipped\":%s,\"skipped_reason\":\"%s\","
                      "\"complete\":%s}\n",
                event_type, event_frame_index,
                (unsigned long long)(job.triggers.empty() ? 0 : job.triggers.front().timestamp_ms),
                (unsigned long long)job.triggers.size(),
                (double)max_conf, (unsigned long long)written,
                (unsigned long long)(frame_proc_us.empty() ? 0 : proc_sum / frame_proc_us.size()),
                proc_max,
                job.meta_only ? "true" : "false",
                job.meta_only ? (job.skipped_queue_full ? "queue_full" : "store_raw_off") : "",
                job.complete ? "true" : "false");

        std::string log_path = event_dir_ + "/" + kLogFileName;
        int lfd = open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        bool log_ok = false;
        if (lfd >= 0) {
            log_ok = WriteAll(lfd, line.data(), line.size());
            if (log_ok) log_ok = (fsync(lfd) == 0);
            close(lfd);
        }
        if (!log_ok) {
            LogF("[EventRecorder] ERROR: append %s failed (SD full?): %s",
                 log_path.c_str(), strerror(errno));
        }
    }

    LogF("[EventRecorder]%s%s (%llu frames, type=%s, triggers=%llu)",
         started_by_self_test ? "[SELF-TEST] TEST recording saved: " : " Saved ",
         raw_saved ? raw_final.c_str() : "(json-only, no raw file)",
         (unsigned long long)written, event_type,
         (unsigned long long)job.triggers.size());
}

void EventRecorder::Shutdown() {
    // Safe to call from any thread (Release() / destructor), even while the
    // frame-feeding thread is inside PushFrame: api_mtx_ serializes us behind
    // it, and once shutdown_ is set every later entry point is a no-op, so the
    // ring can never be unmapped under an in-flight memcpy.
    std::lock_guard<std::mutex> api_lk(api_mtx_);
#if EVENT_RECORDER_PC_ANALYSIS
    if (shutdown_) return;   // idempotent
    shutdown_ = true;
    if(hermes_io::enabled()) WritePcAnalysis();
    enabled_ = false;
    return;
#endif
    if (shutdown_ && !writer_running_ && !map_) return;   // idempotent
    shutdown_ = true;

    // Flush an in-flight capture as a partial recording before stopping.
    if (capturing_ && ring_ready_ && !failed_) {
        LogF("[EventRecorder] Shutdown with capture in progress, saving partial event.");
        QueueFinalize(false);
    }
    if (writer_running_) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
#if EVENT_RECORDER_ASYNC_SPOOL
        // Join the spooler FIRST: it drains all remaining queued frames into
        // the ring (advancing spooled_seq_) and then exits on stop_. Only once
        // it is done can the writer's spooled_seq_ wait complete and read a
        // fully-populated window. Both threads only touch mtx_, never api_mtx_,
        // so joining while holding api_mtx_ cannot deadlock.
        if (spooler_running_) {
            if (spooler_.joinable()) spooler_.join();
            spooler_running_ = false;
            cv_.notify_all();   // wake the writer's spooled_seq_ wait if pending
        }
#endif
        // Drains queued finalize jobs; the writer only touches mtx_, never
        // api_mtx_, so joining while holding api_mtx_ cannot deadlock.
        if (writer_.joinable()) writer_.join();
        writer_running_ = false;
    }
    CloseRing();
    enabled_ = false;
    capturing_ = false;
}

#if EVENT_RECORDER_PC_ANALYSIS
// Whole-session sidecar writer (PC accuracy-testing build only). Emits two files
// next to the input .gray: <base>.analysis.json (header + every frame's detector
// snapshot -- the same fields as the edge build's .analysis.jsonl, folded into a
// single JSON document) and <base>.meta.json (geometry / bed / event list). Both
// via tmp-file + rename, like the edge finalize path. Caller holds api_mtx_.
void EventRecorder::WritePcAnalysis() {
    if (pc_output_base_.empty()) {
        LogF("[EventRecorder] PC analysis: no output base set, nothing written.");
        return;
    }

    int gc = 0, gr = 0, bs = 0;
    if (!pc_frames_.empty()) {
        gc = pc_frames_.front().grid_cols;
        gr = pc_frames_.front().grid_rows;
        bs = pc_frames_.front().block_size;
    }

    // Shared JSON fragments: bed_points + events (used by both files).
    std::string bed_js = "[";
    for (size_t i = 0; i < bed_region_.size(); ++i) {
        AppendF(bed_js, "%s[%d,%d]", i ? "," : "",
                bed_region_[i].first, bed_region_[i].second);
    }
    bed_js += "]";

    std::string ev_js = "[";
    for (size_t i = 0; i < pc_events_.size(); ++i) {
        AppendF(ev_js, "%s{\"frame_index\":%d,\"type\":\"%s\",\"confidence\":%.4f}",
                i ? "," : "", pc_events_[i].frame_index,
                pc_events_[i].type.c_str(), (double)pc_events_[i].confidence);
    }
    ev_js += "]";

    auto write_file = [](const std::string& path, const std::string& body) -> bool {
        std::string tmp = path + ".tmp";
        int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        bool ok = WriteAll(fd, body.data(), body.size());
        if (ok) ok = (fsync(fd) == 0);
        close(fd);
        if (ok) ok = (rename(tmp.c_str(), path.c_str()) == 0);
        if (!ok) unlink(tmp.c_str());
        return ok;
    };

    // --- <base>.analysis.json ---
    std::string a;
    a.reserve(1 << 20);
    AppendF(a, "{\n  \"width\": %d,\n  \"height\": %d,\n  \"channels\": %d,\n",
            pc_w_, pc_h_, pc_ch_);
    AppendF(a, "  \"grid_cols\": %d,\n  \"grid_rows\": %d,\n  \"block_size\": %d,\n",
            gc, gr, bs);
    // bed_js / ev_js can exceed AppendF's 512-byte buffer, so append directly.
    a += "  \"bed_points\": "; a += bed_js; a += ",\n";
    AppendF(a, "  \"total_frames\": %llu,\n", (unsigned long long)pc_frames_.size());
    a += "  \"events\": "; a += ev_js; a += ",\n";
    a += "  \"frames\": [\n";
    for (size_t f = 0; f < pc_frames_.size(); ++f) {
        const FrameAnalysis& fa = pc_frames_[f];
        AppendF(a, "    {\"seq\":%llu,\"ts\":%llu,\"proc_us\":%u,\"total_fg\":%d,\"objects\":[",
                (unsigned long long)fa.seq, (unsigned long long)fa.timestamp_ms,
                fa.process_time_us, fa.total_fg_pixels);
        for (size_t o = 0; o < fa.objects.size(); ++o) {
            const FrameAnalysisObject& ob = fa.objects[o];
            AppendF(a, "%s{\"id\":%d,\"cx\":%.2f,\"cy\":%.2f,\"dx\":%.2f,\"dy\":%.2f,"
                       "\"strength\":%.2f,\"accel\":%.2f,\"pixels\":%d,\"safe_ratio\":%.3f,"
                       "\"dir_var\":%.3f,\"obs\":%d,\"is_fall\":%d,\"is_bed_exit\":%d,\"fg_area\":%d,\"coasting\":%d,\"blocks\":[",
                    o ? "," : "", ob.id, (double)ob.cx, (double)ob.cy,
                    (double)ob.dx, (double)ob.dy, (double)ob.strength,
                    (double)ob.acceleration, ob.pixel_count,
                    (double)ob.safe_area_ratio, (double)ob.direction_variance,
                    ob.in_observation ? 1 : 0, ob.is_fall ? 1 : 0, ob.is_bed_exit ? 1 : 0, ob.fg_area, ob.is_coasting ? 1 : 0);
            for (size_t b = 0; b < ob.blocks.size(); ++b) {
                AppendF(a, b ? ",%u" : "%u", (unsigned)ob.blocks[b]);
            }
            a += "]}";
        }
        AppendF(a, "]}%s\n", (f + 1 < pc_frames_.size()) ? "," : "");
    }
    a += "  ]\n}\n";

    std::string analysis_path = pc_output_base_ + ".analysis.json";
    bool a_ok = write_file(analysis_path, a);

    // --- <base>.meta.json (geometry / bed / event list) ---
    std::string m;
    AppendF(m, "{\n  \"width\": %d,\n  \"height\": %d,\n  \"channels\": %d,\n",
            pc_w_, pc_h_, pc_ch_);
    AppendF(m, "  \"grid_cols\": %d,\n  \"grid_rows\": %d,\n  \"block_size\": %d,\n",
            gc, gr, bs);
    m += "  \"bed_points\": "; m += bed_js; m += ",\n";
    AppendF(m, "  \"total_frames\": %llu,\n", (unsigned long long)pc_frames_.size());
    AppendF(m, "  \"analysis_file\": \"%s.analysis.json\",\n", pc_output_base_.c_str());
    m += "  \"events\": "; m += ev_js; m += "\n}\n";

    std::string meta_path = pc_output_base_ + ".meta.json";
    bool m_ok = write_file(meta_path, m);

    LogF("[EventRecorder] PC analysis written: %s (frames=%llu, events=%llu) [analysis:%s meta:%s]",
         pc_output_base_.c_str(), (unsigned long long)pc_frames_.size(),
         (unsigned long long)pc_events_.size(), a_ok ? "ok" : "FAIL", m_ok ? "ok" : "FAIL");
}
#endif // EVENT_RECORDER_PC_ANALYSIS

} // namespace VisionSDK
