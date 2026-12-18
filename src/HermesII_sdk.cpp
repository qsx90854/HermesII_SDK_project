#include "file_output_policy.h"
#include "HermesII_sdk.h"
#include "ai/model_runner.h"
#include "fusion/image_fusion.h"
#include "fall/fall_detector.h"
#include "event_recorder.h"
#if EVENT_RECORDER_CHUNK_BACKEND
#include "event_recorder_chunk.h"   // chunk-storage backend (opt-in, see typedef below)
#endif
#include "Image.h"
#include <iostream>
#include <fstream>
#include <ctime>
#include <chrono>
#include <thread>
#include <cstring>
#include <cstddef>  // offsetof — for ABI-safe partial config copy (see SetConfig)
#include <cstdlib>  // getenv/atoi (stress mode)
#include <cstdio>
#include <cstdint>
#include <sys/syscall.h>
#include <unistd.h>

// Note: Do not wrap entire file in namespace VisionSDK
// to avoid "VisionSDK::VisionSDK::" confusion if using prefix.

namespace {
    // Kernel thread id (matches gdb "LWP"), used only for diagnostics.
    long CurrentTid() { return (long)syscall(SYS_gettid); }
    // Rate limit for repeated diagnostics: first 10, then every 100th.
    bool LogOften(uint64_t n) { return n <= 10 || n % 100 == 0; }
}

namespace VisionSDK {
    // Event-recorder backend selection. Default: the mmap-ring EventRecorder.
    // Build with -DEVENT_RECORDER_CHUNK_BACKEND=1 to swap in the chunk-storage
    // backend (event_recorder_chunk.*) instead -- same public interface, and both
    // share EventRecorder::FrameAnalysis so the analysis glue below is unchanged.
#if EVENT_RECORDER_CHUNK_BACKEND
    using ActiveEventRecorder = EventRecorderChunk;
#else
    using ActiveEventRecorder = EventRecorder;
#endif

    // Define Impl inside namespace
    class VisionSDK::Impl {
    public:
        ModelRunner model_runner;
        ImageFusion image_fusion;
        FallDetector fall_detector;

        InternalConfig config;
        bool initialized=false, background_configured=false;
        BackgroundControl_v1 background_config;
        
        // Shared Memory Input
        unsigned char* input_buffer = nullptr;
        int input_width = 0;
        int input_height = 0;
        int input_channels = 0;
        uint64_t input_timestamp = 0;
        uint32_t last_detect_time_us = 0;

        // Internal Deep Copy Buffer
        std::vector<unsigned char> internal_input_copy;

        // Stored fusion params (for MapROI)
        FusionParams stored_fusion_params;
        bool has_stored_fusion_params = false;

        // Event-triggered raw frame recording (mmap ring, or chunk backend)
        ActiveEventRecorder event_recorder;
        VisionSDKCallback user_callback;
        bool internal_callback_registered = false;

        // Recorder self-test: 處理超過 kSelfTestTriggerFrame 幀之後,發出一次
        // 合成事件來驗證整條 trigger/save 管線;之後恢復正常事件邏輯。
        //
        // 2026-08-28: 預設由「強制開啟」改為關閉,改用 sdk.ini 的
        // event_record_self_test=1 開啟(回到原本設計的意圖)。原因:chunk 後端
        // 的事件是靠 retention 永久釘住 chunk 檔的,所以「每次開機都自動錄一次」
        // 等於每重開一次機就永久佔用一段 pre+post 的空間,而 RunGc() 只回收
        // 當前 session、跨 session 沒人清 => 板子當掉->重上電的循環會單調累積。
        // 這是 bring-up 期間的除錯開關,不該是生產預設值。
        static const uint64_t kSelfTestTriggerFrame = 300;
        bool event_record_self_test = false;
        bool self_test_triggered = false;
        uint64_t recorder_frame_count = 0;

        // Stress mode: fire a synthetic (self-test) event every N frames so the
        // recorder can be load-tested WITHOUT physically triggering real falls.
        // Driven by the env var HERMES_STRESS_INTERVAL (frames between triggers;
        // unset/0 = off), read once on the first ProcessNextFrame. Board usage:
        //   HERMES_STRESS_INTERVAL=200 ./mediad
        // (env var, not a config field, so mediad needs no change and there is
        // no EventRecording_v1 ABI change.)
        int stress_interval_ = 0;
        bool stress_read_ = false;

        // ---- Input diagnostics (v2.1.1) ----
        // SetInputMemory() timestamps must be monotonic milliseconds and all SDK calls
        // must come from one thread. Violations broke person-aware BG updates and
        // (with thread hopping) aborted mediad, so they are reported on stdout,
        // rate-limited, plus a summary every 300 frames.
        long init_tid = 0, last_tid = 0;
        uint64_t diag_frames = 0, diag_last_ts = 0;
        uint64_t ts_backward = 0, ts_gaps = 0, thread_changes = 0, api_errors = 0;
        uint64_t win_count = 0, win_min = UINT64_MAX, win_max = 0, win_sum = 0;
        int big_gap_run = 0;
        bool unit_hint_printed = false;

        void DiagnoseInput(int w, int h, int ch, uint64_t ts) {
            const long tid = CurrentTid();
            bool printed = false;
            if (diag_frames == 0) {
                std::printf("[SDK][Input] first frame %dx%dx%d ts=%llu, thread tid=%ld (Init tid=%ld)\n",
                            w, h, ch, (unsigned long long)ts, tid, init_tid);
                printed = true;
            } else {
                if (tid != last_tid && LogOften(++thread_changes)) {
                    std::printf("[SDK][Thread] ProcessNextFrame on tid=%ld (previous %ld, Init %ld), change #%llu"
                                " -- call all SDK APIs from one thread\n",
                                tid, last_tid, init_tid, (unsigned long long)thread_changes);
                    printed = true;
                }
                if (ts <= diag_last_ts) {
                    big_gap_run = 0;
                    if (LogOften(++ts_backward)) {
                        std::printf("[SDK][TS] timestamp not increasing: ts=%llu last=%llu (#%llu)\n",
                                    (unsigned long long)ts, (unsigned long long)diag_last_ts, (unsigned long long)ts_backward);
                        printed = true;
                    }
                } else {
                    const uint64_t d = ts - diag_last_ts;
                    if (diag_frames < 5) {
                        std::printf("[SDK][TS] frame %llu ts=%llu delta=%llu ms\n",
                                    (unsigned long long)diag_frames, (unsigned long long)ts, (unsigned long long)d);
                        printed = true;
                    }
                    ++win_count; win_sum += d;
                    if (d < win_min) win_min = d;
                    if (d > win_max) win_max = d;
                    if (d > 1000) {
                        big_gap_run = (d >= 10000) ? big_gap_run + 1 : 0;
                        if (LogOften(++ts_gaps)) {
                            std::printf("[SDK][TS] timestamp gap %llu ms > 1000 (ts=%llu last=%llu, #%llu)\n",
                                        (unsigned long long)d, (unsigned long long)ts, (unsigned long long)diag_last_ts,
                                        (unsigned long long)ts_gaps);
                            printed = true;
                        }
                        if (big_gap_run >= 5 && !unit_hint_printed) {
                            unit_hint_printed = true;
                            std::printf("[SDK][TS] WARNING: %d consecutive frame intervals >= 10000 -- timestamps look like"
                                        " microseconds; SetInputMemory() expects milliseconds\n", big_gap_run);
                            printed = true;
                        }
                    } else {
                        big_gap_run = 0;
                    }
                }
            }
            if (win_count >= 300) {
                std::printf("[SDK][TS] last %llu intervals: min/avg/max = %llu/%llu/%llu ms; totals: non-increasing=%llu,"
                            " gaps>1000ms=%llu, thread changes=%llu\n",
                            (unsigned long long)win_count, (unsigned long long)win_min,
                            (unsigned long long)(win_sum / win_count), (unsigned long long)win_max,
                            (unsigned long long)ts_backward, (unsigned long long)ts_gaps, (unsigned long long)thread_changes);
                win_count = 0; win_sum = 0; win_max = 0; win_min = UINT64_MAX;
                printed = true;
            }
            last_tid = tid; diag_last_ts = ts; ++diag_frames;
            if (printed) std::fflush(stdout);
        }

        // Reports an exception caught at the public API boundary (rate-limited).
        void ReportApiError(const char* api, const char* what) {
            if (LogOften(++api_errors)) {
                std::printf("[SDK][ERROR] %s failed: %s (error #%llu, tid=%ld)\n",
                            api, what, (unsigned long long)api_errors, CurrentTid());
                std::fflush(stdout);
            }
        }

        // FallDetector fires events synchronously inside Detect(). This wrapper
        // feeds fall / bed-exit events into the recorder before forwarding them
        // to the user's callback. Idempotent: SetConfig(EventRecording_v1) and
        // RegisterVisionSDKCallback may arrive in any order.
        static void EnsureInternalCallback(Impl* impl) {
            if (impl->internal_callback_registered) return;
            impl->internal_callback_registered = true;
            impl->fall_detector.RegisterCallback([impl](const VisionSDKEvent& e) {
                // v2.1.1: gated by the recorder's own on/off (EventRecording_v1.enable),
                // not by hermes_io -- event recording is allowed in production builds.
                if (impl->event_recorder.IsActive() && (e.is_fall_detected || e.is_bed_exit)) {
                    std::vector<uint8_t> bg;
                    if (!impl->event_recorder.IsCapturing()) {
                        // Only the first trigger of a capture needs the background.
                        impl->fall_detector.GetBackgroundImage(bg);
                    }
                    impl->event_recorder.OnEvent(e, std::move(bg));
                }
                if (impl->user_callback) impl->user_callback(e);
            });
        }
    };
}

using namespace VisionSDK;

// Constructor/Destructor
VisionSDK::VisionSDK::VisionSDK() : pImpl(std::unique_ptr<Impl>(new Impl())) {}
VisionSDK::VisionSDK::~VisionSDK() = default;

#define VISION_SDK_VERSION_INTERNAL "2.1.2"

const char* VisionSDK::VisionSDK::GetVersion() {
    return VISION_SDK_VERSION_INTERNAL;
}

StatusCode VisionSDK::VisionSDK::Init(const std::string& model_path, int num_threads) {
    try {
    if(pImpl->initialized) return StatusCode::ERROR_INVALID_INPUT;
    pImpl->init_tid = CurrentTid();
    std::printf("[SDK] HermesII SDK v%s Init on thread tid=%ld (all SDK calls must use this thread)\n", VISION_SDK_VERSION_INTERNAL, pImpl->init_tid);
    std::fflush(stdout);
    // ---- [sdk.ini] Read debug logging config ----
    {
        bool save_txt = false;
        std::ifstream ini_file("sdk.ini");
        if (ini_file.is_open()) {
            std::string line;
            while (std::getline(ini_file, line)) {
                // Strip spaces around '='
                auto pos = line.find('=');
                if (pos != std::string::npos) {
                    std::string key = line.substr(0, pos);
                    std::string val = line.substr(pos + 1);
                    // Trim whitespace
                    key.erase(0, key.find_first_not_of(" \t\r\n"));
                    key.erase(key.find_last_not_of(" \t\r\n") + 1);
                    val.erase(0, val.find_first_not_of(" \t\r\n"));
                    val.erase(val.find_last_not_of(" \t\r\n") + 1);
                    if (key == "save_txt" && val == "1") {
                        save_txt = true;
                    }
                    if (key == "only_save_raw" && val == "1") {
                        pImpl->config.only_save_raw = true;
                    }
                    if (key == "event_record_self_test" && val == "1") {
                        pImpl->event_record_self_test = true;
                    }
                }
            }
            ini_file.close();
            std::cout << "[SDK] sdk.ini loaded. save_txt=" << (int)save_txt 
                      << " only_save_raw=" << (int)pImpl->config.only_save_raw
                      << " event_record_self_test=" << (int)pImpl->event_record_self_test << std::endl;
        } else {
            std::cout << "[SDK] sdk.ini not found, debug logging disabled." << std::endl;
        }

        if (hermes_io::enabled() && save_txt) {
            // Build timestamped filename: sdk_fall_debug_YYYYMMDD_HHMMSS.txt
            std::time_t now = std::time(nullptr);
            char timebuf[32];
            std::strftime(timebuf, sizeof(timebuf), "%Y%m%d_%H%M%S", std::localtime(&now));
            std::string log_path = std::string("sdk_fall_debug_") + timebuf + ".txt";
            pImpl->fall_detector.EnableDebugLog(log_path);
        }
    }
    // ---- [sdk.ini] end ----

    pImpl->config.model_path = model_path;
    pImpl->config.num_threads = num_threads;
    
    if (!pImpl->model_runner.Init(model_path)) {
       // Warning
    }
    
    if(!hermes_io::enabled()) {
        pImpl->config.only_save_raw=false;
        pImpl->config.enable_save_images=false;
        pImpl->config.enable_save_bg_mask=false;
        pImpl->event_record_self_test=false;
    }
    // ---- [PARAM-DUMP] BackgroundControl (v2.1.2) ----
    // SetConfig(BackgroundControl_v1) returns before the InternalConfig dump, so
    // print the values actually handed to the detector here, once, at Init.
    if(pImpl->background_configured) {
        const auto& b=pImpl->background_config;
        std::printf("[PARAM-DUMP] ===== BackgroundControl_v1 (set by caller) =====\n");
        std::printf("[PARAM-DUMP]  enable_bg_stability               = %u\n", b.enable_bg_stability);
        std::printf("[PARAM-DUMP]  bg_stability_window_ms            = %u\n", b.bg_stability_window_ms);
        std::printf("[PARAM-DUMP]  enable_yolo                       = %u\n", b.enable_yolo);
        std::printf("[PARAM-DUMP]  yolo_model_path                   = %s\n", b.yolo_model_path);
    } else {
        std::printf("[PARAM-DUMP] ===== BackgroundControl_v1 NOT set by caller: "
                    "bg_stability/yolo follow HERMES_* environment (default off) =====\n");
    }
    std::printf("[PARAM-DUMP] ==========================================\n");
    std::fflush(stdout);
    const auto background_result=pImpl->fall_detector.ConfigureBackground(
        pImpl->background_configured?&pImpl->background_config:nullptr);
    if(background_result!=StatusCode::OK) return background_result;
    // Pass merged config to FallDetector
    pImpl->fall_detector.SetConfig(pImpl->config);

    // Hook the recorder into the detector even if the caller never registers a
    // callback. Recording itself stays OFF until SetConfig(EventRecording_v1)
    // with enable=true (v2.1.1: off by default, system integrator decides).
    Impl::EnsureInternalCallback(pImpl.get());

    if (pImpl->event_record_self_test) {
        std::cout << "[SDK][SELF-TEST] Event recording self-test ENABLED via sdk.ini: "
                  << "one TEST recording will start automatically after "
                  << Impl::kSelfTestTriggerFrame << " frames. "
                  << "Test files are named evt_selftest_* / event_type=self_test. "
                  << "Normal fall/bed-exit recording continues afterwards." << std::endl;
    }

    pImpl->initialized=true;
    std::cout << "VisionSDK Initialized." << std::endl;
    return StatusCode::OK;
    } catch(const std::exception& error) {
        std::cerr << "SDK initialization failed: " << error.what() << std::endl;
        try { pImpl->fall_detector.Release(); } catch(...) {}
        pImpl->initialized=false;
        return StatusCode::ERROR_INIT_FAILED;
    }
}

StatusCode VisionSDK::VisionSDK::Release() {
    // Exceptions must not escape the public API (v2.1.1).
    try {
    pImpl->event_recorder.Shutdown(); // flush pending event recording first
    pImpl->fall_detector.Release();
    pImpl->initialized=false;
    pImpl->input_buffer=nullptr;
    std::cout << "VisionSDK Released." << std::endl;
    return StatusCode::OK;
    } catch(const std::exception& e) {
        pImpl->ReportApiError("Release", e.what());
    } catch(...) {
        pImpl->ReportApiError("Release", "unknown exception");
    }
    pImpl->initialized=false;
    pImpl->input_buffer=nullptr;
    return StatusCode::ERROR_INIT_FAILED;
}

StatusCode VisionSDK::VisionSDK::SetConfig(const void* config) {
    // Exceptions must not escape the public API (v2.1.1).
    try {
    if (!config) return StatusCode::ERROR_INVALID_INPUT;

    // Use ConfigHeader to identify type and version
    const ConfigHeader* header = static_cast<const ConfigHeader*>(config);
    
    // v1 = original caller (e.g. old mediad); v2 = caller that also carries the
    // appended new fields. Both are accepted; per-case reads gate the new fields
    // on version >= 2 so a v1 caller never reads past its (shorter) struct.
    // v3 (v2.1.1) = FallDetection_v3 caller that also carries enable_fall_detection /
    // enable_bed_exit_detection; only FallDetection_v3 defines a v3 layout.
    const bool fall_v3 = (header->type == ConfigType::FallDetection_v3 && header->version == 3);
    if (header->version != 1 && header->version != 2 && !fall_v3) {
        std::cerr << "Error: Unsupported config version: " << header->version << std::endl;
        return StatusCode::ERROR_INVALID_INPUT;
    }

    switch (header->type) {
        case ConfigType::BackgroundControl_v1: {
            const auto* c=static_cast<const BackgroundControl_v1*>(config);
            if(pImpl->initialized || header->version!=1 || c->struct_size!=sizeof(*c) ||
               c->enable_bg_stability>1 || c->enable_yolo>1 ||
               c->bg_stability_window_ms<100 || c->bg_stability_window_ms>600000 ||
               !std::memchr(c->yolo_model_path,0,sizeof(c->yolo_model_path)) ||
               (c->enable_yolo && !c->yolo_model_path[0])) return StatusCode::ERROR_INVALID_INPUT;
            pImpl->background_config=*c;
            pImpl->background_configured=true;
            return StatusCode::OK;
        }

        case ConfigType::MotionEstimation_v1: {
            const auto* c = static_cast<const MotionEstimation_v1*>(config);
            pImpl->config.grid_cols = c->grid_cols;
            pImpl->config.grid_rows = c->grid_rows;
            pImpl->config.block_size = c->block_size;
            pImpl->config.search_range = c->search_range;
            pImpl->config.history_size = 2;//c->history_size;
            pImpl->config.search_mode = c->search_mode;
            pImpl->config.block_change_threshold = c->block_change_threshold;
            pImpl->config.enable_block_decay = c->enable_block_decay;
            pImpl->config.block_decay_frames = c->block_decay_frames;
            pImpl->config.enable_block_dilation = c->enable_block_dilation;
            pImpl->config.block_dilation_threshold = c->block_dilation_threshold;
            pImpl->event_recorder.SetMotionConfig(*c);
            break;
        }
        case ConfigType::ObjectExtraction_v1: {
            const auto* c = static_cast<const ObjectExtraction_v1*>(config);
            pImpl->config.object_extraction_threshold = c->object_extraction_threshold;
            pImpl->config.object_merge_radius = c->object_merge_radius;
            pImpl->config.foreground_merge_radius = c->foreground_merge_radius; // NEW
            pImpl->config.tracking_overlap_threshold = c->tracking_overlap_threshold;
            pImpl->config.tracking_mode = c->tracking_mode;
            pImpl->config.tracking_ttl = c->tracking_ttl; // NEW
            if (pImpl->config.tracking_ttl <= 0) pImpl->config.tracking_ttl = 1000; // Force default if user passed 0
            // Fields below were APPENDED to ObjectExtraction_v1. An older caller (compiled
            // against the pre-append struct, header.version < 2) does not carry them, so
            // reading c->... would read past its struct (garbage). Only read them from
            // version>=2 callers; older callers keep the InternalConfig defaults.
            if (c->header.version >= 2) {
                pImpl->config.merge_overlapping_enable = c->merge_overlapping_enable;
                pImpl->config.merge_overlapping_iou = c->merge_overlapping_iou;
                pImpl->config.merge_tracked_enable = c->merge_tracked_enable;
                pImpl->config.merge_tracked_overlap = c->merge_tracked_overlap;
                pImpl->config.merge_tracked_max_dist = c->merge_tracked_max_dist;
                pImpl->config.use_fg_area = c->use_fg_area;
                pImpl->config.min_trigger_fg_area = c->min_trigger_fg_area;
                pImpl->config.still_lying_fg_area = c->still_lying_fg_area;
                pImpl->config.use_fg_area_trigger = c->use_fg_area_trigger;
                pImpl->config.enable_kalman_predict = c->enable_kalman_predict;
            }
            // Hand the recorder something it can copy in full without over-reading.
            // SetObjectConfig does `cfg_object_ = c`, a whole-struct copy; for a v1
            // caller c ends before the appended fields, so copying *c would read past
            // it. Build a full-size local, memcpy only the pre-append prefix (exactly
            // the fields SetConfig already reads unconditionally above) from c, leave
            // the appended tail at defaults, and pass that.
            if (c->header.version >= 2) {
                pImpl->event_recorder.SetObjectConfig(*c);
            } else {
                ObjectExtraction_v1 safe{};
                std::memcpy(&safe, c, offsetof(ObjectExtraction_v1, merge_overlapping_enable));
                pImpl->event_recorder.SetObjectConfig(safe);
            }
            break;
        }
        case ConfigType::FallDetection_v1: {
            const auto* c = static_cast<const FallDetection_v1*>(config);
            pImpl->config.fall_movement_threshold = c->fall_movement_threshold;
            pImpl->config.fall_strong_threshold = c->fall_strong_threshold;
            pImpl->config.safe_area_ratio_threshold = c->safe_area_ratio_threshold;
            pImpl->config.fall_acceleration_threshold = c->fall_acceleration_threshold;
            pImpl->config.fall_window_size = c->fall_window_size;
            pImpl->config.fall_duration = c->fall_duration;
            pImpl->config.enable_face_detection = true; // V1 defaults to true
            break;
        }
        case ConfigType::FallDetection_v2: {
            const auto* c = static_cast<const FallDetection_v2*>(config);
            pImpl->config.fall_movement_threshold = c->fall_movement_threshold;
            pImpl->config.fall_strong_threshold = c->fall_strong_threshold;
            pImpl->config.safe_area_ratio_threshold = c->safe_area_ratio_threshold;
            pImpl->config.fall_acceleration_threshold = c->fall_acceleration_threshold;
            pImpl->config.fall_window_size = c->fall_window_size;
            pImpl->config.fall_duration = c->fall_duration;
            pImpl->config.enable_face_detection = c->enable_face_detection;
            break;
        }
        case ConfigType::FallDetection_v3: {
            const auto* c = static_cast<const FallDetection_v3*>(config);
            pImpl->config.fall_movement_threshold = c->fall_movement_threshold;
            pImpl->config.fall_strong_threshold = c->fall_strong_threshold;
            pImpl->config.safe_area_ratio_threshold = c->safe_area_ratio_threshold;
            pImpl->config.fall_acceleration_threshold = c->fall_acceleration_threshold;
            pImpl->config.fall_window_size = c->fall_window_size;
            pImpl->config.fall_duration = c->fall_duration;
            // WORKAROUND (2026-07-24): force face detection OFF regardless of what
            // the caller (mediad) requests. mediad runs with enable_face_detection=1,
            // and the NPU/face-detection thread (media.hermes_np) segfaults early
            // with a corrupt stack (NULL-ptr memcpy in libc) -- a pre-existing NPU
            // memory-corruption issue unrelated to the event-recording/storage work.
            // Disabling per-frame face detection here lets mediad run stably so the
            // SD-storage timestamp-gap testing can proceed. Revisit the NPU crash
            // separately; to restore, change the line below back to
            // = c->enable_face_detection.
            pImpl->config.enable_face_detection = c->enable_face_detection;
            pImpl->config.face_detect_interval_frames = (c->face_detect_interval_frames > 0) ? c->face_detect_interval_frames : 30;
            pImpl->config.bg_update_interval_frames = 12;//c->bg_update_interval_frames; //orig is 8
            pImpl->config.bg_update_alpha = 0.08;//c->bg_update_alpha; // orig is 0.1
            if (c->header.version >= 2) {   // appended fields: only read from new callers
                pImpl->config.bg_protect_max_frames = c->bg_protect_max_frames;
                pImpl->config.bg_protect_min_fg = c->bg_protect_min_fg;
            }
            pImpl->config.enable_save_bg_mask = c->enable_save_bg_mask;
            pImpl->config.bg_init_start_frame = c->bg_init_start_frame;
            pImpl->config.bg_init_end_frame = c->bg_init_end_frame;
            pImpl->config.bg_diff_threshold = 18;//c->bg_diff_threshold; //18 up
            pImpl->config.fall_acceleration_upper_threshold = c->fall_acceleration_upper_threshold;
            pImpl->config.fall_acceleration_lower_threshold = c->fall_acceleration_lower_threshold;
            pImpl->config.post_fall_distance_threshold = c->post_fall_distance_threshold;
            pImpl->config.post_fall_check_frames = c->post_fall_check_frames;
            pImpl->config.enable_bed_exit_verification = c->enable_bed_exit_verification; // NEW
            pImpl->config.enable_block_shrink_verification = c->enable_block_shrink_verification; // NEW
            pImpl->config.opt_flow_frame_distance = c->opt_flow_frame_distance;
            pImpl->config.perspective_point_x = c->perspective_point_x;
            pImpl->config.perspective_point_y = c->perspective_point_y;
            pImpl->config.min_trigger_area = c->min_trigger_area;
            pImpl->config.bed_update_alpha_multiplier = c->bed_update_alpha_multiplier; // NEW
            pImpl->config.bed_pixel_ratio_threshold = c->bed_pixel_ratio_threshold; // NEW
            pImpl->config.momentum_calc_type = c->momentum_calc_type;
            pImpl->config.enable_post_bed_exit_threshold = c->enable_post_bed_exit_threshold;
            pImpl->config.post_bed_exit_threshold_multiplier = c->post_bed_exit_threshold_multiplier;
            pImpl->config.projection_use_foreground = c->projection_use_foreground;
            pImpl->config.enable_edge_drop_filter = c->enable_edge_drop_filter; // NEW
            pImpl->config.enable_fall_and_bed_exit = c->enable_fall_and_bed_exit; // NEW
            // v2.1.1: separate fall / bed-exit switches, appended at the struct end.
            // Older (v1/v2) callers don't carry them -> both on (master switch only).
            if (c->header.version >= 3) {
                pImpl->config.enable_fall_detection = c->enable_fall_detection;
                pImpl->config.enable_bed_exit_detection = c->enable_bed_exit_detection;
            } else {
                pImpl->config.enable_fall_detection = true;
                pImpl->config.enable_bed_exit_detection = true;
            }
            // Same ABI-safe copy as ObjectExtraction: fields are appended, so an older
            // caller's struct ends earlier (v1: before bg_protect_max_frames, v2: before
            // enable_fall_detection). Copy only the prefix it actually carries.
            if (c->header.version >= 3) {
                pImpl->event_recorder.SetFallConfig(*c);
            } else {
                FallDetection_v3 safe{};
                std::memcpy(&safe, c, c->header.version >= 2
                                          ? offsetof(FallDetection_v3, enable_fall_detection)
                                          : offsetof(FallDetection_v3, bg_protect_max_frames));
                pImpl->event_recorder.SetFallConfig(safe);
            }
            break;
        }
        case ConfigType::BedExitDetection_v1: {
            const auto* c = static_cast<const BedExitDetection_v1*>(config);
            pImpl->config.bed_exit_history_len = c->bed_exit_history_len;
            pImpl->config.bed_exit_min_inside_ratio = c->bed_exit_min_inside_ratio;
            pImpl->config.bed_exit_min_outside_ratio = c->bed_exit_min_outside_ratio;
            break;
        }
        case ConfigType::ImageRelated_v1: {
            const auto* c = static_cast<const ImageRelated_v1*>(config);
            pImpl->config.expected_frame_interval_ms = c->expected_frame_interval_ms;
            pImpl->config.frame_interval_tolerance_ms = c->frame_interval_tolerance_ms;
            pImpl->config.enable_draw_bg_noise = c->enable_draw_bg_noise;
            pImpl->config.enable_save_images = c->enable_save_images;
            pImpl->config.save_image_path = c->save_image_path;
            pImpl->event_recorder.SetImageConfig(*c);
            break;
        }
        case ConfigType::EventRecording_v1: {
            const auto* c = static_cast<const EventRecording_v1*>(config);
            if (c->header.version >= 2)   // pc_output_base is appended; only read from new callers
                if(hermes_io::enabled()) pImpl->event_recorder.SetPcOutputBase(c->pc_output_base);
            // v2.1.1: honor the caller's enable (was hard-wired to false on 2026-09-15).
            // The system integrator decides; production builds may record events.
            pImpl->event_recorder.Configure(c->enable, c->pre_frames, c->post_frames, c->store_raw);
            if (c->enable) Impl::EnsureInternalCallback(pImpl.get());
            // Recorder is independent of InternalConfig; nothing to merge.
            return StatusCode::OK;
        }
        default:
            return StatusCode::ERROR_INVALID_INPUT;
    }

    // Update FallDetector with new merged config
    if(pImpl->initialized) pImpl->fall_detector.SetConfig(pImpl->config);

    // ---- [PARAM-DUMP] Print all config after each SetConfig call ----
    const InternalConfig& cfg = pImpl->config;
    printf("[PARAM-DUMP] ===== InternalConfig (type=%d) =====\n", (int)header->type);
    // General
    printf("[PARAM-DUMP]  model_path                        = %s\n", cfg.model_path.c_str());
    printf("[PARAM-DUMP]  num_threads                       = %d\n", cfg.num_threads);
    printf("[PARAM-DUMP]  confidence_threshold              = %.4f\n", cfg.confidence_threshold);
    // Image Related
    printf("[PARAM-DUMP]  expected_frame_interval_ms        = %d\n", cfg.expected_frame_interval_ms);
    printf("[PARAM-DUMP]  frame_interval_tolerance_ms       = %d\n", cfg.frame_interval_tolerance_ms);
    printf("[PARAM-DUMP]  enable_draw_bg_noise              = %d\n", (int)cfg.enable_draw_bg_noise);
    printf("[PARAM-DUMP]  enable_save_images                = %d\n", (int)cfg.enable_save_images);
    printf("[PARAM-DUMP]  save_image_path                   = %s\n", cfg.save_image_path.c_str());
    // Motion Estimation
    printf("[PARAM-DUMP]  grid_cols                         = %d\n", cfg.grid_cols);
    printf("[PARAM-DUMP]  grid_rows                         = %d\n", cfg.grid_rows);
    printf("[PARAM-DUMP]  block_size                        = %d\n", cfg.block_size);
    printf("[PARAM-DUMP]  search_range                      = %d\n", cfg.search_range);
    printf("[PARAM-DUMP]  history_size                      = %d\n", cfg.history_size);
    printf("[PARAM-DUMP]  search_mode                       = %d\n", cfg.search_mode);
    printf("[PARAM-DUMP]  block_change_threshold            = %.4f\n", cfg.block_change_threshold);
    printf("[PARAM-DUMP]  enable_block_decay                = %d\n", (int)cfg.enable_block_decay);
    printf("[PARAM-DUMP]  block_decay_frames                = %d\n", cfg.block_decay_frames);
    printf("[PARAM-DUMP]  enable_block_dilation             = %d\n", (int)cfg.enable_block_dilation);
    printf("[PARAM-DUMP]  block_dilation_threshold          = %d\n", cfg.block_dilation_threshold);
    // Object Extraction
    printf("[PARAM-DUMP]  object_extraction_threshold       = %.4f\n", cfg.object_extraction_threshold);
    printf("[PARAM-DUMP]  object_merge_radius               = %d\n", cfg.object_merge_radius);
    printf("[PARAM-DUMP]  foreground_merge_radius           = %d\n", cfg.foreground_merge_radius);
    printf("[PARAM-DUMP]  tracking_overlap_threshold        = %.4f\n", cfg.tracking_overlap_threshold);
    printf("[PARAM-DUMP]  tracking_mode                     = %d\n", cfg.tracking_mode);
    printf("[PARAM-DUMP]  tracking_ttl                      = %d\n", cfg.tracking_ttl);
    // Fall Detection
    printf("[PARAM-DUMP]  fall_movement_threshold           = %.4f\n", cfg.fall_movement_threshold);
    printf("[PARAM-DUMP]  fall_strong_threshold             = %.4f\n", cfg.fall_strong_threshold);
    printf("[PARAM-DUMP]  safe_area_ratio_threshold         = %.4f\n", cfg.safe_area_ratio_threshold);
    printf("[PARAM-DUMP]  fall_acceleration_threshold       = %.4f\n", cfg.fall_acceleration_threshold);
    printf("[PARAM-DUMP]  fall_acceleration_upper_threshold = %.4f\n", cfg.fall_acceleration_upper_threshold);
    printf("[PARAM-DUMP]  fall_acceleration_lower_threshold = %.4f\n", cfg.fall_acceleration_lower_threshold);
    printf("[PARAM-DUMP]  post_fall_distance_threshold      = %.4f\n", cfg.post_fall_distance_threshold);
    printf("[PARAM-DUMP]  post_fall_check_frames            = %d\n", cfg.post_fall_check_frames);
    printf("[PARAM-DUMP]  fall_window_size                  = %d\n", cfg.fall_window_size);
    printf("[PARAM-DUMP]  fall_duration                     = %d\n", cfg.fall_duration);
    printf("[PARAM-DUMP]  enable_face_detection             = %d\n", (int)cfg.enable_face_detection);
    // Background Update
    printf("[PARAM-DUMP]  bg_update_interval_frames         = %d\n", cfg.bg_update_interval_frames);
    printf("[PARAM-DUMP]  bg_update_alpha                   = %.4f\n", cfg.bg_update_alpha);
    printf("[PARAM-DUMP]  enable_save_bg_mask               = %d\n", (int)cfg.enable_save_bg_mask);
    printf("[PARAM-DUMP]  bg_init_start_frame               = %d\n", cfg.bg_init_start_frame);
    printf("[PARAM-DUMP]  bg_init_end_frame                 = %d\n", cfg.bg_init_end_frame);
    printf("[PARAM-DUMP]  bg_diff_threshold                 = %d\n", cfg.bg_diff_threshold);
    // Bed Exit Detection
    printf("[PARAM-DUMP]  bed_exit_history_len              = %d\n", cfg.bed_exit_history_len);
    printf("[PARAM-DUMP]  bed_exit_min_inside_ratio         = %.4f\n", cfg.bed_exit_min_inside_ratio);
    printf("[PARAM-DUMP]  bed_exit_min_outside_ratio        = %.4f\n", cfg.bed_exit_min_outside_ratio);
    printf("[PARAM-DUMP]  enable_bed_exit_verification      = %d\n", (int)cfg.enable_bed_exit_verification);
    printf("[PARAM-DUMP]  enable_block_shrink_verification  = %d\n", (int)cfg.enable_block_shrink_verification);
    printf("[PARAM-DUMP]  bed_update_alpha_multiplier       = %.4f\n", cfg.bed_update_alpha_multiplier);
    printf("[PARAM-DUMP]  bed_pixel_ratio_threshold         = %.4f\n", cfg.bed_pixel_ratio_threshold);
    // Post-Bed-Exit Threshold Adjustment
    printf("[PARAM-DUMP]  enable_post_bed_exit_threshold    = %d\n", (int)cfg.enable_post_bed_exit_threshold);
    printf("[PARAM-DUMP]  post_bed_exit_threshold_multiplier= %.4f\n", cfg.post_bed_exit_threshold_multiplier);
    printf("[PARAM-DUMP]  post_bed_exit_window_frames       = %d\n", cfg.post_bed_exit_window_frames);
    printf("[PARAM-DUMP]  projection_use_foreground         = %d\n", (int)cfg.projection_use_foreground);
    // Optical Flow / Perspective
    printf("[PARAM-DUMP]  opt_flow_frame_distance           = %d\n", cfg.opt_flow_frame_distance);
    printf("[PARAM-DUMP]  perspective_point_x               = %d\n", cfg.perspective_point_x);
    printf("[PARAM-DUMP]  perspective_point_y               = %d\n", cfg.perspective_point_y);
    // Area / Momentum
    printf("[PARAM-DUMP]  min_trigger_area                  = %d\n", cfg.min_trigger_area);
    printf("[PARAM-DUMP]  momentum_calc_type                = %d\n", cfg.momentum_calc_type);
    printf("[PARAM-DUMP]  enable_fall_and_bed_exit          = %d\n", (int)cfg.enable_fall_and_bed_exit);
    printf("[PARAM-DUMP]  enable_fall_detection             = %d\n", (int)cfg.enable_fall_detection);
    printf("[PARAM-DUMP]  enable_bed_exit_detection         = %d\n", (int)cfg.enable_bed_exit_detection);
    printf("[PARAM-DUMP] ==========================================\n");
    // ---- [PARAM-DUMP] end ----

    return StatusCode::OK;
    } catch(const std::exception& e) {
        pImpl->ReportApiError("SetConfig", e.what());
    } catch(...) {
        pImpl->ReportApiError("SetConfig", "unknown exception");
    }
    return StatusCode::ERROR_INIT_FAILED;
}

StatusCode VisionSDK::VisionSDK::RunInference(const Image& img, std::vector<DetectionResult>& results) {
    if (!pImpl->model_runner.Run(img, results)) {
        return StatusCode::ERROR_INFERENCE_FAILED;
    }
    return StatusCode::OK;
}

StatusCode VisionSDK::VisionSDK::FuseImages(const Image& img1, const Image& img2, Image& output) {
    if (!pImpl->image_fusion.Fuse(img1, img2, output)) {
        return StatusCode::ERROR_FUSION_FAILED;
    }
    return StatusCode::OK;
}

StatusCode VisionSDK::VisionSDK::FuseImages3D(const Image& imgA, const CameraIntrinsics& camA, const CameraExtrinsics& extA,
                        const Image& imgB, const CameraIntrinsics& camB, const CameraExtrinsics& extB,
                        Image& output) {
    if (imgA.width <= 0 || imgB.width <= 0) return StatusCode::ERROR_INVALID_INPUT;
    
    // 1. Compute H that maps B pixel -> A pixel
    ImageFusion::Matrix3x3 H = ImageFusion::ComputeHomographyFromParams(camA, extA, camB, extB);
    
    // 2. Build LUT for warping into B resolution (Scanning B pixels)
    pImpl->image_fusion.BuildWarpLUT(H, imgB.width, imgB.height);
    
    // 3. Alloc output
    output.width = imgB.width;
    output.height = imgB.height;
    output.channels = imgB.channels;
    
    if (!output.data) return StatusCode::ERROR_INVALID_INPUT;
    
    // 4. Warp A -> Output (Aligned with B)
    if (!pImpl->image_fusion.Warp(imgA, output)) {
        return StatusCode::ERROR_FUSION_FAILED;
    }
    
    return StatusCode::OK;
}

StatusCode VisionSDK::VisionSDK::SetInputMemory(unsigned char* buffer, int width, int height, int channels, uint64_t timestamp) {
    if (!buffer) return StatusCode::ERROR_INVALID_INPUT;
    // Exceptions (e.g. bad_alloc) must not escape the public API (v2.1.1).
    try {
    
    // Perform deep copy to internal buffer to prevent memory corruption or lifetime issues from external buffers
    int size = width * height * channels;
    if (pImpl->internal_input_copy.size() != (size_t)size) {
        pImpl->internal_input_copy.resize(size);
    }
    std::memcpy(pImpl->internal_input_copy.data(), buffer, size);

    pImpl->input_buffer = pImpl->internal_input_copy.data();
    pImpl->input_width = width;
    pImpl->input_height = height;
    pImpl->input_channels = channels;
    pImpl->input_timestamp = timestamp;

    return StatusCode::OK;
    } catch(const std::exception& e) {
        pImpl->ReportApiError("SetInputMemory", e.what());
    } catch(...) {
        pImpl->ReportApiError("SetInputMemory", "unknown exception");
    }
    pImpl->input_buffer = nullptr;   // never process a half-copied frame
    return StatusCode::ERROR_INVALID_INPUT;
}

StatusCode VisionSDK::VisionSDK::SetBackground(const unsigned char* buffer, int width, int height, int channels) {
    if (!buffer) return StatusCode::ERROR_INVALID_INPUT;

    // Wrap buffer in Image struct
    Image frame; 
    frame.data = (unsigned char*)buffer; // Casting const away for struct compatibility, but SetBackground should treat as read-only/copy
    frame.width = width;
    frame.height = height;
    frame.channels = channels;
    frame.timestamp = 0; 

    try {
        pImpl->fall_detector.SetBackground(frame);
    } catch(const std::exception& e) {
        pImpl->ReportApiError("SetBackground", e.what());
        return StatusCode::ERROR_INVALID_INPUT;
    } catch(...) {
        pImpl->ReportApiError("SetBackground", "unknown exception");
        return StatusCode::ERROR_INVALID_INPUT;
    }
    return StatusCode::OK;
}

void VisionSDK::VisionSDK::GetBackgroundImage(std::vector<uint8_t>& out_bg) const {
    pImpl->fall_detector.GetBackgroundImage(out_bg);
}

StatusCode VisionSDK::VisionSDK::ProcessNextFrame() {
    if (!pImpl->initialized || !pImpl->input_buffer) return StatusCode::ERROR_INVALID_INPUT;
    // Exceptions must not escape the public API (v2.1.1): an uncaught throw here
    // used to unwind into the caller's dispatch thread and abort the whole process.
    try {
    pImpl->DiagnoseInput(pImpl->input_width, pImpl->input_height, pImpl->input_channels, pImpl->input_timestamp);

    // Use VisionSDK::Image wrapper (struct)
    Image internal_img; 
    internal_img.data = pImpl->input_buffer;
    internal_img.width = pImpl->input_width;
    internal_img.height = pImpl->input_height;
    internal_img.channels = pImpl->input_channels;
    internal_img.timestamp = pImpl->input_timestamp;

    // Spool the frame into the SD-card ring before Detect(): when the event
    // callback fires inside Detect(), the ring's newest frame is this frame.
    // v2.1.1: event recording follows EventRecording_v1.enable (production too).
    // The self-test / stress triggers below are debug-only and stay behind hermes_io.
    if (pImpl->event_recorder.IsActive()) {
    pImpl->event_recorder.PushFrame(internal_img);

    pImpl->recorder_frame_count++;
    if (pImpl->event_record_self_test && !pImpl->self_test_triggered &&
        pImpl->recorder_frame_count > Impl::kSelfTestTriggerFrame) {
        pImpl->self_test_triggered = true;
        std::vector<uint8_t> bg;
        pImpl->fall_detector.GetBackgroundImage(bg);
        pImpl->event_recorder.TriggerSelfTest(std::move(bg));
    }

    // Stress mode (env var HERMES_STRESS_INTERVAL): inject a synthetic event
    // every N frames so the recorder can be load-tested without real falls.
    // TriggerSelfTest is a no-op while a capture is in progress, so with N >=
    // post_frames each interval that lands while idle starts a fresh recording.
    if (!pImpl->stress_read_) {
        pImpl->stress_read_ = true;
        const char* s = getenv("HERMES_STRESS_INTERVAL");
        pImpl->stress_interval_ = (s && *s) ? atoi(s) : 0;
        if (pImpl->stress_interval_ > 0)
            std::cout << "[EventRecorder] STRESS MODE: injecting a synthetic event every "
                      << pImpl->stress_interval_ << " frames (HERMES_STRESS_INTERVAL).\n";
    }
    if (hermes_io::enabled() && pImpl->stress_interval_ > 0 &&
        pImpl->recorder_frame_count % (uint64_t)pImpl->stress_interval_ == 0 &&
        !pImpl->event_recorder.IsCapturing()) {
        std::vector<uint8_t> bg;
        pImpl->fall_detector.GetBackgroundImage(bg);
        pImpl->event_recorder.TriggerSelfTest(std::move(bg));
    }

    }
    bool is_fall = false;
    
    // Performance Profiling
    auto t0 = std::chrono::high_resolution_clock::now();
    StatusCode ret = pImpl->fall_detector.Detect(internal_img, is_fall);
    auto t1 = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    pImpl->last_detect_time_us = (duration > 0 && duration <= UINT32_MAX) ? uint32_t(duration) : 0;

    // Back-fill this frame's processing time into its ring slot so event
    // recordings can report per-frame Detect() duration in the meta json.
    if (pImpl->event_recorder.IsActive()) pImpl->event_recorder.RecordProcessTime((uint64_t)duration);

    // Snapshot the decision-relevant state (objects, blocks, momentum, ...)
    // for this frame so event recordings can explain WHY a fall / bed-exit
    // was decided (dumped to <event>.analysis.jsonl at finalize).
    if (pImpl->event_recorder.IsActive()) {
        const int kMaxAnalysisObjects = 8;
        EventRecorder::FrameAnalysis fa;
        fa.timestamp_ms = pImpl->input_timestamp;
        fa.process_time_us = (duration > 0 && duration <= UINT32_MAX) ? (uint32_t)duration : 0;
        fa.grid_cols = pImpl->config.grid_cols;
        fa.grid_rows = pImpl->config.grid_rows;
        fa.block_size = pImpl->config.block_size;
        const std::vector<MotionObject>& objs = pImpl->fall_detector.GetMotionObjects();
        for (const MotionObject& o : objs) {
            if ((int)fa.objects.size() >= kMaxAnalysisObjects) break;
            EventRecorder::FrameAnalysisObject ao;
            ao.id = o.id;
            ao.cx = o.centerX;
            ao.cy = o.centerY;
            ao.dx = o.avgDx;
            ao.dy = o.avgDy;
            ao.strength = o.strength;
            ao.acceleration = o.acceleration;
            ao.pixel_count = o.pixel_count;
            ao.safe_area_ratio = o.safe_area_ratio;
            ao.direction_variance = o.direction_variance;
            ao.in_observation = o.is_in_observation_mode;
            ao.is_fall = o.is_fall_this_frame;
            ao.is_bed_exit = pImpl->fall_detector.IsObjectBedExit(o.id);
            ao.fg_area = o.fg_area;
            ao.is_coasting = o.is_coasting;
            ao.blocks.reserve(o.blocks.size());
            for (int b : o.blocks) {
                if (b >= 0 && b <= 65535) ao.blocks.push_back((uint16_t)b);
            }
            if (fa.total_fg_pixels == 0) fa.total_fg_pixels = o.total_frame_pixel_count;
            fa.objects.push_back(std::move(ao));
        }
        pImpl->event_recorder.RecordFrameAnalysis(std::move(fa));
    }
    
    //long long want_time_cost = 550;
    //if (duration_ms < want_time_cost) {
    //    std::this_thread::sleep_for(std::chrono::milliseconds(want_time_cost - duration_ms));
    //}
    
    //std::cout << "[SDK] Detect() Execution Time: " << duration << " us" << std::endl;

    if (ret != StatusCode::OK) return StatusCode::ERROR_INVALID_INPUT;
    
    return StatusCode::OK;
    } catch(const std::exception& e) {
        pImpl->ReportApiError("ProcessNextFrame", e.what());
    } catch(...) {
        pImpl->ReportApiError("ProcessNextFrame", "unknown exception");
    }
    return StatusCode::ERROR_INFERENCE_FAILED;
}

void VisionSDK::VisionSDK::RegisterVisionSDKCallback(VisionSDKCallback callback) {
    pImpl->user_callback = callback;
    Impl::EnsureInternalCallback(pImpl.get());
}

void VisionSDK::VisionSDK::SetBedRegion(const std::vector<std::pair<int, int>>& points) {
    // Exceptions must not escape the public API (v2.1.1).
    try {
    pImpl->fall_detector.SetBedRegion(points);
    // Keep a copy for event recordings: written into each event's meta json.
    pImpl->event_recorder.SetBedRegion(points);
    } catch(const std::exception& e) {
        pImpl->ReportApiError("SetBedRegion", e.what());
    } catch(...) {
        pImpl->ReportApiError("SetBedRegion", "unknown exception");
    }
}

std::vector<std::pair<int, int>> VisionSDK::VisionSDK::GetBedRegion() {
    return pImpl->fall_detector.GetBedRegion();
}

StatusCode VisionSDK::VisionSDK::FuseImagesV2(const Image& img_ir, const Image& img_th, const FusionParams& params, Image& output_fused) {
    if (img_ir.width <= 0 || img_th.width <= 0) return StatusCode::ERROR_INVALID_INPUT;
    
    // Ensure output is allocated if needed, or check size
    // For now assuming caller allocated buffer for output_fused.data
    // If not, we can't allocate inside easily without an allocator interface
    if (!output_fused.data) return StatusCode::ERROR_INVALID_INPUT;
    
    if (!pImpl->image_fusion.FuseV2(img_ir, img_th, params, output_fused)) {
        return StatusCode::ERROR_FUSION_FAILED;
    }
    return StatusCode::OK;
}

StatusCode VisionSDK::VisionSDK::MapPointV2(float ir_x, float ir_y, const FusionParams& params, float& th_x, float& th_y) {
    pImpl->image_fusion.TransformPointV2(ir_x, ir_y, params, th_x, th_y);
    return StatusCode::OK;
}

void VisionSDK::VisionSDK::SetFusionCameraParams(const FusionParams& params) {
    pImpl->stored_fusion_params = params;
    pImpl->has_stored_fusion_params = true;
}

StatusCode VisionSDK::VisionSDK::MapROI(
        float ir_x, float ir_y, float ir_w, float ir_h,
        float& out_x, float& out_y, float& out_w, float& out_h) {
    if (!pImpl->has_stored_fusion_params) {
        std::cerr << "[SDK] MapROI: fusion params not set. Call SetFusionCameraParams() first." << std::endl;
        return StatusCode::ERROR_INVALID_INPUT;
    }
    const FusionParams& p = pImpl->stored_fusion_params;

    // Map 4 corners of the IR ROI to thermal coordinates
    float corners_ir[4][2] = {
        {ir_x,          ir_y         },  // TL
        {ir_x + ir_w,   ir_y         },  // TR
        {ir_x + ir_w,   ir_y + ir_h  },  // BR
        {ir_x,          ir_y + ir_h  }   // BL
    };

    float tx_min =  1e9f, ty_min =  1e9f;
    float tx_max = -1e9f, ty_max = -1e9f;

    for (int i = 0; i < 4; ++i) {
        float tx, ty;
        pImpl->image_fusion.TransformPointV2(corners_ir[i][0], corners_ir[i][1], p, tx, ty);
        if (tx < tx_min) tx_min = tx;
        if (tx > tx_max) tx_max = tx;
        if (ty < ty_min) ty_min = ty;
        if (ty > ty_max) ty_max = ty;
    }

    out_x = tx_min;
    out_y = ty_min;
    out_w = tx_max - tx_min;
    out_h = ty_max - ty_min;
    return StatusCode::OK;
}


// std::vector<MotionObject> VisionSDK::VisionSDK::GetMotionObjects() {
//     return pImpl->fall_detector.GetMotionObjects();
// }

uint32_t VisionSDK::VisionSDK::GetLastDetectTimeUs() const {
    return pImpl->initialized ? pImpl->last_detect_time_us : 0;
}
bool VisionSDK::VisionSDK::IsObjectBedExit(int object_id) const {
    return pImpl->initialized && pImpl->fall_detector.IsObjectBedExit(object_id);
}

void VisionSDK::VisionSDK::GetMotionObjects(std::vector<MotionObject>& out_objects) {
    out_objects.clear();
    const auto& objs = pImpl->fall_detector.GetMotionObjects();
    out_objects.reserve(objs.size());
    
    bool log_it = false;
    for(const auto& o : objs) {
        if(o.id == 1006) log_it = true;
    }

    if (log_it) {
         printf("[SDK-Wrapper-Ref] Filling Source Size:%zu IDs:", objs.size());
         for(const auto& o : objs) printf(" %d", o.id);
         printf("\n");
    }

    for (const auto& o : objs) {
        out_objects.push_back(o);
        // Keep the mutation for verification? 
        // Let's remove mutation now to see if REAL data flows.
        // If we see 1006 with correct flags, we are good.
        // if (out_objects.back().id == 1006) ...
    }
}

std::vector<uint8_t> VisionSDK::VisionSDK::GetChangedBlocks() {
    return pImpl->fall_detector.GetChangedBlocks();
}

std::vector<MotionVector> VisionSDK::VisionSDK::GetMotionVectors() {
    return pImpl->fall_detector.GetMotionVectors();
}

std::vector<ObjectFeatures> VisionSDK::VisionSDK::GetFullFrameObjects() {
    return pImpl->fall_detector.GetFullFrameObjects();
}

StatusCode VisionSDK::VisionSDK::GetBackgroundStatus(BackgroundStatus_v1& status) const {
    if(status.struct_size!=sizeof(status)||status.version!=1) return StatusCode::ERROR_INVALID_INPUT;
    pImpl->fall_detector.GetBackgroundStatus(status);
    return StatusCode::OK;
}
