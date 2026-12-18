#ifndef HERMESII_SDK_H
#define HERMESII_SDK_H

#include <string>
#include <cstdint>
#include <vector>
#include <memory>
#include <functional>
#include <map>
#include "Image.h"

namespace VisionSDK {

// Merged Configuration
// Config Types
enum class ConfigType {
    MotionEstimation_v1,
    ObjectExtraction_v1,
    FallDetection_v1,
    FallDetection_v2,
    FallDetection_v3,
    BedExitDetection_v1,
    ImageRelated_v1,
    EventRecording_v1,
    BackgroundControl_v1 // Appended: existing ConfigType values stay unchanged.
};

struct ConfigHeader {
    ConfigType type;
    int version;
};

// Set before Init; copied by the SDK. No pointers/STL strings cross this boundary.
// Explicit API settings override the corresponding legacy environment settings.
struct BackgroundControl_v1 {
    ConfigHeader header{ConfigType::BackgroundControl_v1, 1};
    uint32_t struct_size = sizeof(BackgroundControl_v1);
    uint32_t enable_bg_stability = 0;
    uint32_t bg_stability_window_ms = 6000;
    uint32_t enable_yolo = 0;
    char yolo_model_path[512] = {}; // NUL terminated; no silent truncation
};

enum class BackgroundState : uint32_t {
    Disabled = 0, WaitingInitialBackground = 1, Observing = 2, Stable = 3
};
struct BackgroundStatus_v1 {
    uint32_t struct_size = sizeof(BackgroundStatus_v1);
    uint32_t version = 1;
    BackgroundState state = BackgroundState::Disabled;
    uint32_t has_processed_frame = 0;
    uint64_t last_timestamp_ms = 0;
    uint64_t stable_timestamp_ms = 0;
    uint64_t stable_frame_index = UINT64_MAX; // zero-based SDK input index; invalid until Stable
};

// Versioned Structs
//
// 2026-11-12: MotionEstimation_v1 / ObjectExtraction_v1 / FallDetection_v3 /
// BedExitDetection_v1 / ImageRelated_v1 的預設值統一改成與驗證用的
// Parameter/sdk_gray_count_falls.ini 相同 (= v2.1.0 release 測試參數)。
// 只改預設值、不改欄位順序與型別 -> ABI 不變。
// 參考用法見 examples/sdk_config_reference.cpp。

struct MotionEstimation_v1 {
    ConfigHeader header;
    int grid_cols = 12;
    int grid_rows = 16;
    int block_size = 16;
    int search_range = 24;
    int history_size = 5;        // ini Diff_Check_Range; NOTE: SDK 目前固定使用 2 (SetConfig 覆寫)
    int search_mode = 1;         // 1 = LDSP/SDSP
    double block_change_threshold = 0.03; // 目前偵測邏輯未使用
    bool enable_block_decay = true;
    int block_decay_frames = 4;
    bool enable_block_dilation = true;
    int block_dilation_threshold = 2;
};

struct ObjectExtraction_v1 {
    ConfigHeader header;
    float object_extraction_threshold = 2.0f;
    int object_merge_radius = 2;
    int foreground_merge_radius = 10; // NEW: pixel merge radius for FG blobs
    float tracking_overlap_threshold = 0.5f;
    int tracking_mode = 4;
    int tracking_ttl = 30; // NEW
    // NEW: In-frame overlapping-detection merge. When enabled, two motion
    // detections in the SAME frame whose block bounding boxes overlap by at
    // least merge_overlapping_iou (IoU) are fused into one BEFORE tracking, so
    // a single person that fragments into 2+ blobs does not spawn 2+ IDs.
    bool merge_overlapping_enable = false;
    float merge_overlapping_iou = 0.3f;
    // NEW (方案4): post-tracking merge of overlapping TRACKED objects. After
    // association+coasting, two objects are fused (older ID kept) when they still
    // share >= merge_tracked_overlap of the smaller one's blocks, OR both fall
    // inside the same foreground blob. Fixes a person that fragments into 2 IDs
    // (old coasting ID left in place + new ID) stealing momentum from each other.
    bool merge_tracked_enable = false;
    float merge_tracked_overlap = 0.3f;
    // NEW: max centroid distance (grid units) for the same-foreground (criterion b)
    // merge. Two objects in the same FG blob are fused only if also within this
    // distance -- stops a big connected blob from merging things that are far
    // apart (e.g. a bed-head caregiver + something across the frame). 0 = no limit.
    float merge_tracked_max_dist = 0.0f;
    // NEW: use whole-object foreground area (fg_area) instead of block-local
    // pixel_count for the Case5 trigger-area gate and the still-lying persistence
    // gate. fg_area is much larger (whole blob vs moving blocks), so its own
    // thresholds are needed -- tune these. Default OFF = keep block-local behavior.
    bool use_fg_area = false;          // fg_area for the STILL-LYING persistence gate (default OFF, = ini)
    int min_trigger_fg_area = 12000;   // trigger-gate threshold when use_fg_area_trigger
    int still_lying_fg_area = 3000;    // still-lying gate when use_fg_area (= ini)
    // The TRIGGER gate ("is the moving region big enough") is separate: it defaults to
    // block-local pixel_count so a tiny 2-block remnant whose fg_area got inflated by a
    // nearby blob can't open an observation. Turn this on to use fg_area there too.
    bool use_fg_area_trigger = false;
    // Restore the Kalman Predict() step that a refactor dropped from mode-3/4 tracking
    // (+ anchor the coasting centroid to its blocks). Without it the filter's covariance
    // collapses, its gain -> 0, and the "predicted" track position freezes/lags behind a
    // moving object -> association fails and a continuing object spawns a new ID (data14
    // id-split). Validated ON on data4~17 (95.8%/FP1 vs old 91.7%/FP2), but the
    // release test ini (sdk_gray_count_falls.ini) runs with it OFF, so the default
    // follows the ini. Set true to enable the fix.
    bool enable_kalman_predict = false;
};

struct FallDetection_v1 {
    ConfigHeader header;
    float fall_movement_threshold = 0.0f;
    float fall_strong_threshold = 0.0f;
    float safe_area_ratio_threshold = 0.0f;
    float fall_acceleration_threshold = 0.0f; 
    int fall_window_size = 0;
    int fall_duration = 0;
};

struct FallDetection_v2 {
    ConfigHeader header;
    float fall_movement_threshold = 0.0f;
    float fall_strong_threshold = 0.0f;
    float safe_area_ratio_threshold = 0.0f;
    float fall_acceleration_threshold = 0.0f; 
    int fall_window_size = 0;
    int fall_duration = 0;
    bool enable_face_detection = true; // New Face Detection Control
    float fall_acceleration_upper_threshold = 2.0f;
    float fall_acceleration_lower_threshold = -2.0f;
};

struct FallDetection_v3 {
    ConfigHeader header;
    float fall_movement_threshold = 2.5f;     // 目前偵測邏輯未使用
    float fall_strong_threshold = 6.0f;       // 用於 event.is_strong
    float safe_area_ratio_threshold = 0.5f;   // 目前偵測邏輯未使用
    float fall_acceleration_threshold = -4.0f; // 目前偵測邏輯未使用
    int fall_window_size = 30;
    int fall_duration = 5;
    bool enable_face_detection = false;
    int face_detect_interval_frames = 8; // NEW: Control face detection frequency
    bool enable_save_bg_mask = true;     // 正式版 (無 HERMES_ENABLE_FILE_OUTPUT) 一律強制關閉
    int bg_init_start_frame = 2;
    int bg_init_end_frame = 5;
    int bg_diff_threshold = 18;          // NOTE: SDK 目前固定使用 18 (SetConfig 覆寫)

    // Background Update Params
    int bg_update_interval_frames = 12;  // NOTE: SDK 目前固定使用 12 (SetConfig 覆寫)
    float bg_update_alpha = 0.08f;       // NOTE: SDK 目前固定使用 0.08 (SetConfig 覆寫)
    float fall_acceleration_upper_threshold = 6.0f;  // 目前偵測邏輯未使用
    float fall_acceleration_lower_threshold = -4.0f; // 目前偵測邏輯未使用
    float post_fall_distance_threshold = 4.0f;       // 目前偵測邏輯未使用
    int post_fall_check_frames = 5;                  // 目前偵測邏輯未使用
    bool enable_bed_exit_verification = false;     // NEW (目前偵測邏輯未使用)
    bool enable_block_shrink_verification = false; // NEW (目前偵測邏輯未使用)
    float bed_update_alpha_multiplier = 8.0f; // NEW: Fast Bed Update Multiplier


    // Optical Flow Params
    int opt_flow_frame_distance = 2;
    int perspective_point_x = 416;
    int perspective_point_y = 474;

    // Area Override Filter
    int min_trigger_area = 2000; // 目前偵測邏輯未使用
    float bed_pixel_ratio_threshold = 0.15f; // NEW
    int momentum_calc_type = 1; // 0: Average, 1: Max Block (= ini)

    // Post-Bed-Exit Threshold Adjustment
    bool enable_post_bed_exit_threshold = true;
    float post_bed_exit_threshold_multiplier = 0.7f;

    // Projection Point Selection
    bool projection_use_foreground = false;

    // NEW: Edge Drop Filter
    bool enable_edge_drop_filter = true;
    
    // 跌倒 + 離床總開關。false = 兩者都停用 (含背景更新, 與舊版行為相同)。
    // 要個別開關請用結尾的 enable_fall_detection / enable_bed_exit_detection。
    bool enable_fall_and_bed_exit = true;
    // NEW: anti-ghost BG protection. APPENDED at the struct end (not inserted mid-
    // struct) so existing field offsets stay ABI-compatible with older callers. A
    // grid block covered by foreground is protected from BG absorption for up to
    // bg_protect_max_frames consecutive frames; 0 = disabled. Only read from
    // header.version >= 2 callers (see SetConfig).
    int bg_protect_max_frames = 0;
    int bg_protect_min_fg = 20;
    // NEW (v2.1.1): 跌倒 / 離床 個別開關。同樣 APPEND 在結尾以維持 ABI 相容,
    // 只有 header.version >= 3 的呼叫端才會被讀取; version 1/2 的呼叫端兩者皆視為 true
    // (= 舊版行為, 由 enable_fall_and_bed_exit 一起控制)。
    // 實際生效 = enable_fall_and_bed_exit && 各自開關。
    // 關閉其中一項只會遮掉該項的輸出 (VisionSDKEvent / IsObjectBedExit / 事件錄影),
    // 內部運算照常進行, 所以另一項的偵測結果與兩者都開時完全相同。
    bool enable_fall_detection = true;      // false: is_fall_detected / is_strong / confidence 一律為 false/0
    bool enable_bed_exit_detection = true;  // false: is_bed_exit 一律為 false
};

// ini 沒有這組參數 (測試程式也沒送) -> 測試時用的是 SDK 內部預設 60 / 0.6 / 0.6。
// 舊預設 0 會讓離床判斷永遠不成立,改成與內部預設相同。
struct BedExitDetection_v1 {
    ConfigHeader header;
    int bed_exit_history_len = 60;
    float bed_exit_min_inside_ratio = 0.6f;  // 目前偵測邏輯未使用
    float bed_exit_min_outside_ratio = 0.6f; // 目前偵測邏輯未使用
};

struct ImageRelated_v1 {
    ConfigHeader header;
    int expected_frame_interval_ms = 33;  // 只用於時間戳不連續的 log, 不影響偵測
    int frame_interval_tolerance_ms = 10;
    bool enable_draw_bg_noise = false; 
    bool enable_save_images = false;
    std::string save_image_path = ""; 
};

// Event-triggered raw frame recording (mmap ring buffer on SD card).
// When enabled, every frame fed via SetInputMemory/ProcessNextFrame is spooled
// to an on-disk ring; on a fall / bed-exit event the SDK saves
// [event - pre_frames, event + post_frames] as a standalone .raw file, plus a
// background snapshot, a .meta.json and an append-only event_record.jsonl log.
struct EventRecording_v1 {
    ConfigHeader header;
    // v2.1.1: 由系統端決定是否開啟, 正式版 SDK 也有效 (不受 debug 寫檔禁令影響)。
    // 預設關閉; 不送此 struct 也視為關閉。
    // 正式版使用 chunk 儲存 (Makefile.npu EVENT_RECORDER=chunk), 只寫 SD 卡:
    //   /mnt/mmcblk1p1/event_record/<session 編號>/
    //     frames/.../chunk_*.raw   每幀依序寫入的滾動暫存 (每檔 128 幀), 舊的自動回收
    //     evt_*.meta.json          每個事件一個, 記錄事件幀範圍與所在 chunk (事件 chunk 會被保留)
    //     evt_*_bg.raw / evt_*.analysis.jsonl / retention.idx / event_record.jsonl
    // SD 未掛載 / 不可寫 / 空間不足時停用錄影 (不會改寫到其他位置)。
    // 每次啟動只保留最近 3 個舊 session 目錄, 更舊的 (含事件) 會被刪除。
    // 事件幀不是單一 .raw 檔, 需用 read_chunk_event.py 還原。
    bool enable = false;
    int pre_frames = 300;    // frames kept before the event
    int post_frames = 150;   // frames recorded after the event
    // false = json-only: on an event the SDK writes .meta.json / .analysis.jsonl
    // (and the global .jsonl log) but NOT the raw frame clip (.raw) or the
    // background snapshot (_bg.raw). Saves the large SD write burst per event.
    bool store_raw = true;
    // PC analysis-sidecar mode (only honored by builds compiled with
    // -DEVENT_RECORDER_PC_ANALYSIS=1, i.e. makefile2 / the PC .so). When set,
    // the whole-session per-frame analysis is written to
    // <pc_output_base>.analysis.json (+ <pc_output_base>.meta.json), next to
    // the input .gray, instead of recording per-event clips to the SD card.
    // Ignored entirely by the edge/SD build (makefile2_edge). Not owned by the
    // SDK: the caller must keep the string alive across SetConfig().
    const char* pc_output_base = nullptr;
};

struct Image {
    unsigned char* data;
    int width;
    int height;
    int channels;
    uint64_t timestamp; // Timestamp in milliseconds (ms since epoch or monotonic)
};

struct DetectionResult {
    int class_id;
    float confidence;
    float x, y, w, h;
};

// Fusion V2 Structures
struct FusionIntrinsics {
    float fx, fy, cx, cy;
};

struct FusionDistCoeffs {
    float k1, k2, p1, p2, k3;
};

struct FusionExtrinsics {
    float R[9]; // Row-major 3x3
    float T[3]; // x, y, z
};

struct FusionParams {
    FusionIntrinsics K_ir, K_th;
    FusionDistCoeffs D_ir, D_th;
    FusionExtrinsics Extrinsics;
    float assumed_distance_mm;
};


// ==========================================
// Fall Detection Types
// ==========================================

struct MotionVector {
    int dx = 0;
    int dy = 0;
    MotionVector() {}
    MotionVector(int _dx, int _dy) : dx(_dx), dy(_dy) {}
};

struct ObjectFeatures {
    int id = -1;
    int area;          // 面積 (pixel count)
    float cx, cy;      // 重心
    float angle;       // 角度
    float major, minor;// 長短軸
    int min_x = 0, min_y = 0, max_x = 0, max_y = 0;  // NEW: pixel bbox (precomputed at blob detection)
    std::vector<int> pixels; // 像素索引
    
    // NEW for Optical Flow
    std::vector<float> pixel_dx;
    std::vector<float> pixel_dy;
    std::vector<float> pixel_dir;
};

struct MotionObject {
    int id = -1;
    float centerX = 0.0f, centerY = 0.0f;
    float avgDx = 0.0f, avgDy = 0.0f;
    std::vector<int> blocks;
    std::vector<MotionVector> block_motion_vectors; // NEW: per-block momentum
    std::vector<int> block_groups; // NEW: K-means group ID (0 or 1)
    float strength = 0.0f;
    float acceleration = 0.0f; // NEW: Change in strength/momentum
    int lifetime = 0;
    float safe_area_ratio = 0.0f;
    std::vector<std::pair<int, int>> trajectory; // Center point history
    
    // NEW: Projection Points for Visualization 
    float proj_top_x = 0.0f;
    float proj_top_y = 0.0f;
    float proj_bot_x = 0.0f;
    float proj_bot_y = 0.0f;
    bool has_projection = false;    
    
    // NEW: Source Image Points for Projection Validation
    float img_top_x = 0.0f;
    float img_top_y = 0.0f;
    float img_bot_x = 0.0f;
    float img_bot_y = 0.0f;
    
    // NEW for Pixel-Based Fall Detection
    int pixel_count = 0;
    float avg_brightness = 0.0f;
    
    // NEW for Stability Analysis
    float direction_variance = 0.0f; // Std Dev of Block Angles (Radians)
    float magnitude_variance = 0.0f; // Std Dev of Block Speeds

    // NEW: Global Frame Stats
    int total_frame_pixel_count = 0;
    
    // NEW: Debug info for visualization
    int matched_fg_obj_id = -1; // ID of the FullFrameObject used for perspective check
    float matched_fg_dist = -1.0f; // NEW: Squared distance to matched FG object
    bool is_in_observation_mode = false; // NEW: True if currently in Case 5 observation (or waiting)
    bool is_fall_this_frame = false;     // NEW: True if THIS object is being reported as a fall this frame
    int fg_area = 0;                     // NEW: actual pixel count of the matched foreground blob
                                         // (whole object), vs pixel_count = block-local FG only
    bool is_coasting = false;            // NEW: this object is a coasting/predicted remnant this
                                         // frame (kept alive by persistence, not a fresh detection)
};


struct VisionSDKEvent {
    int frame_index;
    float confidence;
    bool is_fall_detected; // NEW: Explicit flag
    bool is_strong;
    bool is_bed_exit;
    bool is_face;
    float face_x, face_y, face_w, face_h; // Face ROI (Union)
};

using VisionSDKCallback = std::function<void(const VisionSDKEvent&)>;

enum class StatusCode {
    OK,
    ERROR_INIT_FAILED,
    ERROR_INFERENCE_FAILED,
    ERROR_INVALID_INPUT,
    ERROR_FUSION_FAILED,
    ERROR_TIMESTAMP_DISCONTINUITY
};

// ==========================================
// Camera Fusion (Extrinsics)
// ==========================================
struct CameraIntrinsics {
    float fx, fy;
    float cx, cy;
    float distortion[5]; // k1, k2, p1, p2, k3
};

struct CameraExtrinsics {
    float rotation[9]; // 3x3 Row-Major
    float translation[3];
};

class VisionSDK {
public:

    VisionSDK();
    ~VisionSDK();

    static const char* GetVersion();

    // Initialize SDK (Optional model loading)
    StatusCode Init(const std::string& model_path = "", int num_threads = 4);
    
    // Release SDK resources explicitly
    StatusCode Release();
    
    // Set Configuration
    StatusCode SetConfig(const void* config);

    // Read after ProcessNextFrame on the same SDK thread. No file IO. Stable is
    // latched until reset/discontinuity; it is not continuous scene monitoring.
    StatusCode GetBackgroundStatus(BackgroundStatus_v1& status) const;

    // AI Inference
    StatusCode RunInference(const Image& img, std::vector<DetectionResult>& results);

    // Image Fusion
    StatusCode FuseImages(const Image& img1, const Image& img2, Image& output);

    /**
     * @brief Fuses/Overlays Image A onto Image B using camera parameters.
     * Assumes a planar scene (ground plane z=0).
     * 
     * @param imgA Source Image
     * @param camA Intrinsics/Extrinsics for Camera A
     * @param imgB Target Image (Base)
     * @param camB Intrinsics/Extrinsics for Camera B
     * @param output Output Image (same size as B)
     * @return StatusCode 
     */
    StatusCode FuseImages3D(const Image& imgA, const CameraIntrinsics& camA, const CameraExtrinsics& extA,
                            const Image& imgB, const CameraIntrinsics& camB, const CameraExtrinsics& extB,
                            Image& output);

    // Fusion V2
    StatusCode FuseImagesV2(const Image& img_ir, const Image& img_th, const FusionParams& params, Image& output_fused);
    
    // Coordinate Mapping V2
    StatusCode MapPointV2(float ir_x, float ir_y, const FusionParams& params, float& th_x, float& th_y);

    /**
     * @brief Store IR/Thermal camera intrinsics and extrinsics in the SDK
     *        for use with MapROI(). Call once before using MapROI().
     */
    void SetFusionCameraParams(const FusionParams& params);

    /**
     * @brief Map an IR ROI (x, y, w, h) to the corresponding bounding box
     *        in the thermal image, using params stored by SetFusionCameraParams().
     *
     * @param ir_x   ROI left edge in IR image (pixels)
     * @param ir_y   ROI top edge  in IR image (pixels)
     * @param ir_w   ROI width  in IR image (pixels)
     * @param ir_h   ROI height in IR image (pixels)
     * @param out_x  Output: left edge in thermal image
     * @param out_y  Output: top  edge in thermal image
     * @param out_w  Output: width  in thermal image
     * @param out_h  Output: height in thermal image
     * @return StatusCode::OK, or ERROR_INVALID_INPUT if params not set yet.
     */
    StatusCode MapROI(float ir_x, float ir_y, float ir_w, float ir_h,
                      float& out_x, float& out_y, float& out_w, float& out_h);


    // Unified Fall Detection API
    void RegisterVisionSDKCallback(VisionSDKCallback callback);

    /**
     * @brief Set the Input Memory buffer for zero-copy processing.
     * 
     * @param buffer Pointer to the image data.
     * @param width Image width.
     * @param height Image height.
     * @param channels Image channels (e.g., 3 for RGB).
     * @param timestamp Frame capture time in MILLISECONDS, monotonically increasing
     *        (e.g. CLOCK_MONOTONIC in ms). NOT microseconds: a frame interval > 1000
     *        or a non-increasing value is treated as a stream break and resets the
     *        YOLO/background state; the SDK logs "[SDK][TS]" warnings when this happens.
     *
     * Threading: call Init(), SetConfig(), SetInputMemory() and ProcessNextFrame()
     * from ONE dedicated thread (a libdispatch serial queue is not enough: it may run
     * on different worker threads). The SDK logs "[SDK][Thread]" when this is violated.
     * @return StatusCode
     */
    StatusCode SetInputMemory(unsigned char* buffer, int width, int height, int channels, uint64_t timestamp = 0);

    /**
     * @brief Set the Background Image explicitly.
     * Takes a deep copy of the buffer.
     * 
     * @param buffer Pointer to the image data.
     * @param width Image width.
     * @param height Image height.
     * @param channels Image channels.
     * @return StatusCode 
     */
    StatusCode SetBackground(const unsigned char* buffer, int width, int height, int channels);

    /**
     * @brief Get the internal background image as a flattened buffer.
     * The output will be a 1-channel grayscale image data array (width * height).
     */
    void GetBackgroundImage(std::vector<uint8_t>& out_bg) const;

    /**
     * @brief Trigger the SDK to process the current frame in the shared buffer.
     * The result will be reported via the registered FallCallback.
     * 
     * @return StatusCode 
     */
    StatusCode ProcessNextFrame();
    
    // Set Bed Region directly with 4 points
    void SetBedRegion(const std::vector<std::pair<int, int>>& points);
    
    // Get current bed region points
    std::vector<std::pair<int, int>> GetBedRegion();

    // Get internal state for visualization
    // std::vector<MotionObject> GetMotionObjects(); // Deprecated: Return by value causes ABI issues
    void GetMotionObjects(std::vector<MotionObject>& out_objects); // NEW: Pass by ref
    // Read-only analysis queries after a successful ProcessNextFrame (no file I/O).
    uint32_t GetLastDetectTimeUs() const;
    bool IsObjectBedExit(int object_id) const;
    std::vector<uint8_t> GetChangedBlocks(); // Returns mask data same size as grid (cols*rows)
    std::vector<MotionVector> GetMotionVectors(); // Returns vector map same size as grid

    // Get full-frame foreground objects
    std::vector<ObjectFeatures> GetFullFrameObjects();




private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace VisionSDK

#endif // HERMESII_SDK_H
