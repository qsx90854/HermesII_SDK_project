#ifndef FALL_DETECTOR_H
#define FALL_DETECTOR_H

#include "Image.h"
#include <vector>
#include <string>
#include <map>
#include <chrono>
#include <memory>
#include <functional>

#include "HermesII_sdk.h"
#include "../ai/face_detector.h" // Include FaceDetector

namespace VisionSDK {

// Structs moved from HermesII_sdk.h
struct BlockPosition {
    int i = 0, j = 0;
    int x_start = 0, x_end = 0;
    int y_start = 0, y_end = 0;
};

// Internal Configuration Structure (aggregates all parameters)
// 2026-11-12: 預設值與 Parameter/sdk_gray_count_falls.ini / include/HermesII_sdk.h 的 struct 預設一致。
struct InternalConfig {
    // General
    std::string model_path;
    int num_threads = 4;
    float confidence_threshold = 0.5f;

    // Image Related
    int expected_frame_interval_ms = 33; 
    int frame_interval_tolerance_ms = 10; 
    bool enable_draw_bg_noise = false; 
    bool enable_save_images = false;
    std::string save_image_path = "fall_results";

    // Motion Estimation
    int grid_cols = 12;
    int grid_rows = 16;
    int block_size = 16;
    int search_range = 24;
    int history_size = 2;   // = SetConfig 固定值 (ini Diff_Check_Range=5 目前被覆寫成 2)
    int search_mode = 1;
    double block_change_threshold = 0.03;
    bool enable_block_decay = true;
    int block_decay_frames = 4;
    bool enable_block_dilation = true;
    int block_dilation_threshold = 2;

    // Object Extraction
    float object_extraction_threshold = 2.0f;
    int object_merge_radius = 2;
    int foreground_merge_radius = 10; // NEW: Separate pixel merge radius
    bool merge_overlapping_enable = false; // NEW: fuse same-frame overlapping detections
    float merge_overlapping_iou = 0.3f;    // NEW: min bbox IoU to fuse
    bool merge_tracked_enable = false;     // NEW (方案4): fuse overlapping TRACKED objects
    float merge_tracked_overlap = 0.3f;    // NEW: min shared-block ratio to fuse
    float merge_tracked_max_dist = 0.0f;   // NEW: max centroid dist for same-FG merge (0=no limit)
    bool use_fg_area = false;              // NEW: fg_area for the STILL-LYING gate (default OFF, = ini)
    int min_trigger_fg_area = 12000;       // NEW: trigger gate threshold when use_fg_area_trigger
    int still_lying_fg_area = 3000;        // NEW: still-lying gate when use_fg_area
    bool use_fg_area_trigger = false;      // NEW: fg_area for the TRIGGER gate (default block-local)
    bool enable_kalman_predict = false;    // NEW: restore Kalman Predict() + coasting-block centroid (default OFF, = ini)
    float tracking_overlap_threshold = 0.5f;
    int tracking_mode = 4; 
    int tracking_ttl = 30; // NEW: Object persistence time in frames

    // Fall Detection
    float fall_movement_threshold = 2.5f;
    float fall_strong_threshold = 6.0f;
    float safe_area_ratio_threshold = 0.5f;
    float fall_acceleration_threshold = -4.0f; 
    float fall_acceleration_upper_threshold = 6.0f;
    float fall_acceleration_lower_threshold = -4.0f;
    float post_fall_distance_threshold = 4.0f;
    int post_fall_check_frames = 5;
    int fall_window_size = 30;
    int fall_duration = 5;
    bool enable_face_detection = false; // Default False (= ini)
    int face_detect_interval_frames = 8; // NEW: Control face detection frequency
    
    // Background Update
    int bg_update_interval_frames = 12;
    float bg_update_alpha = 0.08f;
    int bg_protect_max_frames = 0;   // NEW: max consecutive frames a FG block is protected (0=off)
    int bg_protect_min_fg = 20;      // NEW: min FG pixels in a block to count as covered
    bool enable_save_bg_mask = true;
    int bg_init_start_frame = 2;
    int bg_init_end_frame = 5;
    int bg_diff_threshold = 18;
    
    // Bed Exit Detection
    int bed_exit_history_len =60;          
    float bed_exit_min_inside_ratio = 0.6f; 
    float bed_exit_min_outside_ratio = 0.6f;
    bool enable_bed_exit_verification = false; // NEW
    bool enable_block_shrink_verification = false; // NEW
    float bed_update_alpha_multiplier = 8.0f; // NEW

    // Post-Bed-Exit Threshold Adjustment
    bool enable_post_bed_exit_threshold = true;        // Enable the threshold multiplier after bed exit
    float post_bed_exit_threshold_multiplier = 0.7f;  // Multiply threshold1 for 30 frames after bed exit
    int post_bed_exit_window_frames = 30;              // Number of frames to apply the multiplier
    
    // Projection selection
    bool projection_use_foreground = false;

    // Optical Flow
    int opt_flow_frame_distance = 2;
    int perspective_point_x = 416;
    int perspective_point_y = 474;

    // Area Override Filter
    int min_trigger_area = 2000; // Base min area (pixels) for mid-frame zone; scaled by Y position
    float bed_pixel_ratio_threshold = 0.15f; // NEW
    int momentum_calc_type = 1; // 0: Avg, 1: Peak Block (Default, = ini)
    bool enable_edge_drop_filter = true; // NEW: Enable edge drop filter
    bool only_save_raw = false; // NEW: Skip detection and save raw image
    bool enable_fall_and_bed_exit = true; // NEW: Control fall & bed exit detection (master switch)
    bool enable_fall_detection = true;     // NEW (v2.1.1): fall output on/off (effective = master && this)
    bool enable_bed_exit_detection = true; // NEW (v2.1.1): bed-exit output on/off (effective = master && this)
};

class FallDetector {
public:
    FallDetector();
    ~FallDetector();

    // Release resources explicitly
    void Release();

    // Configure algorithm parameters
    void SetConfig(const InternalConfig& config);
    StatusCode ConfigureBackground(const BackgroundControl_v1* config);
    void GetBackgroundStatus(BackgroundStatus_v1& status) const;

    // Set Bed Region directly with 4 points
    void SetBedRegion(const std::vector<std::pair<int, int>>& points);

    // Set Background explicitely
    void SetBackground(const Image& frame);

    // Get the internal background image as a flattened buffer
    void GetBackgroundImage(std::vector<uint8_t>& out_bg) const;

    // Set the number of previous frames to check for block changes (default 5)
    // Set the number of previous frames to check for block changes (default 5)
    void SetHistorySize(int n);

    // Register a callback for fall events
    void RegisterCallback(VisionSDKCallback cb);

    // Enable per-frame debug logging to a file (call after Init)
    void EnableDebugLog(const std::string& filepath);

    // Main Detection Logic
    // Returns status code (0 = success)
    StatusCode Detect(const Image& frame, bool& is_fall);
    
    // Check if Bed Exit was detected in the last frame


    // Get the bed region points (if loaded)
    std::vector<std::pair<int, int>> GetBedRegion() const;

    // Get current motion objects
    // Get current motion objects
    const std::vector<MotionObject>& GetMotionObjects() const;

    // True if object `id` is flagged as bed-exit this frame (from the per-object
    // bed-exit tracking). Read-only; used by the event recorder to record WHICH
    // object triggered a bed-exit into the analysis snapshot.
    bool IsObjectBedExit(int id) const;
    
    // Get full-frame foreground objects
    std::vector<ObjectFeatures> GetFullFrameObjects() const;

    // Internal Getters
    std::vector<uint8_t> GetChangedBlocks() const;
    std::vector<MotionVector> GetMotionVectors() const;

private:
   class Impl;
   std::shared_ptr<Impl> pImpl;
};

}

#endif
