// =============================================================================
// sdk_config_reference.cpp  --  HermesII SDK 參數設定參考範例 (給系統整合端)
// =============================================================================
//
// 用途
//   示範系統端 (例如 mediad) 應如何設定 HermesII SDK 的所有參數並送進 SDK。
//   參數設定集中在下方標記的區塊:
//
//       //>>>>>>>>>> [SDK 參數設定 BEGIN] >>>>>>>>>>
//       ...
//       //<<<<<<<<<< [SDK 參數設定 END] <<<<<<<<<<
//
//   區塊外 (讀影像、callback、主迴圈) 只是讓範例能跑起來的框架,請替換成
//   系統自己的影像來源。
//
// 參數來源
//   適用 SDK 2.1.1 以上。所有數值 = 驗證測試使用的 Parameter/sdk_gray_count_falls.ini
//   (release 包內 config/sdk_gray_count_falls.ini)。
//   自 2026-11-12 起 SDK 的 struct 預設值也已改成相同數值,但仍建議系統端
//   「每個欄位都明確填值」,不要依賴預設值 -- 未來 SDK 預設值若再調整,
//   系統端行為才不會在不知情的情況下跟著改變。
//
// 呼叫順序 (與驗證測試相同)
//   1. SetConfig(BackgroundControl_v1)   <-- 必須在 Init() 之前
//   2. SetConfig(FallDetection_v3)
//   3. Init(人臉模型路徑)
//   4. SetConfig(EventRecording_v1 / MotionEstimation_v1 / ObjectExtraction_v1 /
//                FallDetection_v3 / BedExitDetection_v1 / ImageRelated_v1)
//   5. SetBedRegion(床的 4 個點)
//   6. RegisterVisionSDKCallback(...)
//   7. 每幀: SetInputMemory(...) -> ProcessNextFrame()
//   8. Release()
//
// 輸入格式
//   8-bit 灰階 (channels = 1), 寬高與床區座標使用同一個座標系統
//   (驗證測試為 800x450, 約 7.5 fps)。timestamp 單位為毫秒 (ms), 需單調遞增。
//
// 使用方式 (範例框架)
//   sdk_config_reference <input.gray> [width=800] [height=450]
//   .gray = 連續的灰階 raw frame (每幀 width*height bytes)。
// =============================================================================

#include "HermesII_sdk.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

// ---- 模型路徑 / 床區: 依實際部署環境修改 ------------------------------------
const char* kFaceModelPath = "models/blaze_face_detect_nnp310_128x128.ty";
const char* kYoloModelPath = "models/yolov7t_people_320x320_v2.ty";

// 床區 4 點 (左上 -> 右上 -> 右下 -> 左下, 順時鐘), 座標系統 = 輸入影像解析度。
// 這組是 ini 內的範例座標, 請換成實際場景的床區。
const std::vector<std::pair<int, int>> kBedRegion = {
    {312, 108}, {470, 108}, {541, 449}, {233, 449}
};

// 回傳 false 代表失敗 (呼叫端應停止)。
bool Check(VisionSDK::StatusCode rc, const char* what) {
    if (rc == VisionSDK::StatusCode::OK) return true;
    std::cerr << "[sdk_config_reference] " << what << " failed (code "
              << static_cast<int>(rc) << ")\n";
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <input.gray> [width=800] [height=450]\n";
        return 1;
    }
    const std::string gray_path = argv[1];
    const int width  = (argc > 2) ? std::atoi(argv[2]) : 800;
    const int height = (argc > 3) ? std::atoi(argv[3]) : 450;
    const int channels = 1;
    const uint64_t frame_period_ms = 133;   // 約 7.5 fps, 依實際相機調整

    VisionSDK::VisionSDK sdk;
    std::cout << "HermesII SDK version: " << VisionSDK::VisionSDK::GetVersion() << "\n";

    //>>>>>>>>>> [SDK 參數設定 BEGIN] >>>>>>>>>>
    //
    // 欄位註解格式:  數值  // [ini 鍵名] 說明
    // 標「未使用」的欄位: 目前偵測邏輯不會讀取, 照填即可 (保留給未來版本)。
    // 標「SDK 固定」的欄位: SDK 內部目前會覆寫成固定值, 填什麼都一樣。

    // ---- (1) 背景控制: BackgroundControl_v1  ** 必須在 Init() 之前 ** -------
    VisionSDK::BackgroundControl_v1 bgCfg;               // header 已內建 {BackgroundControl_v1, 1}
    bgCfg.enable_bg_stability    = 1;                    // 背景穩定判斷 (驗證測試: --bg-stability=1)
    bgCfg.bg_stability_window_ms = 6000;                 // 背景穩定觀察窗 ms (驗證測試: --bg-stability-ms=6000)
    bgCfg.enable_yolo            = 1;                    // NPU 人形偵測輔助背景 (驗證測試: --yolo=1)
    std::snprintf(bgCfg.yolo_model_path, sizeof(bgCfg.yolo_model_path), "%s", kYoloModelPath);
    if (!Check(sdk.SetConfig(&bgCfg), "SetConfig(BackgroundControl_v1)")) return 1;

    // ---- (2) 跌倒偵測: FallDetection_v3 ------------------------------------
    VisionSDK::FallDetection_v3 fallCfg;
    fallCfg.header.type    = VisionSDK::ConfigType::FallDetection_v3;
    fallCfg.header.version = 3;                          // 3 = 含 bg_protect_* 與跌倒/離床個別開關 (SDK 2.1.1+), 請固定填 3
    // 人臉偵測
    fallCfg.enable_face_detection       = false;         // [Enable_Face_Detection=0]
    fallCfg.face_detect_interval_frames = 8;             // [Face_Detect_Interval_Frames]
    // 跌倒判斷
    fallCfg.fall_strong_threshold       = 6.0f;          // [Fall_Detect_Strong_Strength] 用於 event.is_strong
    fallCfg.fall_window_size            = 30;            // [Fall_Detect_Frame_History_Length]
    fallCfg.fall_duration               = 5;             // [Fall_Detect_Frame_History_Threshold] 用於 event.confidence
    fallCfg.momentum_calc_type          = 1;             // [Fall_Detect_Momentum_Calc_Type] 0=平均, 1=最大 block
    fallCfg.enable_edge_drop_filter     = true;          // [Enable_Edge_Drop_Filter=1] 畫面邊緣的候選不判跌倒
    fallCfg.projection_use_foreground   = false;         // [Projection_Use_Foreground=0]
    fallCfg.bed_pixel_ratio_threshold   = 0.15f;         // [Fall_Detect_Bed_Pixel_Ratio_Threshold]
    fallCfg.perspective_point_x         = 416;           // [OpticalFlow.PerspectivePointX]
    fallCfg.perspective_point_y         = 474;           // [OpticalFlow.PerspectivePointY]
    fallCfg.opt_flow_frame_distance     = 2;             // [OpticalFlow.CompareFrameDistance]
    // 離床後降低跌倒觸發門檻
    fallCfg.enable_post_bed_exit_threshold     = true;   // [Enable_Post_BedExit_Threshold=1]
    fallCfg.post_bed_exit_threshold_multiplier = 0.7f;   // [Post_BedExit_Threshold_Multiplier]
    // 背景模型
    fallCfg.bg_init_start_frame         = 2;             // [BG_Init_Start_Frame] 初始背景平均起始幀
    fallCfg.bg_init_end_frame           = 5;             // [BG_Init_End_Frame]   初始背景平均結束幀
    fallCfg.bg_diff_threshold           = 18;            // [BG_Diff_Threshold]   SDK 固定 18
    fallCfg.bg_update_interval_frames   = 12;            // [BG_Update_Interval]  SDK 固定 12
    fallCfg.bg_update_alpha             = 0.08f;         // [BG_Update_Alpha]     SDK 固定 0.08
    fallCfg.bed_update_alpha_multiplier = 8.0f;          // [Bed_Update_Alpha_Multiplier]
    fallCfg.bg_protect_max_frames       = 0;             // [BG_Protect_Max_Frames] 0 = 關閉
    fallCfg.bg_protect_min_fg           = 20;            // [BG_Protect_Min_FG]
    fallCfg.enable_save_bg_mask         = true;          // [Enable_Save_BG_Mask=1] 正式版 SDK 一律不寫檔
    // 跌倒 / 離床開關 (SDK 2.1.1+)。實際生效 = 總開關 && 個別開關。
    // 關閉其中一項只會讓該項不再回報 (callback / 事件), 另一項的偵測結果不受影響。
    fallCfg.enable_fall_and_bed_exit    = true;          // 總開關: false = 兩者都停用 (含背景更新)
    fallCfg.enable_fall_detection       = true;          // [Enable_Fall_Detection=1]     跌倒偵測
    fallCfg.enable_bed_exit_detection   = true;          // [Enable_Bed_Exit_Detection=1] 離床偵測
    // 未使用 (照 ini 填值)
    fallCfg.fall_movement_threshold           = 2.5f;    // [Fall_Detect_Minimum_Strength]       未使用
    fallCfg.fall_acceleration_threshold       = -4.0f;   // [Fall_Detect_Acceleration_Threshold] 未使用
    fallCfg.fall_acceleration_upper_threshold = 6.0f;    // [Fall_Detect_Accel_Upper_Threshold]  未使用
    fallCfg.fall_acceleration_lower_threshold = -4.0f;   // [Fall_Detect_Accel_Lower_Threshold]  未使用
    fallCfg.safe_area_ratio_threshold         = 0.5f;    // [Safe_Area_Ratio_Threshold]          未使用
    fallCfg.post_fall_distance_threshold      = 4.0f;    // [Fall_Detect_Post_Fall_Distance_Threshold] 未使用
    fallCfg.post_fall_check_frames            = 5;       // [Fall_Detect_Post_Fall_Check_Frames]  未使用
    fallCfg.min_trigger_area                  = 2000;    // [OpticalFlow.MinTriggerArea]          未使用
    fallCfg.enable_bed_exit_verification      = false;   // [Enable_Bed_Exit_Verification]        未使用
    fallCfg.enable_block_shrink_verification  = false;   // [Enable_Block_Shrink_Verification]    未使用
    if (!Check(sdk.SetConfig(&fallCfg), "SetConfig(FallDetection_v3, pre-Init)")) return 1;

    // ---- (3) Init: 傳入人臉模型路徑 ------------------------------------------
    if (!Check(sdk.Init(kFaceModelPath, 4), "Init")) return 1;

    // ---- (4) 事件錄影: EventRecording_v1  ** 由系統端決定是否開啟 ** -------
    // SDK 2.1.1 起正式版也可開啟 (debug log / 圖片仍一律不寫)。預設關閉, 驗證測試時關閉。
    // 開啟後 (正式版為 chunk 儲存, 只寫 SD 卡):
    //   /mnt/mmcblk1p1/event_record/<session 編號>/
    //     frames/.../chunk_*.raw  每幀依序寫入的滾動暫存 (每檔 128 幀, 約 49MB), 舊的自動回收
    //     evt_*.meta.json         跌倒/離床事件: 記錄 [事件前 pre_frames, 事件後 post_frames]
    //                             的幀範圍, 並保留這些 chunk 不被回收 (一個事件約 250MB)
    //     evt_*_bg.raw / evt_*.analysis.jsonl
    //   - SD 未掛載 / 不可寫 / 空間不足 -> 停用錄影 (不會改寫到其他位置)
    //   - 每次啟動只保留最近 3 個舊 session 目錄, 更舊的 (含事件) 會被刪除 -> 事件請及時搬走
    //   - 事件幀分散在 chunk 檔, 用 read_chunk_event.py 還原成單一 .raw
    VisionSDK::EventRecording_v1 recCfg;
    recCfg.header.type    = VisionSDK::ConfigType::EventRecording_v1;
    recCfg.header.version = 2;
    recCfg.enable         = false;   // true = 開啟事件錄影
    recCfg.pre_frames     = 300;     // 事件前保留幀數
    recCfg.post_frames    = 150;     // 事件後錄製幀數
    recCfg.store_raw      = true;    // false = 事件只寫 json, 不保留 chunk (幀會隨滾動暫存被回收)
    if (!Check(sdk.SetConfig(&recCfg), "SetConfig(EventRecording_v1)")) return 1;

    // ---- (5) 移動估計: MotionEstimation_v1 ---------------------------------
    VisionSDK::MotionEstimation_v1 motionCfg;
    motionCfg.header.type    = VisionSDK::ConfigType::MotionEstimation_v1;
    motionCfg.header.version = 1;
    motionCfg.grid_cols                = 12;             // [Grid_Cols]
    motionCfg.grid_rows                = 16;             // [Grid_Rows]
    motionCfg.block_size               = 16;
    motionCfg.search_range             = 24;
    motionCfg.search_mode              = 1;              // [Search_Mode] 1 = LDSP/SDSP
    motionCfg.enable_block_decay       = true;           // [Enable_Block_Decay=1]
    motionCfg.block_decay_frames       = 4;              // [Block_Decay_Frames]
    motionCfg.enable_block_dilation    = true;           // [Enable_Block_Dilation=1]
    motionCfg.block_dilation_threshold = 2;              // [Block_Dilation_Threshold]
    motionCfg.history_size             = 5;              // [Diff_Check_Range] SDK 固定 2
    motionCfg.block_change_threshold   = 0.03;           // [Block_Difference_Ratio_Threshold] 未使用
    if (!Check(sdk.SetConfig(&motionCfg), "SetConfig(MotionEstimation_v1)")) return 1;

    // ---- (6) 物件抽取 / 追蹤: ObjectExtraction_v1 ---------------------------
    VisionSDK::ObjectExtraction_v1 objCfg;
    objCfg.header.type    = VisionSDK::ConfigType::ObjectExtraction_v1;
    objCfg.header.version = 2;                           // 2 = 含 merge_* / fg_area / kalman 欄位, 請固定填 2
    objCfg.object_extraction_threshold = 2.0f;
    objCfg.object_merge_radius         = 2;              // [Block_Merge_Range]
    objCfg.foreground_merge_radius     = 10;             // [Foreground_Merge_Range]
    objCfg.tracking_mode               = 4;              // [Tracking_Mode]
    objCfg.tracking_ttl                = 30;             // [Tracking_TTL]
    objCfg.tracking_overlap_threshold  = 0.5f;           // [Tracking_Overlap_Threshold]
    objCfg.enable_kalman_predict       = false;          // [Enable_Kalman_Predict=0]
    objCfg.merge_overlapping_enable    = false;          // [Merge_Overlapping_Enable=0]
    objCfg.merge_overlapping_iou       = 0.3f;           // [Merge_Overlapping_IoU]
    objCfg.merge_tracked_enable        = false;          // [Merge_Tracked_Enable=0]
    objCfg.merge_tracked_overlap       = 0.3f;           // [Merge_Tracked_Overlap]
    objCfg.merge_tracked_max_dist      = 0.0f;           // [Merge_Tracked_Max_Dist] 0 = 不限制
    objCfg.use_fg_area                 = false;          // [Use_FG_Area=0]
    objCfg.use_fg_area_trigger         = false;          // [Use_FG_Area_Trigger=0]
    objCfg.min_trigger_fg_area         = 12000;          // [Min_Trigger_FG_Area]
    objCfg.still_lying_fg_area         = 3000;           // [Still_Lying_FG_Area]
    if (!Check(sdk.SetConfig(&objCfg), "SetConfig(ObjectExtraction_v1)")) return 1;

    // ---- (7) 再送一次 FallDetection_v3 (與驗證測試順序相同) -----------------
    if (!Check(sdk.SetConfig(&fallCfg), "SetConfig(FallDetection_v3)")) return 1;

    // ---- (8) 離床偵測: BedExitDetection_v1 ---------------------------------
    // ini 無此段; 驗證測試使用 SDK 內部預設值, 下列數值與其相同。
    VisionSDK::BedExitDetection_v1 bedExitCfg;
    bedExitCfg.header.type    = VisionSDK::ConfigType::BedExitDetection_v1;
    bedExitCfg.header.version = 1;
    bedExitCfg.bed_exit_history_len       = 60;          // 離床判斷看的歷史幀數
    bedExitCfg.bed_exit_min_inside_ratio  = 0.6f;        // 未使用
    bedExitCfg.bed_exit_min_outside_ratio = 0.6f;        // 未使用
    if (!Check(sdk.SetConfig(&bedExitCfg), "SetConfig(BedExitDetection_v1)")) return 1;

    // ---- (9) 影像相關: ImageRelated_v1 -------------------------------------
    VisionSDK::ImageRelated_v1 imgCfg;
    imgCfg.header.type    = VisionSDK::ConfigType::ImageRelated_v1;
    imgCfg.header.version = 1;
    imgCfg.expected_frame_interval_ms  = 33;             // [Validation.Expected_Frame_Interval] 只影響 log
    imgCfg.frame_interval_tolerance_ms = 10;             // [Validation.Frame_Interval_Tolerance]
    imgCfg.enable_draw_bg_noise        = false;
    imgCfg.enable_save_images          = false;
    if (!Check(sdk.SetConfig(&imgCfg), "SetConfig(ImageRelated_v1)")) return 1;

    // ---- (10) 床區: 跌倒 (床上不判跌倒) 與離床判斷共用 ----------------------
    sdk.SetBedRegion(kBedRegion);

    //<<<<<<<<<< [SDK 參數設定 END] <<<<<<<<<<

    // ---- 事件 callback: 在 ProcessNextFrame() 內同步呼叫, 每幀一次 -----------
    sdk.RegisterVisionSDKCallback([](const VisionSDK::VisionSDKEvent& e) {
        if (e.is_fall_detected)
            std::cout << "frame " << e.frame_index << ": FALL (strong=" << e.is_strong
                      << ", confidence=" << e.confidence << ")\n";
        if (e.is_bed_exit)
            std::cout << "frame " << e.frame_index << ": BED EXIT\n";
    });

    // ---- 主迴圈: 範例從 .gray 檔讀幀, 系統端請換成相機影像 --------------------
    FILE* fp = std::fopen(gray_path.c_str(), "rb");
    if (!fp) {
        std::cerr << "Cannot open " << gray_path << "\n";
        sdk.Release();
        return 1;
    }
    std::vector<unsigned char> frame(static_cast<size_t>(width) * height * channels);
    uint64_t timestamp_ms = 0;
    int frames = 0;
    while (std::fread(frame.data(), 1, frame.size(), fp) == frame.size()) {
        timestamp_ms += frame_period_ms;                 // 實機請用相機的擷取時間 (ms)
        if (!Check(sdk.SetInputMemory(frame.data(), width, height, channels, timestamp_ms),
                   "SetInputMemory")) break;
        if (!Check(sdk.ProcessNextFrame(), "ProcessNextFrame")) break;
        ++frames;
    }
    std::fclose(fp);

    std::cout << "Processed " << frames << " frames.\n";
    sdk.Release();
    return 0;
}
