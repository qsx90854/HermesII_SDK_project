#include "../file_output_policy.h"
// Legacy ONNX builds keep their existing shared-feature behavior.
#if defined(HERMES_ENABLE_ONNX_PERSON) || defined(HERMES_ENABLE_NPU_PERSON)
#ifndef HERMES_ENABLE_PERSON
#define HERMES_ENABLE_PERSON 1
#endif
#endif
#ifdef HERMES_ENABLE_NPU_PERSON
#include "../ai/npu_runtime.h"
#endif
#include "fall_detector.h"
#include "stage_timing.h"
#include "eligibility_diagnostics.h"
#include "trigger_edge_policy.h"
#include "fall_safety.h"
#include "identity_a.h"
#ifdef HERMES_ENABLE_PERSON
#include "person_bg_controller.h"

#endif
#ifdef HERMES_BG_STABILITY
#include "bg_stability.h"
#endif
#include "../tracking/kalman_filter.h"
#include "../tracking/hungarian.h"
#include <cmath> // sqrt, abs
#include <algorithm> // min, max
#include <limits>
#include <chrono>
#include <iostream>
#include <fstream>
#include <set>
#include <vector>
#include <sstream>
#include <deque>
#include <map>
#include <set>
#include <queue>

#include <cstdio>
#include <sys/stat.h>
#include <sys/types.h>
#include <cstring>
#include <climits>
#define ENABLE_DEBUG_FRAME_SAVE 0 // Feature to save current frame as JPG every 3 frames

int ggap = 1;
// Define this to 1 to enable debug prints in this file, or 0 to suppress them
#ifndef ENABLE_DEBUG_PRINT
#define ENABLE_DEBUG_PRINT 0
#endif

// Profiling is opt-in when debug output is disabled. Both timer systems use it.
#ifndef ENABLE_PERF_PROFILING
#define ENABLE_PERF_PROFILING ENABLE_DEBUG_PRINT
#endif

#if ENABLE_DEBUG_PRINT
#define DEBUG_PRINT(...) do { \
    FILE* dbg_file = hermes_io::enabled() ? fopen("fall_debugp.log", "a") : nullptr; \
    if (dbg_file) { \
        fprintf(dbg_file, __VA_ARGS__); \
        fclose(dbg_file); \
    } \
} while (0)
#else
#define DEBUG_PRINT(...) do {} while (0)
#endif

using namespace std;

// MotionObject::trajectory 上限 (2026-08-28)。
// 這條軌跡每幀 push 一點,而且在 tracking 關聯時會整條複製給下一幀
// (current[i].trajectory = previous[j].trajectory)。原本沒有任何上限,所以一個
// 長時間存在的 track(例如躺在床上不動的人)會讓它線性成長:記憶體是 O(n),
// 每幀的複製成本也是 O(n) => 整體 O(n^2)。板子上 7fps 連續跑數小時就會累積到
// 數百 MB 並拖慢每一幀;PC 上用幾分鐘的 .gray 回放做演算法驗證則完全看不到。
//
// 目前全專案沒有任何程式碼「讀取」trajectory 的內容(只有 push_back、整體複製,
// 以及 mode 1 用 .empty() 判斷是不是全新物件),所以限制長度不會改變任何偵測
// 結果 —— 上限 > 0 就能保證 .empty() 的語意不變。
static const size_t kMaxTrajectoryPoints = 120;

// push 一個軌跡點並維持長度上限。超出時丟掉最舊的點(保留最近的軌跡)。
static inline void PushTrajectoryPoint(VisionSDK::MotionObject& obj, int x, int y) {
    obj.trajectory.push_back({x, y});
    if (obj.trajectory.size() > kMaxTrajectoryPoints) {
        obj.trajectory.erase(obj.trajectory.begin(),
                             obj.trajectory.begin() +
                                 (obj.trajectory.size() - kMaxTrajectoryPoints));
    }
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../../include/stb_image_write.h"
#ifdef HERMES_ENABLE_PERSON
#include "fg_replay_writer.h"
#endif

namespace VisionSDK {

namespace {

// =========================================================
// Homography Utilities (Manual Implementation)
// =========================================================
// Gaussian elimination solver for Ax=b
bool solveLinearSystem(int N, const float* A, const float* b, float* x) {
    std::vector<float> M(N * (N + 1));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) M[i * (N + 1) + j] = A[i * N + j];
        M[i * (N + 1) + N] = b[i];
    }
    for (int i = 0; i < N; ++i) {
        int pivot = i;
        for (int j = i + 1; j < N; ++j) {
            if (std::abs(M[j * (N + 1) + i]) > std::abs(M[pivot * (N + 1) + i])) pivot = j;
        }
        if (std::abs(M[pivot * (N + 1) + i]) < 1e-6) return false;
        if (pivot != i) {
            for (int k = i; k <= N; ++k) std::swap(M[i * (N + 1) + k], M[pivot * (N + 1) + k]);
        }
        float div = M[i * (N + 1) + i];
        for (int k = i; k <= N; ++k) M[i * (N + 1) + k] /= div;
        for (int j = 0; j < N; ++j) {
            if (i != j) {
                float mul = M[j * (N + 1) + i];
                for (int k = i; k <= N; ++k) M[j * (N + 1) + k] -= mul * M[i * (N + 1) + k];
            }
        }
    }
    for (int i = 0; i < N; ++i) x[i] = M[i * (N + 1) + N];
    return true;
}

// Compute Homography Matrix H (3x3) using 4 point correspondences
bool computeHomography(const std::vector<std::pair<int, int>>& src_points, float target_w, float target_h, float H[9]) {
    if (src_points.size() != 4) return false;
    float dst_x[] = {0.0f, target_w, target_w, 0.0f};
    float dst_y[] = {0.0f, 0.0f, target_h, target_h};
    float A[64] = {0};
    float b[8] = {0};
    for (int i = 0; i < 4; ++i) {
        float sx = (float)src_points[i].first;
        float sy = (float)src_points[i].second;
        float dx = dst_x[i];
        float dy = dst_y[i];
        int r1 = 2 * i;
        A[r1*8+0]=sx; A[r1*8+1]=sy; A[r1*8+2]=1.0f; A[r1*8+6]=-sx*dx; A[r1*8+7]=-sy*dx; b[r1]=dx;
        int r2 = 2 * i + 1;
        A[r2*8+3]=sx; A[r2*8+4]=sy; A[r2*8+5]=1.0f; A[r2*8+6]=-sx*dy; A[r2*8+7]=-sy*dy; b[r2]=dy;
    }
    float x[8];
    if (!solveLinearSystem(8, A, b, x)) return false;
    H[0]=x[0]; H[1]=x[1]; H[2]=x[2]; H[3]=x[3]; H[4]=x[4]; H[5]=x[5]; H[6]=x[6]; H[7]=x[7]; H[8]=1.0f;
    return true;
}

void projectPoint(float u, float v, const float H[9], float& x, float& y) {
    float z = H[6] * u + H[7] * v + H[8];
    if (std::abs(z) > 1e-4) {
        x = (H[0] * u + H[1] * v + H[2]) / z;
        y = (H[3] * u + H[4] * v + H[5]) / z;
    } else { x = 0; y = 0; }
}

// =========================================================
// Visualization Utilities (RGB)
// =========================================================
static void drawRectangleGray(uint8_t* data, int w, int h, int x1, int y1, int x2, int y2, uint8_t color, int thickness = 3) {
    if (!data || w <= 0 || h <= 0) return;
    for (int t = 0; t < thickness; ++t) {
        int nx1 = x1 + t;
        int ny1 = y1 + t;
        int nx2 = x2 - t;
        int ny2 = y2 - t;
        if (nx1 > nx2 || ny1 > ny2) break;
        
        for (int x = nx1; x <= nx2; ++x) {
            if (x >= 0 && x < w) {
                if (ny1 >= 0 && ny1 < h) data[ny1 * w + x] = color;
                if (ny2 >= 0 && ny2 < h) data[ny2 * w + x] = color;
            }
        }
        for (int y = ny1; y <= ny2; ++y) {
            if (y >= 0 && y < h) {
                if (nx1 >= 0 && nx1 < w) data[y * w + nx1] = color;
                if (nx2 >= 0 && nx2 < w) data[y * w + nx2] = color;
            }
        }
    }
}

static void save_debug_gray_bmp(const char* filename, const unsigned char* data, int w, int h) {
    if (!data) return;
    if(!hermes_io::enabled()) return;
    FILE* f = fopen(filename, "wb");
    if (!f) return;

    int padSize  = (4 - (w * 3) % 4) % 4;
    int filesize = 54 + (w * 3 + padSize) * h;

    unsigned char fileHdr[14] = {'B','M', 0,0,0,0, 0,0, 0,0, 54,0,0,0};
    unsigned char infoHdr[40] = {40,0,0,0, 0,0,0,0, 0,0,0,0, 1,0, 24,0};

    // 填入檔案大小
    fileHdr[2] = (unsigned char)(filesize);
    fileHdr[3] = (unsigned char)(filesize >> 8);
    fileHdr[4] = (unsigned char)(filesize >> 16);
    fileHdr[5] = (unsigned char)(filesize >> 24);

    // 填入寬高
    infoHdr[4] = (unsigned char)(w);
    infoHdr[5] = (unsigned char)(w >> 8);
    infoHdr[6] = (unsigned char)(w >> 16);
    infoHdr[7] = (unsigned char)(w >> 24);
    infoHdr[8] = (unsigned char)(h);
    infoHdr[9] = (unsigned char)(h >> 8);
    infoHdr[10] = (unsigned char)(h >> 16);
    infoHdr[11] = (unsigned char)(h >> 24);

    fwrite(fileHdr, 1, 14, f);
    fwrite(infoHdr, 1, 40, f);

    unsigned char pad[3] = {0,0,0};
    unsigned char* rowBuffer = (unsigned char*)malloc(w * 3);

    for (int i = 0; i < h; i++) {
        // BMP 預設由下而上儲存
        int y = h - 1 - i;
        const unsigned char* srcRow = data + (y * w);
        
        for (int j = 0; j < w; j++) {
            rowBuffer[j * 3 + 0] = srcRow[j]; // B
            rowBuffer[j * 3 + 1] = srcRow[j]; // G
            rowBuffer[j * 3 + 2] = srcRow[j]; // R
        }
        fwrite(rowBuffer, 1, w * 3, f);
        if (padSize > 0) fwrite(pad, 1, padSize, f);
    }

    free(rowBuffer);
    fclose(f);
}

static void drawRectRGB(uint8_t* data, int w, int h, int x1, int y1, int x2, int y2, uint8_t r, uint8_t g, uint8_t b) {
    if (x1 < 0) x1 = 0;
    if (y1 < 0) y1 = 0;
    if (x2 >= w) x2 = w - 1;
    if (y2 >= h) y2 = h - 1;
    for (int x = x1; x <= x2; ++x) {
        int idx1 = (y1 * w + x) * 3;
        int idx2 = (y2 * w + x) * 3;
        data[idx1] = r; data[idx1+1] = g; data[idx1+2] = b;
        data[idx2] = r; data[idx2+1] = g; data[idx2+2] = b;
    }
    for (int y = y1; y <= y2; ++y) {
        int idx1 = (y * w + x1) * 3;
        int idx2 = (y * w + x2) * 3;
        data[idx1] = r; data[idx1+1] = g; data[idx1+2] = b;
        data[idx2] = r; data[idx2+1] = g; data[idx2+2] = b;
    }
}

static void drawRectGray(uint8_t* data, int w, int h, int x1, int y1, int x2, int y2, uint8_t val) {
    if (x1 < 0) x1 = 0;
    if (y1 < 0) y1 = 0;
    if (x2 >= w) x2 = w - 1;
    if (y2 >= h) y2 = h - 1;
    for (int x = x1; x <= x2; ++x) {
        data[y1 * w + x] = val;
        data[y2 * w + x] = val;
    }
    for (int y = y1; y <= y2; ++y) {
        data[y * w + x1] = val;
        data[y * w + x2] = val;
    }
}

#if 0
struct ObjectFeatures {
    int area;          // 面積 (pixel count)
    float cx, cy;      // 重心
    float angle;       // 角度
    float major, minor;// 長短軸
};
#endif
// 假設 mask 已經是上面 NEON 算出來的 0/255 陣列
// width, height: 影像尺寸
// minArea: 過濾噪點用
// Update Signature




// // Update Signature
// std::vector<::VisionSDK::ObjectFeatures> find_objects_optimized(const uint8_t* mask, int width, int height, int minArea, int merge_radius) {
//     std::vector<::VisionSDK::ObjectFeatures> results;
    
//     struct BlobData {
//         long long sum_x, sum_y;
//         int count;
//         int min_x, max_x, min_y, max_y;
//         std::vector<int> pixels;
//         bool merged;
//     };

//     // 1. Optimized Two-Pass CCL (Connected Component Labeling)
//     static std::vector<int> labels;
//     if (labels.size() != (size_t)(width * height)) {
//         labels.assign(width * height, 0);
//     } else {
//         std::fill(labels.begin(), labels.end(), 0);
//     }

//     std::vector<int> equiv;
//     equiv.push_back(0); // Background label
//     int next_label = 1;

//     // Pass 1: Labeling & Equivalence Recording (4-Connectivity)
//     for (int y = 0; y < height; ++y) {
//         int row_ptr = y * width;
//         for (int x = 0; x < width; ++x) {
//             int idx = row_ptr + x;
//             if (mask[idx] == 255) {
//                 int left = (x > 0) ? labels[idx - 1] : 0;
//                 int top  = (y > 0) ? labels[idx - width] : 0;

//                 if (left == 0 && top == 0) {
//                     labels[idx] = next_label;
//                     equiv.push_back(next_label);
//                     next_label++;
//                 } else if (left != 0 && top == 0) {
//                     labels[idx] = left;
//                 } else if (left == 0 && top != 0) {
//                     labels[idx] = top;
//                 } else {
//                     labels[idx] = left;
//                     if (left != top) {
//                         int root_l = left; while (equiv[root_l] != root_l) root_l = equiv[root_l];
//                         int root_t = top;  while (equiv[root_t] != root_t) root_t = equiv[root_t];
//                         if (root_l != root_t) {
//                             if (root_l < root_t) equiv[root_t] = root_l;
//                             else equiv[root_l] = root_t;
//                         }
//                     }
//                 }
//             }
//         }
//     }
    
//     // Flatten equivalence table
//     for (int i = 1; i < (int)equiv.size(); ++i) {
//         int r = i;
//         while (equiv[r] != r) r = equiv[r];
//         equiv[i] = r;
//     }

//     // Pass 2: Collect statistics and group into roots
//     std::vector<int> root_to_blob_idx(next_label, -1);
//     std::vector<BlobData> blobs;

//     for (int y = 0; y < height; ++y) {
//         int row_ptr = y * width;
//         for (int x = 0; x < width; ++x) {
//             int idx = row_ptr + x;
//             int lbl = labels[idx];
//             if (lbl != 0) {
//                 int root = equiv[lbl];
//                 int b_idx = root_to_blob_idx[root];
//                 if (b_idx == -1) {
//                     b_idx = (int)blobs.size();
//                     root_to_blob_idx[root] = b_idx;
//                     BlobData b;
//                     b.sum_x = 0; b.sum_y = 0; b.count = 0;
//                     b.min_x = x; b.max_x = x; b.min_y = y; b.max_y = y;
//                     b.merged = false;
//                     blobs.push_back(b);
//                 }
                
//                 BlobData& blob = blobs[b_idx];
//                 blob.sum_x += x;
//                 blob.sum_y += y;
//                 blob.count++;
//                 blob.pixels.push_back(idx);
//                 if (x < blob.min_x) blob.min_x = x;
//                 if (x > blob.max_x) blob.max_x = x;
//                 if (y < blob.min_y) blob.min_y = y;
//                 if (y > blob.max_y) blob.max_y = y;
//             }
//         }
//     }

//     // 2. BBox Expansion Merging
//     int expansion = merge_radius;
//     bool changed = true;
//     while (changed) {
//         changed = false;
//         for (int i = 0; i < (int)blobs.size(); ++i) {
//             if (blobs[i].merged) continue;
//             for (int j = i + 1; j < (int)blobs.size(); ++j) {
//                 if (blobs[j].merged) continue;

//                 // NEW: Only allow merging if BOTH objects are substantial (> 30 pixels).
//                 // This prevents small noise points from chaining together or "bridging" large objects.
//                 if (blobs[i].count <= 30 || blobs[j].count <= 30) continue;

//                 if (!(blobs[i].max_x + expansion < blobs[j].min_x - expansion ||
//                       blobs[i].min_x - expansion > blobs[j].max_x + expansion ||
//                       blobs[i].max_y + expansion < blobs[j].min_y - expansion ||
//                       blobs[i].min_y - expansion > blobs[j].max_y + expansion)) {
                    
//                     blobs[i].sum_x += blobs[j].sum_x;
//                     blobs[i].sum_y += blobs[j].sum_y;
//                     blobs[i].count += blobs[j].count;
//                     blobs[i].min_x = std::min(blobs[i].min_x, blobs[j].min_x);
//                     blobs[i].max_x = std::max(blobs[i].max_x, blobs[j].max_x);
//                     blobs[i].min_y = std::min(blobs[i].min_y, blobs[j].min_y);
//                     blobs[i].max_y = std::max(blobs[i].max_y, blobs[j].max_y);
//                     blobs[i].pixels.insert(blobs[i].pixels.end(), blobs[j].pixels.begin(), blobs[j].pixels.end());

//                     blobs[j].merged = true;
//                     changed = true;
//                 }
//             }
//         }
//     }

//     // 3. Output results (Skip moments for Case 5)
//     // solidity filter: pixel_count / bounding_box_area > 0.05 (5%)
//     for (auto& blob : blobs) {
//         float bW = (float)(blob.max_x - blob.min_x + 1);
//         float bH = (float)(blob.max_y - blob.min_y + 1);
//         float solidity = (float)blob.count / (bW * bH);
        
//         if (!blob.merged && blob.count > minArea && blob.count >= 50 && solidity > 0.05f) {
//             ::VisionSDK::ObjectFeatures obj;
//             obj.id = (int)results.size();
//             obj.area = blob.count;
//             obj.cx = (float)blob.sum_x / blob.count;
//             obj.cy = (float)blob.sum_y / blob.count;
//             obj.major = 0.0f;
//             obj.minor = 0.0f;
//             obj.angle = 0.0f;
//             obj.pixels = std::move(blob.pixels);
//             results.push_back(obj);
//         }
//     }

//     return results;
// }
struct BlobData {
        long long sum_x, sum_y;
        int count;
        int min_x, max_x, min_y, max_y;
        std::vector<int> root_labels; // 改為只記錄標籤 ID，不存海量像素
        bool merged;
    };
std::vector<::VisionSDK::ObjectFeatures> find_objects_optimized(const uint8_t* mask, int width, int height, int minArea, int merge_radius) 
{
    std::vector<::VisionSDK::ObjectFeatures> results;
    static std::vector<int> labels;
    if (labels.size() != (size_t)(width * height)) {
        labels.assign(width * height, 0);
    } else {
        std::fill(labels.begin(), labels.end(), 0);
    }

    std::vector<int> equiv;
    equiv.push_back(0); // Background
    int next_label = 1;

    // 1. Pass 1: Labeling & Equivalence Recording (4-Connectivity)
    for (int y = 0; y < height; ++y) {
        int row_ptr = y * width;
        for (int x = 0; x < width; ++x) {
            int idx = row_ptr + x;
            if (mask[idx] == 255) {
                int left = (x > 0) ? labels[idx - 1] : 0;
                int top  = (y > 0) ? labels[idx - width] : 0;

                if (left == 0 && top == 0) {
                    labels[idx] = next_label;
                    equiv.push_back(next_label);
                    next_label++;
                } else if (left != 0 && top == 0) {
                    labels[idx] = left;
                } else if (left == 0 && top != 0) {
                    labels[idx] = top;
                } else {
                    labels[idx] = left;
                    if (left != top) {
                        // 加入路徑壓縮 (Path Compression) 的優化
                        int root_l = left; 
                        while (equiv[root_l] != root_l) root_l = equiv[root_l];
                        int root_t = top;  
                        while (equiv[root_t] != root_t) root_t = equiv[root_t];
                        
                        if (root_l != root_t) {
                            if (root_l < root_t) equiv[root_t] = root_l;
                            else equiv[root_l] = root_t;
                        }
                    }
                }
            }
        }
    }
    
    // Flatten equivalence table
    for (int i = 1; i < (int)equiv.size(); ++i) {
        int r = i;
        while (equiv[r] != r) r = equiv[r];
        equiv[i] = r;
    }

    // 2. Pass 2: Collect statistics ONLY (無記憶體動態配置)
    std::vector<int> root_to_blob_idx(next_label, -1);
    std::vector<BlobData> initial_blobs;

    for (int y = 0; y < height; ++y) {
        int row_ptr = y * width;
        for (int x = 0; x < width; ++x) {
            int lbl = labels[row_ptr + x];
            if (lbl != 0) {
                int root = equiv[lbl];
                int b_idx = root_to_blob_idx[root];
                if (b_idx == -1) {
                    b_idx = (int)initial_blobs.size();
                    root_to_blob_idx[root] = b_idx;
                    BlobData b;
                    b.sum_x = 0; b.sum_y = 0; b.count = 0;
                    b.min_x = x; b.max_x = x; b.min_y = y; b.max_y = y;
                    b.merged = false;
                    b.root_labels.push_back(root); // 只存 root ID
                    initial_blobs.push_back(b);
                }
                
                BlobData& blob = initial_blobs[b_idx];
                blob.sum_x += x;
                blob.sum_y += y;
                blob.count++;
                if (x < blob.min_x) blob.min_x = x;
                if (x > blob.max_x) blob.max_x = x;
                if (y < blob.min_y) blob.min_y = y;
                if (y > blob.max_y) blob.max_y = y;
            }
        }
    }

    // 3. 提前過濾 (Early Filtering) - 這是解決雜訊耗時的關鍵！
    std::vector<BlobData> valid_blobs;
    valid_blobs.reserve(initial_blobs.size()); // 避免重複配置
    for (auto& b : initial_blobs) {
        // 因為你的邏輯是 count <= 30 不參與合併，所以直接過濾掉
        if (b.count > 10) {
            valid_blobs.push_back(std::move(b));
        }
    }

    // 4. BBox Expansion Merging (此時 N 已經非常小)
    int expansion = merge_radius;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = 0; i < (int)valid_blobs.size(); ++i) {
            if (valid_blobs[i].merged) continue;
            for (int j = i + 1; j < (int)valid_blobs.size(); ++j) {
                if (valid_blobs[j].merged) continue;

                if (!(valid_blobs[i].max_x + expansion < valid_blobs[j].min_x - expansion ||
                      valid_blobs[i].min_x - expansion > valid_blobs[j].max_x + expansion ||
                      valid_blobs[i].max_y + expansion < valid_blobs[j].min_y - expansion ||
                      valid_blobs[i].min_y - expansion > valid_blobs[j].max_y + expansion)) {
                    
                    valid_blobs[i].sum_x += valid_blobs[j].sum_x;
                    valid_blobs[i].sum_y += valid_blobs[j].sum_y;
                    valid_blobs[i].count += valid_blobs[j].count;
                    valid_blobs[i].min_x = std::min(valid_blobs[i].min_x, valid_blobs[j].min_x);
                    valid_blobs[i].max_x = std::max(valid_blobs[i].max_x, valid_blobs[j].max_x);
                    valid_blobs[i].min_y = std::min(valid_blobs[i].min_y, valid_blobs[j].min_y);
                    valid_blobs[i].max_y = std::max(valid_blobs[i].max_y, valid_blobs[j].max_y);
                    
                    // 合併 root IDs，而不是海量的像素點
                    valid_blobs[i].root_labels.insert(
                        valid_blobs[i].root_labels.end(), 
                        valid_blobs[j].root_labels.begin(), 
                        valid_blobs[j].root_labels.end()
                    );

                    valid_blobs[j].merged = true;
                    changed = true;
                }
            }
        }
    }

    // 5. 準備最終結果與反向映射表
    std::vector<int> root_to_result_id(next_label, -1);
    
    for (auto& blob : valid_blobs) {
        float bW = (float)(blob.max_x - blob.min_x + 1);
        float bH = (float)(blob.max_y - blob.min_y + 1);
        float solidity = (float)blob.count / (bW * bH);
        
        if (!blob.merged && blob.count > minArea && blob.count >= 50 && solidity > 0.05f) {
            ::VisionSDK::ObjectFeatures obj;
            obj.id = (int)results.size();
            obj.area = blob.count;
            obj.cx = (float)blob.sum_x / blob.count;
            obj.cy = (float)blob.sum_y / blob.count;
            obj.min_x = blob.min_x; obj.min_y = blob.min_y;   // NEW: precomputed bbox
            obj.max_x = blob.max_x; obj.max_y = blob.max_y;
            obj.major = 0.0f;
            obj.minor = 0.0f;
            obj.angle = 0.0f;
            
            // 預先分配足夠的記憶體給像素，避免 vector 在 push_back 時不斷 reallocate
            obj.pixels.reserve(blob.count);
            // NOTE(perf/A1): pixel_dx/dy/dir intentionally NOT sized here. They are never
            // read anywhere in the SDK (.so) -- only the external demo examples touch them,
            // and only ever saw the all-zero fill this used to write. Leaving them empty
            // avoids 3 alloc+memset of blob.count floats per object per frame; detection
            // output is byte-identical.
            
            // 建立查表，讓收集像素時可以 $O(1)$ 找到該塞進哪個 result
            for (int r : blob.root_labels) {
                root_to_result_id[r] = obj.id;
            }
            
            results.push_back(std::move(obj));
        }
    }

    // 6. 最終掃描：一次性收集所有存活物件的像素 (Deferred Pixel Collection)
    for (int i = 0; i < width * height; ++i) {
        int lbl = labels[i];
        if (lbl != 0) {
            int root = equiv[lbl];
            int res_id = root_to_result_id[root];
            if (res_id != -1) {
                results[res_id].pixels.push_back(i);
            }
        }
    }

    return results;
}
} // anonymous namespace

// ==================================================================================
//  Helpers & Profiler (from C_V2_EDGE.cpp)
// ==================================================================================


// Restore getObjectBoundingBoxPixels (Used for Logging)
static void getObjectBoundingBoxPixels(const MotionObject& obj, int grid_cols, int grid_rows, 
                                       int frame_width, int frame_height,
                                       int& out_bbox_width, int& out_bbox_height, 
                                       int& out_min_x, int& out_min_y,
                                       int& out_max_x, int& out_max_y) {
    // Calculate block dimensions
    int block_width = frame_width / grid_cols;
    int block_height = frame_height / grid_rows;
    
    // Find min/max block indices
    int min_block_x = INT_MAX; int max_block_x = INT_MIN;
    int min_block_y = INT_MAX; int max_block_y = INT_MIN;
    
    for (int block_idx : obj.blocks) {
        int block_row = block_idx / grid_cols;
        int block_col = block_idx % grid_cols;
        
        min_block_x = std::min(min_block_x, block_col);
        max_block_x = std::max(max_block_x, block_col);
        min_block_y = std::min(min_block_y, block_row);
        max_block_y = std::max(max_block_y, block_row);
    }
    
    if (obj.blocks.empty()) {
        out_bbox_width = 0;
        out_bbox_height = 0;
        out_min_x = out_min_y = out_max_x = out_max_y = 0;
        return;
    }
    
    // Convert to pixel coordinates
    out_min_x = min_block_x * block_width;
    out_min_y = min_block_y * block_height;
    out_max_x = (max_block_x + 1) * block_width;  // +1 to get right edge of block
    out_max_y = (max_block_y + 1) * block_height; // +1 to get bottom edge of block
    
    // Safety Clamping: Ensure coordinates are within image bounds
    if (out_max_x >= frame_width) out_max_x = frame_width - 1;
    if (out_max_y >= frame_height) out_max_y = frame_height - 1;
    if (out_min_x < 0) out_min_x = 0;
    if (out_min_y < 0) out_min_y = 0;

    out_bbox_width = out_max_x - out_min_x;
    out_bbox_height = out_max_y - out_min_y;
}

static void getObjectFeatureBoundingBox(const ::VisionSDK::ObjectFeatures& obj, int width, int height,
                                        int& out_min_x, int& out_min_y, int& out_max_x, int& out_max_y) {
    if (obj.pixels.empty()) {
        out_min_x = out_min_y = out_max_x = out_max_y = 0;
        return;
    }
    out_min_x = width; out_max_x = 0;
    out_min_y = height; out_max_y = 0;
    for (int idx : obj.pixels) {
        int x = idx % width;
        int y = idx / width;
        if (x < out_min_x) out_min_x = x;
        if (x > out_max_x) out_max_x = x;
        if (y < out_min_y) out_min_y = y;
        if (y > out_max_y) out_max_y = y;
    }
}

#if ENABLE_PERF_PROFILING
struct FunctionTimer {
    std::map<std::string, double> total_ms;
    std::map<std::string, uint64_t> calls;

    inline void add(const std::string& name, double ms) {
        total_ms[name] += ms;
        calls[name] += 1ULL;
    }
};

struct TimerGuard {
    FunctionTimer* prof;
    std::string name;
    std::chrono::high_resolution_clock::time_point t0;
    TimerGuard(FunctionTimer& p, const std::string& n) : prof(&p), name(n), t0(std::chrono::high_resolution_clock::now()) {}
    ~TimerGuard() {
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;
        prof->add(name, ms);
    }
};

#else
struct FunctionTimer {};
struct TimerGuard {
    TimerGuard(FunctionTimer&, const char*) noexcept {}
};
#endif

static FunctionTimer g_perf_timer;

// ==================================================================================
//  OptimizedBlockMotionEstimator (from C_V2_EDGE.cpp)
// ==================================================================================

class OptimizedBlockMotionEstimator {
    const bool exclude_top_=hermes_safety::flag("HERMES_EXCLUDE_TOP_ROW");
public:
    OptimizedBlockMotionEstimator(int h_blocks, int v_blocks, int block_sz, int sr)
    : horizontal_blocks(h_blocks), vertical_blocks(v_blocks),
      block_size(block_sz), search_range(sr), diff_check_range(5) 
    {
        block_active_counters.assign(h_blocks * v_blocks, 0);
    }

    void setDiffCheckRange(int n) { diff_check_range = n; }
    void setSearchMode(int mode) { search_algo_mode = mode; }
    void setBlockDecay(bool enable, int frames) { 
        enable_block_decay = enable; 
        block_decay_max_frames = frames; 
        DEBUG_PRINT("DEBUG: setBlockDecay enable=%d frames=%d\n", enable, frames);
    }

    void setBlockDilation(bool enable) {
        enable_block_dilation = enable;
    }

    void blockBasedMotionEstimation(const ::Image& curr_frame_in,
                                    std::vector<MotionVector>& motion_vectors,
                                    std::vector<BlockPosition>& positions,            
                                    std::vector<bool>& changed_blocks_mask,
                                    std::vector<::Image>& active_blocks,
                                    std::vector<int>& active_indices,
                                    int dilation_threshold = 2)
    {
        // TimerGuard total_t(profiler, "blockBasedMotionEstimation_total");

        motion_vectors.clear();
        positions.clear();
        changed_blocks_mask.clear();
        active_blocks.clear();
        active_indices.clear();

        const int total_blocks = horizontal_blocks * vertical_blocks;
        
        if (prev_frames.empty()) 
        {
            buildPositionsOnce(curr_frame_in, positions_cache);
            positions.assign(positions_cache.begin(), positions_cache.end());
            motion_vectors.assign(total_blocks, MotionVector(0, 0));
            changed_blocks_mask.assign(total_blocks, false);
            prev_frames.push_back(curr_frame_in.clone());
            return;
        }

        const ::Image& prev_frame_ref = prev_frames.back(); // For motion estimation (t-1)

        const ::Image& curr_frame = curr_frame_in;

        if ((int)positions_cache.size() != total_blocks) {
             buildPositionsOnce(curr_frame, positions_cache);
        }
        positions = positions_cache;

        // --- Change Detection ---
        // --- Change Detection ---
        changed_blocks_mask.assign(total_blocks, false);
        detectChangedBlocks(prev_frames, curr_frame, changed_blocks_mask, 0.05, dilation_threshold);

        // --- Block Decay Logic ---
        if (enable_block_decay) {
            // DEBUG_PRINT("DEBUG: Applying Block Decay...\n");
            if ((int)block_active_counters.size() != total_blocks) {
                block_active_counters.assign(total_blocks, 0);
            }

            for (int i = 0; i < total_blocks; ++i) {
                if (changed_blocks_mask[i]) {
                    // Reset counter if block is naturally active
                    block_active_counters[i] = block_decay_max_frames;
                } else if (block_active_counters[i] > 0) {
                    // Decrease counter and FORCE active
                    block_active_counters[i]--;
                    changed_blocks_mask[i] = true;
                }
            }
        }

        if(exclude_top_)for(int i=0;i<horizontal_blocks;++i){changed_blocks_mask[i]=false;if(i<int(block_active_counters.size()))block_active_counters[i]=0;}
        // --- ROI Creation & Motion Estimation ---
        // Zero-copy: Avoid creating 'active_blocks' which are deep copies.
        // Instead, we just iterate indices and pass pointers.
        
        // divideActiveBlocks logic is simple: if changed_mask[i] is true, it's active.
        // We can just iterate directly.
        motion_vectors.assign(total_blocks, MotionVector(0, 0));

        const uint8_t* curr_data = curr_frame.getData();
        int curr_stride = curr_frame.width();

        for (int i = 0; i < total_blocks; ++i) {
             if (!changed_blocks_mask[i]) continue;
             
             const BlockPosition& pos = positions_cache[i];
             int bw = pos.x_end - pos.x_start;
             int bh = pos.y_end - pos.y_start;
             
             // Point to ROI in current frame
             const uint8_t* block_ptr = curr_data + pos.y_start * curr_stride + pos.x_start;

             int dx = 0, dy = 0, sad = 0;
             optimizedMotionEstimation(block_ptr, curr_stride, prev_frame_ref,
                                       pos.x_start, pos.y_start,
                                       bh, bw, dx, dy, sad, i);

             motion_vectors[i] = MotionVector(dx, dy);
        }

        updateMotionHistoryFast(motion_vectors);
        prev_frames.push_back(curr_frame.clone());
        if((int)prev_frames.size() > diff_check_range) prev_frames.pop_front();
    }

    FunctionTimer profiler;

    void PrintTimings() {
#if ENABLE_PERF_PROFILING
         if (ENABLE_DEBUG_PRINT) std::cout << "\n=== AVG TIMINGS ===\n";
         for(auto& kv : profiler.total_ms) {
             uint64_t count = profiler.calls[kv.first];
             if (ENABLE_DEBUG_PRINT) std::cout << kv.first << ": " << kv.second << " ms (Calls: " << count << ")\n";
         }
#endif
    }

private:
    int horizontal_blocks;
    int vertical_blocks;
    int block_size;
    int search_range;
    int diff_check_range;
    int search_algo_mode = 1; // Default to LDSP

    std::deque<::Image> prev_frames;
    std::vector<BlockPosition> positions_cache;
    std::vector<MotionVector> previous_motion_vectors;
    
    // Block Decay Logic
    std::vector<int> block_active_counters;
    bool enable_block_decay = false;
    int block_decay_max_frames = 0;

    // Block Dilation Logic
    bool enable_block_dilation = false;

    void buildPositionsOnce(const ::Image& img, std::vector<BlockPosition>& out) {
        out.clear();
        int h = img.height(), w = img.width();
        int bh = h / vertical_blocks;
        int bw = w / horizontal_blocks;

        out.reserve(horizontal_blocks * vertical_blocks);
        for (int by = 0; by < vertical_blocks; ++by) {
            for (int bx = 0; bx < horizontal_blocks; ++bx) {
                int xs = bx * bw;
                int ys = by * bh;
                int xe = (bx == horizontal_blocks - 1) ? w : xs + bw;
                int ye = (by == vertical_blocks - 1) ? h : ys + bh;
                BlockPosition p; 
                p.x_start = xs; p.x_end = xe; 
                p.y_start = ys; p.y_end = ye;
                p.i=by; p.j=bx;
                out.push_back(p);
            }
        }
    }

    // NEON optimized SAD row
    static inline int sad_u8_row(const uint8_t* a, const uint8_t* b, int len) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        int sad = 0;
        int n = len;
        while (n >= 16) {
            uint8x16_t va = vld1q_u8(a);
            uint8x16_t vb = vld1q_u8(b);
            uint8x16_t vdiff = vabdq_u8(va, vb);
            uint16x8_t vpad1 = vpaddlq_u8(vdiff);
            uint32x4_t vpad2 = vpaddlq_u16(vpad1);
            uint64x2_t vpad3 = vpaddlq_u32(vpad2);
            sad += (int)vgetq_lane_u64(vpad3, 0);
            sad += (int)vgetq_lane_u64(vpad3, 1);
            a += 16; b += 16; n -= 16;
        }
        while (n--) sad += std::abs((int)(*a++) - (int)(*b++));
        return sad;
#else
        int sad = 0;
        for (int i=0;i<len;++i) sad += std::abs((int)a[i] - (int)b[i]);
        return sad;
#endif
    }

    int computeSAD(const uint8_t* block_data, int block_stride, int bw, int bh, const ::Image& prev_frame, int ref_x, int ref_y) {
        const int stride_prev = prev_frame.width();
        const uint8_t* pprev  = prev_frame.getData() + ref_y * stride_prev + ref_x;

        int sad = 0;
        for (int y=0; y<bh; ++y) {
            sad += sad_u8_row(block_data + y * block_stride, pprev + y * stride_prev, bw);
        }
        return sad;
    }


    // Optimized NEON Change Ratio Calculation (Fuses binarize + count)
    double computeChangeRatio(const ::Image& prev, const ::Image& curr, const BlockPosition& pos, int threshold = 30) {
        const uint8_t* pprev = prev.getData();
        const uint8_t* pcurr = curr.getData();
        const int stride = prev.width();
        int count = 0;
        int roi_w = pos.x_end - pos.x_start;
        int roi_h = pos.y_end - pos.y_start;
        
        const uint8_t* r_prev = pprev + pos.y_start * stride + pos.x_start;
        const uint8_t* r_curr = pcurr + pos.y_start * stride + pos.x_start;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        const uint8x16_t vthr = vdupq_n_u8((uint8_t)threshold);
        for(int y=0; y<roi_h; ++y) {
            int x = 0;
            const uint8_t* rp = r_prev + y * stride;
            const uint8_t* rc = r_curr + y * stride;
            
            // Vectorized loop
            for (; x <= roi_w - 16; x += 16) {
                uint8x16_t va = vld1q_u8(rp + x);
                uint8x16_t vb = vld1q_u8(rc + x);
                uint8x16_t vdiff = vabdq_u8(va, vb);
                uint8x16_t vmask = vcgtq_u8(vdiff, vthr);
                // Count bits in vmask? 
                // vmask has 0xFF for set, 0x00 for unset.
                // Population count is expensive in NEON v7 without special instruction.
                // Alternative: accumulate mask values? 0xFF = -1 in int8.
                // Let's use simple check: if vmask is all zero, skip.
                // Or just spill to stack? No.
                // Accumulate to count:
                // cnt += population_count(vmask).
                // Efficient way:
                // vcntq_u8 counts bits. 0xFF has 8 bits. We want bytes.
                // simple: shift right and add?
                // Actually, vcnt is available in AArch64 or newer.
                // Cortex-A7 supports vcnt? Yes (NEON VFPv4).
                uint8x16_t vones = vcntq_u8(vmask); // Each byte becomes 8 (for 0xFF) or 0.
                // Sum bytes.
                // Pairwise add chain.
                uint16x8_t vp = vpaddlq_u8(vones);
                uint32x4_t vp2 = vpaddlq_u16(vp);
                uint64x2_t vp3 = vpaddlq_u32(vp2);
                uint64_t sum = vgetq_lane_u64(vp3, 0) + vgetq_lane_u64(vp3, 1);
                count += (int)(sum / 8); 
            }
            // Scalar tail
            for (; x < roi_w; ++x) {
                if (std::abs((int)rp[x] - (int)rc[x]) > threshold) count++;
            }
        }
#else
        for(int y=0; y<roi_h; ++y) {
            const uint8_t* rp = r_prev + y * stride;
            const uint8_t* rc = r_curr + y * stride;
            for(int x=0; x<roi_w; ++x) {
                if (std::abs((int)rp[x] - (int)rc[x]) > threshold) count++;
            }
        }
#endif
        return (double)count / (roi_w * roi_h);
    }

    int detectChangedBlocks(const std::deque<::Image>& history, const ::Image& curr,
                            std::vector<bool>& changed_blocks_mask,
                            double threshold_ratio,
                            int dilation_threshold = 2)
    {
        int total_changed = 0;
        
        // Loop through recent history to find ANY change
        // We iterate positions first to potentially break early? 
        // No, current logic is "OR" across history frames.
        // If a block changed in ANY frame, it's changed.
        
        // Cache optimization: Swap loops?
        // If we iterate history inside, we read image multiple times.
        // History is small (5 frames).
        // Positions are many (12x16 = 192).
        // Iterating blocks efficiently is key.
        // Current logic: For each history frame, create diff, check all blocks.
        // Optimized logic: For each block, check history frames until change found.
        
        for(size_t i=0; i<positions_cache.size(); ++i) {
             if (exclude_top_ && i<size_t(horizontal_blocks)) continue;
             if (changed_blocks_mask[i]) continue; // Already marked changed

             const auto& pos = positions_cache[i];
             
             // Check against history
             for (const auto& past_frame : history) {
                 double ratio = computeChangeRatio(past_frame, curr, pos, 30);
                 if(ratio > threshold_ratio) {
                     changed_blocks_mask[i] = true;
                     total_changed++;
                     break; // Found change, move to next block
                 }
             }
        }

        // Post-Processing: Hole Filling (Dilation) at Block Level
        // If a block is unchanged but has >= 2 changed neighbors, mark it changed.
        if (enable_block_dilation) {
            std::vector<bool> dilation_mask = changed_blocks_mask;
            int added_by_dilation = 0;
            
            for (int by = 0; by < vertical_blocks; ++by) {
                for (int bx = 0; bx < horizontal_blocks; ++bx) {
                    int idx = by * horizontal_blocks + bx;
                    if (changed_blocks_mask[idx]) continue;

                    int neighbors = 0;
                    if (bx > 0 && changed_blocks_mask[idx - 1]) neighbors++; // Left
                    if (bx < horizontal_blocks - 1 && changed_blocks_mask[idx + 1]) neighbors++; // Right
                    if (by > 0 && changed_blocks_mask[idx - horizontal_blocks]) neighbors++; // Up
                    if (by < vertical_blocks - 1 && changed_blocks_mask[idx + horizontal_blocks]) neighbors++; // Down
                    
                    if (neighbors >= dilation_threshold) {
                        dilation_mask[idx] = true;
                        added_by_dilation++;
                    }
                }
            }
            
            if (added_by_dilation > 0) {
                changed_blocks_mask = dilation_mask;
                total_changed += added_by_dilation;
            }
        }

        return total_changed;
    }


    void predictMotionVectorFast(int block_idx, int& pdx, int& pdy) {
        if(block_idx >= 0 && block_idx < (int)previous_motion_vectors.size()) {
             pdx = previous_motion_vectors[block_idx].dx;
             pdy = previous_motion_vectors[block_idx].dy;
        } else {
             pdx = 0; pdy = 0;
        }
    }

    void updateMotionHistoryFast(const std::vector<MotionVector>& mvs) {
        // Prediction consumes only the previous vectors; image history is unchanged.
        previous_motion_vectors = mvs;
    }

    void optimizedMotionEstimation(const uint8_t* block_data, int block_stride, const ::Image& prev,
                                   int x_start, int y_start, int bh, int bw,
                                   int& best_dx, int& best_dy, int& best_sad, int idx)
    {
        int pdx=0, pdy=0;
        predictMotionVectorFast(idx, pdx, pdy);
        if (search_algo_mode == 0) {
            fastDiamondSearch(block_data, block_stride, prev, x_start, y_start, bh, bw, pdx, pdy, best_dx, best_dy, best_sad);
        } else {
            LDSP_SDSP_Search(block_data, block_stride, prev, x_start, y_start, bh, bw, pdx, pdy, best_dx, best_dy, best_sad);
        }
    }

    void fastDiamondSearch(const uint8_t* block_data, int block_stride, const ::Image& prev,
                           int x_start, int y_start, int bh, int bw,
                           int init_dx, int init_dy,
                           int& best_dx, int& best_dy, int& best_sad)
    {
        best_dx = init_dx; best_dy = init_dy;
        
        auto safe_in = [&](int rx, int ry) {
            return (rx>=0 && ry>=(exclude_top_?prev.height()/vertical_blocks:0) && rx+bw<=prev.width() && ry+bh<=prev.height());
        };

        best_sad = std::numeric_limits<int>::max();
        if(safe_in(x_start+best_dx, y_start+best_dy)) {
             best_sad = computeSAD(block_data, block_stride, bw, bh, prev, x_start+best_dx, y_start+best_dy);
        }

        static const int small_diamond[5][2] = { {0,0},{-1,0},{1,0},{0,-1},{0,1} };
        bool improved = true;
        int iter = 0;
        while(improved && iter < 3) {
            improved = false;
            int cur_dx = best_dx, cur_dy = best_dy;
            for(int k=0; k<5; ++k) {
                int cdx = cur_dx + small_diamond[k][0];
                int cdy = cur_dy + small_diamond[k][1];
                if(std::abs(cdx) > search_range || std::abs(cdy) > search_range) continue;
                int rx = x_start + cdx;
                int ry = y_start + cdy;
                if(!safe_in(rx, ry)) continue;
                
                int sad = computeSAD(block_data, block_stride, bw, bh, prev, rx, ry);
                if(sad < best_sad) {
                    best_sad = sad; best_dx = cdx; best_dy = cdy;
                    improved = true;
                }
            }
            iter++;
        }
    }
    void LDSP_SDSP_Search(const uint8_t* block_data, int block_stride, const ::Image& prev_frame,
        int x_start, int y_start, int block_h, int block_w,
        int predicted_dx, int predicted_dy,
        int& best_dx, int& best_dy, int& best_sad) {

        // --- 1. 初始化 ---
        // 先計算起始預測點 (Center) 的 SAD，作為比較的基準
        best_dx = predicted_dx;
        best_dy = predicted_dy;
        best_sad = std::numeric_limits<int>::max();

        auto safe_in = [&](int rx, int ry) {
            return (rx>=0 && ry>=(exclude_top_?prev_frame.height()/vertical_blocks:0) && rx+block_w<=prev_frame.width() && ry+block_h<=prev_frame.height());
        };

        // 初始位置邊界檢查與 SAD 計算 (Center Point)
        {
            int ref_x = x_start + best_dx;
            int ref_y = y_start + best_dy;

            // 確保預測點本身沒有出界
            if (abs(best_dx) <= search_range && abs(best_dy) <= search_range && safe_in(ref_x, ref_y)) {
                best_sad = computeSAD(block_data, block_stride, block_w, block_h, prev_frame, ref_x, ref_y);
            }
        }

        // 定義 LDSP (大鑽石) 的 8 個周圍點 (不含中心，半徑=2)
        const int ldsp_offsets[][2] = {
            {0, -2}, {1, -1}, {2, 0}, {1, 1},
            {0, 2}, {-1, 1}, {-2, 0}, {-1, -1}
        };
        const int ldsp_count = 8;

        // 定義 SDSP (小鑽石) 的 4 個周圍點 (不含中心，半徑=1)
        const int sdsp_offsets[][2] = {
            {0, -1}, {1, 0}, {0, 1}, {-1, 0}
        };
        const int sdsp_count = 4;

        // --- 2. 階段一：LDSP (Large Diamond Search Pattern) ---
        int search_iterations = 0;
        const int max_iterations = 10;
        bool center_is_best = false;

        while (!center_is_best && search_iterations < max_iterations) {
            center_is_best = true;

            int next_center_dx = best_dx;
            int next_center_dy = best_dy;
            int local_min_sad = best_sad;

            for (int k = 0; k < ldsp_count; k++) {
                int candidate_dx = best_dx + ldsp_offsets[k][0];
                int candidate_dy = best_dy + ldsp_offsets[k][1];

                if (abs(candidate_dx) > search_range || abs(candidate_dy) > search_range)
                    continue;

                int ref_x = x_start + candidate_dx;
                int ref_y = y_start + candidate_dy;

                if (!safe_in(ref_x, ref_y))
                    continue;

                int sad = computeSAD(block_data, block_stride, block_w, block_h, prev_frame, ref_x, ref_y);

                if (sad < local_min_sad) {
                    local_min_sad = sad;
                    next_center_dx = candidate_dx;
                    next_center_dy = candidate_dy;
                    center_is_best = false; 
                }
            }

            if (!center_is_best) {
                best_dx = next_center_dx;
                best_dy = next_center_dy;
                best_sad = local_min_sad;
            }
            search_iterations++;
        }

        // --- 3. 階段二：SDSP (Small Diamond Search Pattern) ---
        for (int k = 0; k < sdsp_count; k++) {
            int candidate_dx = best_dx + sdsp_offsets[k][0];
            int candidate_dy = best_dy + sdsp_offsets[k][1];

            if (abs(candidate_dx) > search_range || abs(candidate_dy) > search_range)
                continue;

            int ref_x = x_start + candidate_dx;
            int ref_y = y_start + candidate_dy;

            if (!safe_in(ref_x, ref_y))
                continue;

            int sad = computeSAD(block_data, block_stride, block_w, block_h, prev_frame, ref_x, ref_y);

            if (sad < best_sad) {
                best_sad = sad;
                best_dx = candidate_dx;
                best_dy = candidate_dy;
            }
        }
    }
};

// ==================================================================================
//  Object Detection Logic (from C_V2.cpp)
// ==================================================================================

// In-frame merge of overlapping motion detections (方案1). Two detections whose
// block bounding boxes overlap by >= min_iou are fused into one BEFORE tracking, so
// a single person that the flood-fill split into 2+ blobs does not spawn 2+ track
// IDs. Repeated passes handle chains (A~B~C). Centroid/momentum are recomputed from
// the merged block set with the SAME formulas extractMotionObjects uses, so the fall
// logic downstream sees one coherent object. No-op when disabled or min_iou<=0.
static void mergeOverlappingObjects(std::vector<MotionObject>& objs, int grid_cols,
                                    int grid_rows, float min_iou, int momentumCalcType)
{
    if (objs.size() < 2 || min_iou <= 0.0f) return;
    auto bbox = [&](const MotionObject& o, int& mnr, int& mnc, int& mxr, int& mxc) {
        mnr = grid_rows; mnc = grid_cols; mxr = -1; mxc = -1;
        for (int b : o.blocks) {
            int r = b / grid_cols, c = b % grid_cols;
            mnr = std::min(mnr, r); mxr = std::max(mxr, r);
            mnc = std::min(mnc, c); mxc = std::max(mxc, c);
        }
    };
    bool merged_any = true;
    while (merged_any) {
        merged_any = false;
        for (size_t i = 0; i < objs.size() && !merged_any; ++i) {
            if (objs[i].blocks.empty()) continue;
            int air, aic, axr, axc; bbox(objs[i], air, aic, axr, axc);
            for (size_t j = i + 1; j < objs.size(); ++j) {
                if (objs[j].blocks.empty()) continue;
                int bir, bic, bxr, bxc; bbox(objs[j], bir, bic, bxr, bxc);
                int ir = std::max(air, bir), ic = std::max(aic, bic);
                int xr = std::min(axr, bxr), xc = std::min(axc, bxc);
                if (xr < ir || xc < ic) continue;                 // bboxes disjoint
                float inter = (float)(xr - ir + 1) * (float)(xc - ic + 1);
                float areaA = (float)(axr - air + 1) * (float)(axc - aic + 1);
                float areaB = (float)(bxr - bir + 1) * (float)(bxc - bic + 1);
                float iou = inter / (areaA + areaB - inter);
                if (iou < min_iou) continue;

                MotionObject& a = objs[i];
                MotionObject& b = objs[j];
                a.blocks.insert(a.blocks.end(), b.blocks.begin(), b.blocks.end());
                a.block_motion_vectors.insert(a.block_motion_vectors.end(),
                        b.block_motion_vectors.begin(), b.block_motion_vectors.end());
                a.pixel_count += b.pixel_count;
                // Geometric center over ALL merged blocks (matches extractMotionObjects).
                double sr = 0, sc = 0;
                for (int blk : a.blocks) { sr += blk / grid_cols; sc += blk % grid_cols; }
                a.centerX = (float)(sc / a.blocks.size());
                a.centerY = (float)(sr / a.blocks.size());
                // Momentum over motion blocks only (skip near-static), as in extraction.
                double sdx = 0, sdy = 0; int mc = 0;
                for (const auto& mv : a.block_motion_vectors) {
                    if (std::abs((float)mv.dx) < 0.1f && std::abs((float)mv.dy) < 0.1f) continue;
                    sdx += mv.dx; sdy += mv.dy; ++mc;
                }
                a.avgDx = mc ? (float)(sdx / mc) : 0.0f;
                a.avgDy = mc ? (float)(sdy / mc) : 0.0f;
                if (momentumCalcType == 1) {
                    float peak = 0.0f;
                    for (const auto& mv : a.block_motion_vectors) {
                        float m = std::sqrt((float)mv.dx * mv.dx + (float)mv.dy * mv.dy);
                        if (m > peak) peak = m;
                    }
                    a.strength = peak;
                } else {
                    a.strength = std::sqrt(a.avgDx * a.avgDx + a.avgDy * a.avgDy);
                }
                objs.erase(objs.begin() + j);
                merged_any = true;
                break;
            }
        }
    }
}

std::vector<MotionObject> extractMotionObjects(
    const std::vector<MotionVector>& blocks,
    const std::vector<bool>& changed_mask,
    int rows, int cols,
    float threshold,
    int searchRadius,
    int momentumCalcType)
{
    std::vector<MotionObject> objs;
    std::vector<char> visited(rows * cols, 0);

    auto idx = [&](int r, int c) { return r * cols + c; };
    int objId = 0;

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            int start = idx(r, c);
            if(start >= (int)blocks.size()) continue;

            float mag = std::sqrt((float)blocks[start].dx * blocks[start].dx +
                                  (float)blocks[start].dy * blocks[start].dy);

            // CHANGED: Allow if Magnitude High OR in Changed Mask (Dilation)
            bool is_changed = false;
            if (start < (int)changed_mask.size()) is_changed = changed_mask[start];
            
            if (mag < threshold && !is_changed) continue;
            if (visited[start]) continue;

            MotionObject obj;
            obj.id = objId++;

            std::vector<int> stack = { start };
            visited[start] = 1;

            float sumDx = 0, sumDy = 0;
            int count = 0;
            int motion_count = 0; // NEW: Count only blocks with motion
            int sumR = 0, sumC = 0;

            while (!stack.empty()) {
                int cur = stack.back(); stack.pop_back();

                int cr = cur / cols;
                int cc = cur % cols;

                obj.blocks.push_back(cur);
                obj.block_motion_vectors.push_back(blocks[cur]); // NEW: store per-block vector
                
                // Track geometric stats (all blocks)
                sumR += cr;
                sumC += cc;
                count++;
                
                // Track motion stats (only significant blocks)
                if (std::abs(blocks[cur].dx) > 0.1f || std::abs(blocks[cur].dy) > 0.1f) {
                    sumDx += blocks[cur].dx;
                    sumDy += blocks[cur].dy;
                    motion_count++;
                }
                
                // Dynamic Search Radius
                for (int dy = -searchRadius; dy <= searchRadius; dy++) {
                    for (int dx = -searchRadius; dx <= searchRadius; dx++) {
                        if (dy == 0 && dx == 0) continue;

                        int nr = cr + dy, nc = cc + dx;
                        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
                        
                        int ni = idx(nr, nc);
                        if(ni >= (int)visited.size()) continue; 
                        if (visited[ni]) continue;

                        float mag2 = std::sqrt((float)blocks[ni].dx * blocks[ni].dx +
                                             (float)blocks[ni].dy * blocks[ni].dy);
                        
                        bool is_changed2 = false;
                        if (ni < (int)changed_mask.size()) is_changed2 = changed_mask[ni];

                        if (mag2 < threshold && !is_changed2) continue;

                        visited[ni] = 1;
                        stack.push_back(ni);
                    }
                }
            }

            if(count > 0) {
                // Motion Average: Based on motion blocks only (avoid dilution by static blocks)
                if (motion_count > 0) {
                    obj.avgDx = sumDx / motion_count;
                    obj.avgDy = sumDy / motion_count;
                } else {
                    obj.avgDx = 0;
                    obj.avgDy = 0;
                }
                
                // Geometric Center: Based on ALL blocks (ROI)
                obj.centerX = sumC / (float)count;
                obj.centerY = sumR / (float)count;
                
                if (momentumCalcType == 1) {
                    // Peak Block Momentum
                    float peak_mag = 0.0f;
                    for (int bi : obj.blocks) {
                        float mag = std::sqrt((float)blocks[bi].dx * blocks[bi].dx + (float)blocks[bi].dy * blocks[bi].dy);
                        if (mag > peak_mag) peak_mag = mag;
                    }
                    obj.strength = peak_mag;
                } else {
                    // Average Momentum (Default)
                    obj.strength = std::sqrt(obj.avgDx * obj.avgDx + obj.avgDy * obj.avgDy);
                }
                
                // =========================================================
                // NEW: Variance Calculation (Stability Features)
                // =========================================================
                if (motion_count > 0) {
                    // 1. Magnitude Variance
                    float sum_mag_sq_diff = 0.0f;
                    float mean_mag = obj.strength; // Close enough to mean of magnitudes? 
                    // Actually obj.strength is magnitude of Mean Vector. Mean of Magnitudes is different.
                    // Let's recompute proper Mean Magnitude first.
                    float sum_mag = 0.0f;
                    // For Direction (Circular Stats)
                    float sum_sin = 0.0f;
                    float sum_cos = 0.0f;
                    int valid_vecs = 0;

                    for (const auto& mv : obj.block_motion_vectors) {
                        float dx = (float)mv.dx;
                        float dy = (float)mv.dy;
                        if (std::abs(dx) < 0.1f && std::abs(dy) < 0.1f) continue; // Skip static blocks for variance? 
                        // Or should we include them? If object is partly static, variance is high.
                        // Let's stick to "Motion Blocks" logic (motion_count).
                        
                        float mag = std::sqrt(dx*dx + dy*dy);
                        sum_mag += mag;
                        
                        // Angle
                        float ang = std::atan2(dy, dx);
                        
                        // Weighted by Magnitude
                        sum_sin += std::sin(ang) * mag;
                        sum_cos += std::cos(ang) * mag;
                        valid_vecs++;
                    }
                    
                    if (valid_vecs > 0) {
                        // Magnitude Variance
                        float avg_mag = sum_mag / valid_vecs;
                        for (const auto& mv : obj.block_motion_vectors) {
                            float dx = (float)mv.dx;
                            float dy = (float)mv.dy;
                            if (std::abs(dx) < 0.1f && std::abs(dy) < 0.1f) continue;
                            
                            float mag = std::sqrt(dx*dx + dy*dy);
                            sum_mag_sq_diff += (mag - avg_mag) * (mag - avg_mag);
                        }
                        obj.magnitude_variance = std::sqrt(sum_mag_sq_diff / valid_vecs);
                        
                        // Direction Variance (Weighted Circular)
                        // R_weighted = |Sum(mag * vec)| / Sum(mag)
                        // We accumulated sum_sin = sum(mag * sin), sum_cos = sum(mag * cos)
                        float R_weighted = 0.0f;
                        if (sum_mag > 0.0001f) { // Avoid div by zero
                             R_weighted = std::sqrt(sum_sin*sum_sin + sum_cos*sum_cos) / sum_mag;
                        }

                        // Circular Std Dev = sqrt( -2 * ln(R) )
                        if (R_weighted < 1.0f && R_weighted > 0.0f) {
                            obj.direction_variance = std::sqrt(-2.0f * std::log(R_weighted));
                        } else if (R_weighted >= 1.0f) {
                             obj.direction_variance = 0.0f; // Perfectly aligned
                        } else {
                             obj.direction_variance = 10.0f; // Max/Undefined
                        }
                    } else {
                         obj.magnitude_variance = 0.0f;
                         obj.direction_variance = 0.0f;
                    }
                } else {
                    obj.magnitude_variance = 0.0f;
                    obj.direction_variance = 0.0f; // Lower Analysis threshold to 0.0
                }

                obj.safe_area_ratio = 0.0f; // Calculated later
                objs.push_back(obj);
            }
        }
    }
    return objs;
}

// Helper to check point in polygon
inline float cross_product(float ax, float ay, float bx, float by, float cx, float cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

// Check if point p is inside convex quad defined by poly
bool isPointInConvexQuad(const std::vector<std::pair<float, float>>& poly, float px, float py) {
    if (poly.size() != 4) return false;
    bool has_pos = false, has_neg = false;
    for (int i = 0; i < 4; i++) {
        float cp = cross_product(poly[i].first, poly[i].second, 
                                 poly[(i+1)%4].first, poly[(i+1)%4].second, 
                                 px, py);
        if (cp > 0) has_pos = true;
        if (cp < 0) has_neg = true;
        if (has_pos && has_neg) return false;
    }
    return true;
}

void detectObjectTemporalMotion(
    const std::vector<std::vector<MotionObject>>& history,
    float movementThreshold,
    float strongThreshold,
    float accelerationThreshold,
    float safeAreaThreshold,
    int M, int N,
    float accelUpperThreshold,
    float accelLowerThreshold,
    const std::vector<std::pair<int, int>>& bed_region,
    std::vector<int>& outTriggeredIds,
    long long currentFrameIdx,
    std::string& outWarning,
    int frame_width, int frame_height,
    int grid_cols, int grid_rows,
    bool enable_bed_exit_verification, // NEW
    bool enable_block_shrink_verification // NEW
    )
{
    if (!enable_block_shrink_verification || !enable_bed_exit_verification)
    {
        //DEBUG_PRINT("[FallDetector] Block Shrink Verification and Bed Exit Verification are disabled.\n");
    }
    int T = (int)history.size();
    if (T < N) return;
    int start = (T > M) ? (T - M) : 0;

    // Pre-process Bed Region Poly (float) for efficiency
    std::vector<std::pair<float, float>> bed_poly;
    bool has_bed_poly = false;
    if (bed_region.size() == 4) {
        for(auto& p : bed_region) bed_poly.push_back({(float)p.first, (float)p.second});
        has_bed_poly = true;
        //DEBUG_PRINT("has_bed_poly = True\n");
    }

    // Track how many times each object triggers a "Fall Signal" in the window
    std::map<int, int> object_signal_counts;

    // =================================================================================
    // STEP 1: Traverse Window to Count Fall Signals (N-out-of-M)
    // =================================================================================
    for (int f = start; f < T; f++) 
    {
        long long actual_frame_num = currentFrameIdx - (T - 1 - f);
        for (const auto& obj : history[f]) 
        {
            if (f == (T-1))
            {
                DEBUG_PRINT("[Debug] actual_frame_num %d, obj.id %d, obj.strength %f \n", actual_frame_num, obj.id, obj.strength);
            }
            // Basic Conditions
            bool is_strong_fall = (obj.strength >= strongThreshold && obj.blocks.size() > 0);
            bool is_accel_fall = (obj.acceleration > accelerationThreshold);
            bool is_larger_safe_area = (obj.safe_area_ratio > safeAreaThreshold);
            
            // Accel Change
            bool is_accel_change_fall = false;
            float prev_accel = 0.0f;
            if (f > 0) {
                 for(const auto& prev : history[f-1]) {
                     if(prev.id == obj.id) {
                         if (prev.acceleration > accelUpperThreshold && obj.acceleration < accelLowerThreshold) 
                             is_accel_change_fall = true;
                         break;
                     }
                 }
            }

            // PRIMARY TRIGGER: Any strong momentum or acceleration event
            bool is_primary_signal = false;
            
            // We maintain the filter that the fall must be valid (Vertical Velocity > 1.5, Outside Safe Area)
            // But we allow "Bed Exit" which transitions from Safe->Unsafe.
            // Let's stick to the core requirement: 
            // "Is there N frames of FALL EVIDENCE?"
            // Evidence = (Strong || HighAccel || AccelChange) AND (VerticalVelocity > 1.5)
            
            // Note: obj.avgDy is the vertical velocity. Defaults checking > 1.5
            // if (obj.avgDy > 1.5f) { // Re-enabled filter
            
            if (!is_larger_safe_area || is_strong_fall) { // Allow Strong Fall even if seemingly safely inside? Or NO?
                 // Usually falls happen outside.
                 if (!is_larger_safe_area) {
                     if (is_strong_fall || is_accel_fall || is_accel_change_fall) 
                     {
                        //DEBUG_PRINT("frame id %d, obj.strength %f, obj.acceleration %f, obj.avgDy %f\n", actual_frame_num, obj.strength, obj.acceleration, obj.avgDy);
                        is_primary_signal = true;
                     }
                 }
            }
            //}

            if (is_primary_signal) {
                object_signal_counts[obj.id]++;
                // DEBUG_PRINT("DEBUG: Frame %lld Obj %d Signal Count %d\n", actual_frame_num, obj.id, object_signal_counts[obj.id]);
            }
        }
    }

    // =================================================================================
    // STEP 2: Secondary Verification (History Check) for Candidates with Count >= N
    // =================================================================================
    for (auto const& [id, count] : object_signal_counts) 
    {
        if (count >= N) 
        {
            if (!enable_block_shrink_verification || !enable_bed_exit_verification) 
            {
                outTriggeredIds.push_back(id);
                //outWarning += "Fall Confirmed: N/M + Verified. ";
                //DEBUG_PRINT("[FallDetector] CONFIRMED FALL Obj %d (Count %d/%d). BedExit:%d Shrink:%d (Frame %lld)\n", 
                 //       id, count, N, condition_bed_exit, condition_block_shrink, currentFrameIdx);
                continue;
            }


             // Met Primary N-out-of-M condition.
             bool condition_bed_exit = false;
             bool condition_block_shrink = false;
             
             // Scan this object's history in the window to find evidence
             bool was_inside = false;
             bool is_outside_now = false; // "Now" implies end of window or specific transition
             
             float max_blocks = 0;
             int max_blocks_frame = 0;
             float current_blocks = 0;
             float max_avg_dy = -999.0f; // Track max downward velocity
             
             // To be robust, let's find the Object's state at the END (T-1) and ANY START point
             // Actually, Bed Exit is a transition.
             
             // Scan Pass
             for(int f = start; f < T; f++) 
             {
                long long actual_frame_num = currentFrameIdx - (T - 1 - f);
                 for(const auto& obj : history[f]) 
                 {
                     DEBUG_PRINT("[Debug] Obj %d Strength %.2f Center (%.1f, %.1f) Size %zu\n", obj.id, obj.strength, obj.centerX, obj.centerY, obj.blocks.size());
                     if (obj.id == id) 
                     {
                         // Track Max Dy (Downward is Positive)
                         if (obj.avgDy > max_avg_dy) max_avg_dy = obj.avgDy;

                         float px = (obj.centerX + 0.5f) * (frame_width / (float)grid_cols);
                         float py = (obj.centerY + 0.5f) * (frame_height / (float)grid_rows);
                         //DEBUG_PRINT("[Algo] Frame %d, obj.id : %d, obj.Center(Blk): %.2f,%.2f -> (Pix): %.2f,%.2f\n", currentFrameIdx - (T-1-f), obj.id, obj.centerX, obj.centerY, px, py);
                         if (f==(T-1))
                         {
                            if (has_bed_poly) 
                            {
                                // Use Centroid check
                                if (isPointInConvexQuad(bed_poly, px, py)) 
                                {
                                    //was_inside = true;
                                } 
                                else 
                                {
                                    is_outside_now = true;
                                    //DEBUG_PRINT("[%d] is_outside_now: %d (Frame %lld)\n", f, is_outside_now, currentFrameIdx);
                                }
                            } 
                            else 
                            {
                                // Fallback to Safe Area Ratio
                                //if (obj.safe_area_ratio > 0.5f) was_inside = true;
                                if (obj.safe_area_ratio < 0.3f) is_outside_now = true; 
                            }
                        }
                        else
                        {
                            if (has_bed_poly) 
                            {
                                // Use Centroid check
                                if (isPointInConvexQuad(bed_poly, px, py)) 
                                {
                                    was_inside = true;
                                    //DEBUG_PRINT("[%d] was_inside: %d (Frame %lld)\n", f, was_inside, currentFrameIdx);
                                } 
                                else 
                                {
                                    //is_outside_now = true;
                                }
                            } 
                            else 
                            {
                                // Fallback to Safe Area Ratio
                                if (obj.safe_area_ratio > 0.5f) was_inside = true;
                                //if (obj.safe_area_ratio < 0.3f) is_outside_now = true; 
                            }
                        }
                        if ((float)obj.blocks.size() > max_blocks) 
                        {
                            max_blocks = (float)obj.blocks.size();
                            max_blocks_frame = actual_frame_num;
                            //DEBUG_PRINT("[Debug] max_blocks %f\n", max_blocks);
                        }
                        current_blocks = (float)obj.blocks.size(); // Keeps updating to latest
                        //DEBUG_PRINT("[Debug] current_blocks %f\n", current_blocks); 
                     }
                     
                 }
             }
             
             // Check Bed Exit (Must have been inside, and is now effectively outside)
             // We can check if "is_outside_now" (at some point or end) AND "was_inside"
             // AND check if there was significant downward motion (Fall) vs just walking (Horizontal)
             // Check Bed Exit (Must have been inside, and is now effectively outside)
             // AND check if there was significant downward motion (Fall) vs just walking (Horizontal)
             // Check Bed Exit (Must have been inside, and is now effectively outside)
             if (was_inside && is_outside_now)
             {
                 bool confirmed = false;
                 if (enable_bed_exit_verification) {
                    if (max_avg_dy > 2.0f) {
                        confirmed = true;
                        DEBUG_PRINT("[FallDetector] Bed Exit CONFIRMED for Obj %d (MaxDy: %.2f). Frame %lld\n", id, max_avg_dy, currentFrameIdx);
                    } else {
                        DEBUG_PRINT("[FallDetector] Bed Exit IGNORED for Obj %d (MaxDy: %.2f < 2.0). Frame %lld\n", id, max_avg_dy, currentFrameIdx);
                    }
                 } else {
                     // Verification Disabled: Trust the primary signal + region transition
                     confirmed = true;
                     DEBUG_PRINT("[FallDetector] Bed Exit (No Verify) for Obj %d. Frame %lld\n", id, currentFrameIdx);
                 }
                 
                 if (confirmed) condition_bed_exit = true;
             }
             
             // Check Block Shrink
             // Check Block Shrink
             if (max_blocks > 0 && current_blocks > 0) 
             {
                 float ratio = current_blocks / max_blocks;
                 if (ratio < 0.4f) 
                 {
                    bool confirmed = false;
                    if (enable_block_shrink_verification) {
                        if (max_avg_dy > 2.0f) {
                            confirmed = true;
                            DEBUG_PRINT("[FallDetector] Block Shrink CONFIRMED (Ratio %.2f, MaxDy %.2f)\n", ratio, max_avg_dy);
                        } else {
                            DEBUG_PRINT("[FallDetector] Block Shrink IGNORED (Ratio %.2f, MaxDy %.2f < 2.0)\n", ratio, max_avg_dy);
                        }
                    } else {
                        // Verification Disabled
                        confirmed = true;
                        DEBUG_PRINT("[FallDetector] Block Shrink (No Verify) (Ratio %.2f)\n", ratio);
                    }
                    if (confirmed) condition_block_shrink = true;
                 }
             }
             
             // FINAL DECISION
             if (condition_bed_exit || condition_block_shrink) {
                 outTriggeredIds.push_back(id);
                 outWarning += "Fall Confirmed: N/M + Verified. ";
                 DEBUG_PRINT("[FallDetector] CONFIRMED FALL Obj %d (Count %d/%d). BedExit:%d Shrink:%d (Frame %lld)\n", 
                        id, count, N, condition_bed_exit, condition_block_shrink, currentFrameIdx);
             }
        }
    }
}

// NEW Function for Pixel-Based Fall Detection (User Request)
void detectFallPixelStats(
    const std::vector<std::vector<MotionObject>>& history,
    int N, 
    long long currentFrameIdx,
    std::vector<int>& outTriggeredIds,
    std::string& outWarning
) 
{
    // Window size Check
    int T = (int)history.size();
    if (T < N) return;
    int start = (T > N) ? (T - N) : 0;

    // Check each object present in current frame (or very recent)
    // We iterate backwards from T-1
    if (history.empty()) return;
    
    // Collect stats for objects in the window
    std::map<int, float> max_pixels;
    std::map<int, float> max_brightness;
    
    std::map<int, int> drop_streak;
    std::map<int, int> static_streak;
    std::map<int, bool> fall_phase_confirmed;

    // 1. Traverse Window (Old -> New) to find trends
    DEBUG_PRINT("[Debug] detectFallPixelStats Loop Start T=%d\n", T);
    for (int f = start; f < T; f++) 
    {
        DEBUG_PRINT("[Debug] detectFallPixelStats - Frame %d\n", f);
        for (const auto& obj : history[f]) 
        {
            int id = obj.id;
            
            // Calculate Moving Averages for Trend Analysis
            // Pre-Window: [f-5, f-1] (5 frames)
            // Post-Window: [f, f+4] (5 frames)
            int win_pre = 5;
            int win_post = 5;
            
            float pre_sum_pix = 0;
            float pre_sum_bri = 0;
            int pre_count = 0;
            
            if ((f == T-1) && (obj.pixel_count > 1200))
            {
                DEBUG_PRINT("[Debug] currentFrameIdx %lld, id %d, obj.pixel_count %d, obj.avg_brightness %f\n", currentFrameIdx, id, obj.pixel_count, obj.avg_brightness);
                DEBUG_PRINT("[DDD] obj.acceleration %f, obj.strength %f, obj.centerX %f\n", obj.acceleration, obj.strength, obj.centerX);
            }

            for (int k = 1; k <= win_pre; ++k) {
                int pre_idx = f - k;
                if (pre_idx >= 0 && pre_idx < (int)history.size()) {
                    for (const auto& o : history[pre_idx]) {
                        if (o.id == id) {
                            pre_sum_pix += o.pixel_count;
                            pre_sum_bri += o.avg_brightness;
                            pre_count++;
                            break;
                        }
                    }
                }
            }
            
            float post_sum_pix = 0;
            float post_sum_bri = 0;
            int post_count = 0;
            
            for (int k = 0; k < win_post; ++k) {
                int post_idx = f + k;
                if (post_idx < (int)history.size()) {
                     for (const auto& o : history[post_idx]) {
                        if (o.id == id) {
                            post_sum_pix += o.pixel_count;
                            post_sum_bri += o.avg_brightness;
                            post_count++;
                            break;
                        }
                    }
                }
            }
            
            bool is_drop = false;
            
            if (pre_count >= 3 && post_count >= 1) { // Require sufficient baseline
                float pre_avg_pix = pre_sum_pix / pre_count;
                float pre_avg_bri = pre_sum_bri / pre_count;
                float post_avg_pix = post_sum_pix / post_count;
                float post_avg_bri = post_sum_bri / post_count;
                
                // Debug Printing (Optional - Remove later)
                //DEBUG_PRINT("currentFrameIdx %d, ID %d F %d: Pre(%.1f, %.1f) Post(%.1f, %.1f)\n", currentFrameIdx, id, f, pre_avg_pix, pre_avg_bri, post_avg_pix, post_avg_bri);

                if (pre_avg_pix > 50 && pre_avg_bri > 20.0f) {
                    if (post_avg_pix < (pre_avg_pix * 0.6f) 
                    //&& post_avg_bri < (pre_avg_bri * 0.8f)
                    ) 
                    {
                        is_drop = true;
                        //DEBUG_PRINT("[FallDetector!!!] Trend Drop Detected ID %d Frame %lld, F %d, pre_avg_pix %.1f, post_avg_pix %.1f, pre_avg_bri %.1f, post_avg_bri %.1f\n", id, currentFrameIdx, f, pre_avg_pix, post_avg_pix, pre_avg_bri, post_avg_bri);
                    }
                }
            }
            
            if (is_drop) {
                drop_streak[id]++;
            } 
            else 
            {
                 // If not dropping (values high), reset streak? 
                 // Yes, we want a *sustained* drop.
                 drop_streak[id]--;
            }
            
            // Confirm Fall Phase if drop persists ~10 frames
            if (drop_streak[id] >= 10) {
                fall_phase_confirmed[id] = true;
                DEBUG_PRINT("[Fall Detect!!!] Fall Phase Confirmed ID %d Frame %lld\n", id, currentFrameIdx);
            }
            
            // Check Static Phase (Post-Fall)
            // Condition: Low Strength AND Low Acceleration
            // Only counts if we have confirmed a fall phase (or are currently in it)
            bool is_static = true;//(obj.strength < 2.0f && std::abs(obj.acceleration) < 1.0f);
            
            if (fall_phase_confirmed[id] && is_static) {
                 static_streak[id]++;
            } 
            //else {
            //     static_streak[id] = 0;
           // }
        }
    }
    DEBUG_PRINT("[Debug] detectFallPixelStats Loop End.\n");
    
    // 2. Final Decision (Trigger if Static Phase persists > 10 frames)
    for (auto const& kv : static_streak) {
        int id = kv.first;
        int count = kv.second;
        if (count >= 1) {
             // Check if it's "Current" object (must be in last frame or close)
             bool is_current = false;
             if(!history.empty()) 
             {
                for(auto& o : history.back()) 
                {
                    DEBUG_PRINT("[Debug static_streak] Obj %d in history Frame %lld\n", o.id, currentFrameIdx);
                    if(o.id == id) is_current = true;
                }
             }
             
             if(is_current) {
                 outTriggeredIds.push_back(id);
                 outWarning += "Fall Confirmed (Pixel Stats: 10+10). ";
                 DEBUG_PRINT("[FallDetector] CONFIRMED FALL (Pixel Stats 10+10) Obj %d. MaxPix:%.0f MaxBri:%.1f (Frame %lld)\n", 
                        id, max_pixels[id], max_brightness[id], currentFrameIdx);
             }
        }
    }

    // 3. NEW: Pixel Decay Analysis (Static Fall Detection)
    if (!history.empty()) {
        const auto& current_objs = history.back();
        int history_sz = history.size();
        
        for (const auto& curr_obj : current_objs) {
            int id = curr_obj.id;
            
            // Skip if already triggered by other logic
            bool already_triggered = false;
            for(int tid : outTriggeredIds) if(tid == id) already_triggered = true;
            if(already_triggered) continue;

            // 3.1 Gather History for this ID
            // 3.1 Gather History & Find Peak
            float max_pix = 0;
            int max_pix_idx = -1; // Index in history
            float peak_cx = 0, peak_cy = 0; // Centroid at Peak
            
            // float min_pix = 9999999; // Unused
            
            float sum_cx = 0, sum_cy = 0;
            int count = 0;
            
            // Check last 40 frames
            int lookback = 40;
            int start_idx = std::max(0, history_sz - lookback);

            for (int i = start_idx; i < history_sz; ++i) {
                for (const auto& o : history[i]) {
                    if (o.id == id) {
                        if (o.pixel_count > max_pix) {
                            max_pix = (float)o.pixel_count;
                            max_pix_idx = i;
                            peak_cx = o.centerX;
                            peak_cy = o.centerY;
                        }
                        
                        sum_cx += o.centerX;
                        sum_cy += o.centerY;
                        count++;
                        break;
                    }
                }
            }
            
            if (count < 10) continue; // Need some history
            
            // float avg_cx = sum_cx / count;
            // float avg_cy = sum_cy / count;
            float curr_pix = (float)curr_obj.pixel_count;
            
            // 3.2 Criteria
            // A. Significant Decay: Current < 50% of Peak
            bool is_decay = (curr_pix < max_pix * 0.5f);
            
            // B. Interval Speed (Movement DURING Decay)
            // Calculate avg speed from Peak Frame to Current Frame
            float interval_speed = 0.0f;
            if (is_decay && max_pix_idx >= 0 && max_pix_idx < history_sz - 1) {
                float dx = curr_obj.centerX - peak_cx;
                float dy = curr_obj.centerY - peak_cy;
                float dist = std::sqrt(dx*dx + dy*dy);
                int frames_diff = (history_sz - 1) - max_pix_idx; 
                // frames_diff is basically valid frames count since peek. 
                // history.back() is current frame.
                
                if (frames_diff > 0) {
                    interval_speed = dist / (float)frames_diff;
                }
            }
            
            // Threshold: 0.3 grid blocks per frame?
            // If static fading, speed should be very low (< 0.1).
            // If falling/moving away, speed > 0.3.
            bool is_moving_shrink = (interval_speed > 0.3f); 

            // C. Not At Edge (Safe Margin)
            bool not_at_edge = (curr_obj.centerX > 1.0f && curr_obj.centerX < (12.0f - 1.0f) &&
                                curr_obj.centerY > 1.0f && curr_obj.centerY < (16.0f - 1.0f)); 
             
             // Combined Trigger
             if (is_decay && is_moving_shrink && not_at_edge && max_pix > 2000) {
                 outTriggeredIds.push_back(id);
                 outWarning += "Pixel Decay Detected (Structural Fall). ";
                 DEBUG_PRINT("[FallDetector] CONFIRMED FALL (Structural Decay) Obj %d. Peak:%.0f Curr:%.0f IntSpd:%.3f (Frame %lld)\n", 
                        id, max_pix, curr_pix, interval_speed, currentFrameIdx);
             }
        }
    }

}


// ==================================================================================
//  FallDetector::Impl
// ==================================================================================




// Create Trapezoid Mask
::Image createTrapezoidMask(int width, int height, const std::vector<std::pair<float, float>>& points) {
    ::Image mask(width, height, 1);
    // Fill with 255 (Background / Safe Area?) -> Logic from C_V2.cpp says:
    // "createTrapezoidMask... mask.at(x,y) = 0" for inside trapezoid?
    // But we don't want to break signature too much.
    // Actually, let's just make it a method of Impl or pass it.
    // For now, I will skip detailed pixel check inside this loop and do it AFTER.
    // Or better, update function signature.
    // C_V2.cpp: inside trapezoid => 0 (mask). 
    // Wait, let's check usage in C_V2.cpp:
    // binary_diff.at(x,y) = (...) & bedRegion.at(x, y);
    // If inside bed is SAFER/IGNORED, then it should be 0.
    // If inside bed is where we CARE, it should be 255.
    // C_V2.cpp comment: "在床的區域內會被刪掉" (Deleted in bed region).
    // So bed region = 0, Outside = 255.
    // This means we detect motion OUTSIDE the bed.
    
    // Initialize 255
    uint8_t* data = mask.getData();
    std::fill(data, data + width * height, 255);

    if (points.size() != 4) return mask;

    int minX = width, maxX = 0, minY = height, maxY = 0;
    for (const auto& p : points) {
        if (p.first < minX) minX = std::max(0, (int)p.first);
        if (p.first > maxX) maxX = std::min(width - 1, (int)p.first);
        if (p.second < minY) minY = std::max(0, (int)p.second);
        if (p.second > maxY) maxY = std::min(height - 1, (int)p.second);
    }

    for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
            if (isPointInConvexQuad(points, x, y)) {
                // Inside bed -> 0
                mask.at(x, y) = 0;
            }
        }
    }
    return mask;
}

// ==================================================================================
//  Pyramid LK Helper Structures & Functions
// ==================================================================================

namespace LK_Utils {

    // Simple image for signed 16-bit gradients
    struct ShortImage {
        int w, h;
        std::vector<int16_t> data;
        
        ShortImage() : w(0), h(0) {}
        ShortImage(int _w, int _h) : w(_w), h(_h) {
            data.resize(w * h, 0);
        }
    };

    struct ImagePyramid {
        std::vector<::Image> levels;
        std::vector<ShortImage> Ix_levels;
        std::vector<ShortImage> Iy_levels;
    };

    // NEON-optimized Sobel Gradient
    void computeGradients(const ::Image& img, ShortImage& Ix, ShortImage& Iy) {
        int w = img.width();
        int h = img.height();
        
        if (Ix.w != w || Ix.h != h) Ix = ShortImage(w, h);
        if (Iy.w != w || Iy.h != h) Iy = ShortImage(w, h);
        
        const uint8_t* src = img.getData();
        int16_t* dx = Ix.data.data();
        int16_t* dy = Iy.data.data();
        
        // Zero borders
        // (Simplified: just zero out for now, can be optimized)
        std::fill(dx, dx + w, 0); 
        std::fill(dx + (h - 1) * w, dx + h * w, 0);
        std::fill(dy, dy + w, 0);
        std::fill(dy + (h - 1) * w, dy + h * w, 0);

        for (int y = 1; y < h - 1; ++y) {
            int x = 1;
            
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            // NEON Implementation
            for (; x <= w - 1 - 16; x += 16) {
                // Load 3 rows: top, mid, bot
                // We need 16+2 pixels for the window (x-1 to x+16)
                // Load 2 v128 (16 bytes) + overlap? 
                // Using vld1q_u8 loads 16 bytes.
                // To get neighbors, we can load unaligned or use tbl?
                // Unaligned load is easiest on modern ARM.
                
                int top_idx = (y - 1) * w + x;
                int mid_idx = (y) * w + x;
                int bot_idx = (y + 1) * w + x;
                
                // Load p(x-1) .. p(x+16)
                // We need [x-1, x+15] ? No, for 16 results at x..x+15, we need inputs x-1..x+16
                // So 18 pixels.
                
                uint8x16_t t_m1 = vld1q_u8(src + top_idx - 1);
                uint8x16_t t_p1 = vld1q_u8(src + top_idx + 1);
                
                uint8x16_t m_m1 = vld1q_u8(src + mid_idx - 1); // For Ix: -2*src(x-1)
                uint8x16_t m_p1 = vld1q_u8(src + mid_idx + 1); // For Ix: +2*src(x+1)
                
                uint8x16_t b_m1 = vld1q_u8(src + bot_idx - 1);
                uint8x16_t b_p1 = vld1q_u8(src + bot_idx + 1);
                
                // Also need center col for Iy
                uint8x16_t t_0 = vld1q_u8(src + top_idx);
                uint8x16_t b_0 = vld1q_u8(src + bot_idx);

                // Convert to u16
                uint16x8_t t_m1_L = vmovl_u8(vget_low_u8(t_m1));
                uint16x8_t t_m1_H = vmovl_u8(vget_high_u8(t_m1));
                uint16x8_t t_p1_L = vmovl_u8(vget_low_u8(t_p1));
                uint16x8_t t_p1_H = vmovl_u8(vget_high_u8(t_p1));
                
                uint16x8_t m_m1_L = vmovl_u8(vget_low_u8(m_m1));
                uint16x8_t m_m1_H = vmovl_u8(vget_high_u8(m_m1));
                uint16x8_t m_p1_L = vmovl_u8(vget_low_u8(m_p1));
                uint16x8_t m_p1_H = vmovl_u8(vget_high_u8(m_p1));

                uint16x8_t b_m1_L = vmovl_u8(vget_low_u8(b_m1));
                uint16x8_t b_m1_H = vmovl_u8(vget_high_u8(b_m1));
                uint16x8_t b_p1_L = vmovl_u8(vget_low_u8(b_p1));
                uint16x8_t b_p1_H = vmovl_u8(vget_high_u8(b_p1));
                
                // Ix = (t_p1 + 2*m_p1 + b_p1) - (t_m1 + 2*m_m1 + b_m1)
                // Low 8
                uint16x8_t sum_p_L = vaddq_u16(t_p1_L, vaddq_u16(vshlq_n_u16(m_p1_L, 1), b_p1_L));
                uint16x8_t sum_m_L = vaddq_u16(t_m1_L, vaddq_u16(vshlq_n_u16(m_m1_L, 1), b_m1_L));
                int16x8_t ix_L = vsubq_s16(vreinterpretq_s16_u16(sum_p_L), vreinterpretq_s16_u16(sum_m_L));

                // High 8
                uint16x8_t sum_p_H = vaddq_u16(t_p1_H, vaddq_u16(vshlq_n_u16(m_p1_H, 1), b_p1_H));
                uint16x8_t sum_m_H = vaddq_u16(t_m1_H, vaddq_u16(vshlq_n_u16(m_m1_H, 1), b_m1_H));
                int16x8_t ix_H = vsubq_s16(vreinterpretq_s16_u16(sum_p_H), vreinterpretq_s16_u16(sum_m_H));
                
                vst1q_s16(dx + (y * w + x), ix_L);
                vst1q_s16(dx + (y * w + x) + 8, ix_H);

                // Iy = (b_m1 + 2*b_0 + b_p1) - (t_m1 + 2*t_0 + t_p1)
                uint16x8_t t_0_L = vmovl_u8(vget_low_u8(t_0));
                uint16x8_t t_0_H = vmovl_u8(vget_high_u8(t_0));
                uint16x8_t b_0_L = vmovl_u8(vget_low_u8(b_0));
                uint16x8_t b_0_H = vmovl_u8(vget_high_u8(b_0));

                uint16x8_t sum_b_L = vaddq_u16(b_m1_L, vaddq_u16(vshlq_n_u16(b_0_L, 1), b_p1_L));
                uint16x8_t sum_t_L = vaddq_u16(t_m1_L, vaddq_u16(vshlq_n_u16(t_0_L, 1), t_p1_L));
                int16x8_t iy_L = vsubq_s16(vreinterpretq_s16_u16(sum_b_L), vreinterpretq_s16_u16(sum_t_L));

                uint16x8_t sum_b_H = vaddq_u16(b_m1_H, vaddq_u16(vshlq_n_u16(b_0_H, 1), b_p1_H));
                uint16x8_t sum_t_H = vaddq_u16(t_m1_H, vaddq_u16(vshlq_n_u16(t_0_H, 1), t_p1_H));
                int16x8_t iy_H = vsubq_s16(vreinterpretq_s16_u16(sum_b_H), vreinterpretq_s16_u16(sum_t_H));

                vst1q_s16(dy + (y * w + x), iy_L);
                vst1q_s16(dy + (y * w + x) + 8, iy_H);
            }
#endif
            // Scalar fallback/cleanup
            for (; x < w - 1; ++x) {
                int cur = y * w + x;
                int ix = (int)src[cur + 1 - w] - (int)src[cur - 1 - w] +
                         2 * ((int)src[cur + 1] - (int)src[cur - 1]) +
                         (int)src[cur + 1 + w] - (int)src[cur - 1 + w];
                         
                int iy = (int)src[cur - 1 + w] + 2 * (int)src[cur + w] + (int)src[cur + 1 + w] -
                        ((int)src[cur - 1 - w] + 2 * (int)src[cur - w] + (int)src[cur + 1 - w]);
                
                dx[cur] = (int16_t)ix;
                dy[cur] = (int16_t)iy;
            }
            
            // Fix Right Border
            dx[y * w + w - 1] = 0;
            dy[y * w + w - 1] = 0;
        }
    }
    
    // Downsample 2x2
    void downsample(const ::Image& src, ::Image& dst) {
        int w = src.width();
        int h = src.height();
        int nw = w / 2;
        int nh = h / 2;
        if (dst.width() != nw || dst.height() != nh || dst.getChannels() != 1) {
            // Need a way to resize/create. Image class doesn't have realloc in public?
            // "Image result(new_w, new_h, channels)" - we can assign.
            // But passed as reference.
            // Just assume dst is correct size or we can't resize it in place efficiently without assignment.
            // Actually Image has assignments.
             dst = ::Image(nw, nh, 1);
        }
        
        const uint8_t* val = src.getData();
        uint8_t* dval = dst.getData();
        
        for(int y=0; y<nh; ++y) {
            for(int x=0; x<nw; ++x) {
                int sx = x*2;
                int sy = y*2;
                // Simple block average
                int sum = val[sy*w + sx] + val[sy*w + sx+1] + 
                          val[(sy+1)*w + sx] + val[(sy+1)*w + sx+1];
                dval[y*nw + x] = (uint8_t)((sum + 2) >> 2);
            }
        }
    }

    void buildPyramid(const ::Image& img, ImagePyramid& pyr, int levels) {
        pyr.levels.clear();
        pyr.Ix_levels.clear();
        pyr.Iy_levels.clear();
        
        // Base level
        pyr.levels.push_back(img.clone()); // Assuming we might want to keep original or just ref? clone safe.
        pyr.Ix_levels.resize(levels);
        pyr.Iy_levels.resize(levels);
        
        computeGradients(pyr.levels[0], pyr.Ix_levels[0], pyr.Iy_levels[0]);
        
        for(int l=1; l<levels; ++l) {
            ::Image nextL;
            downsample(pyr.levels.back(), nextL);
            pyr.levels.push_back(nextL);
            computeGradients(nextL, pyr.Ix_levels[l], pyr.Iy_levels[l]);
        }
    }
    void computeLK_Level(const ImagePyramid& prev_pyr, const ImagePyramid& curr_pyr, 
                         int level, 
                         float prev_x, float prev_y, 
                         float& curr_x, float& curr_y) 
    {
        const ::Image& prev_img = prev_pyr.levels[level];
        const ::Image& curr_img = curr_pyr.levels[level];
        const ShortImage& Ix_img = prev_pyr.Ix_levels[level];
        const ShortImage& Iy_img = prev_pyr.Iy_levels[level];
        
        int w = prev_img.width();
        int h = prev_img.height();
        
        int ix = (int)prev_x;
        int iy = (int)prev_y;
        
        // Win 3 -> 7x7. Boundary Check: Need +3/-3 for win, +1 for bilinear => 4
        if (ix < 4 || iy < 4 || ix >= w - 4 || iy >= h - 4) return;

        // 1. Compute Spatial Gradient Matrix G (Sum(Ix^2)...) AND mismatch setup
        // We can precompute this since the window on Prev is fixed.
        int32_t Gxx = 0, Gxy = 0, Gyy = 0;
        
        const int win_r = 3;
        
        // NEON Acc
        
        for (int dy = -win_r; dy <= win_r; ++dy) {
            int row_offset = (iy + dy) * w + ix;
            const int16_t* ptr_Ix = Ix_img.data.data() + row_offset;
            const int16_t* ptr_Iy = Iy_img.data.data() + row_offset;
            
            // Process 7 pixels. Vector 8 (last one masked or unused?)
            // Just use scalar loop for 7 pixels or vector logic? 
            // 7 is small. But we can load 8 and mask.
            // Or just scalar for G matrix since it's only once per point.
            // Let's optimize robustly.
            
            for (int dx = -win_r; dx <= win_r; ++dx) {
                int16_t valIx = ptr_Ix[dx];
                int16_t valIy = ptr_Iy[dx];
                Gxx += valIx * valIx;
                Gxy += valIx * valIy;
                Gyy += valIy * valIy;
            }
        }
        
        // Invert G
        // det = Gxx*Gyy - Gxy*Gxy
        float det = (float)((double)Gxx * Gyy - (double)Gxy * Gxy);
        if (det < 1.0f) return; // Singular
        
        float inv_det = 1.0f / det;
        // invG = [Gyy -Gxy; -Gxy Gxx] * inv_det
        
        // 2. Iterations
        for(int k=0; k<10; ++k) {
            // Compute b vector: Sum(Ix * dt), Sum(Iy * dt)
            // dt = Curr(interp) - Prev(exact)
            // We need to interpolate Curr at (curr_x + dx, curr_y + dy)
            // Iterate window again.
            
            float bx = 0, by = 0;
            
            if (curr_x < 3.0f || curr_y < 3.0f || curr_x >= w - 4.0f || curr_y >= h - 4.0f) break;

            int cx_i = (int)curr_x;
            int cy_i = (int)curr_y;
            float fx = curr_x - cx_i;
            float fy = curr_y - cy_i;
            
            // Bilinear weights
            // For NEON: w00, w01, w10, w11
            // We iterate dy from -3 to 3
            // For each row in window:
            //   Prev Row is (iy+dy, ix-3..ix+3)
            //   Curr Row is (cy_i+dy, cx_i-3..cx_i+3) PLUS bilinear (+1 row, +1 col)
            //   i.e. we access Curr at Y_row and Y_row+1.
            
            // Optimization: Load 8 pixels from Curr Row, interpolating X using NEON (vdup fx)
            // Then interpolate Y.
            
            // Let's allow SCALAR for now inside iteration to guarantee correctness first, 
            // as this is complex to vectorize without mistakes in blind coding.
            // The G-matrix vectorization above was skipped, so performance gain comes mainly from Pyramid (less iterations needed at fine scale usually)
            // But user asked for optimized NEON.
            // I will implement a simplified NEON loop for the 7 pixels row mismatch.
            
            // Precompute weights for current iteration
            float w00 = (1.0f - fy) * (1.0f - fx);
            float w01 = (1.0f - fy) * fx;
            float w10 = fy * (1.0f - fx);
            float w11 = fy * fx;
            
            // Scale by 256 for integer SIMD? Or use float32x4?
            // Image data is u8. Ix/Iy are s16.
            // Result b is float (accumulated).
            // Let's use float32x4 NEON.
            
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            float32x4_t vBox = vdupq_n_f32(0);
            float32x4_t vBoy = vdupq_n_f32(0);
            
            float32x4_t vW00 = vdupq_n_f32(w00);
            float32x4_t vW01 = vdupq_n_f32(w01);
            float32x4_t vW10 = vdupq_n_f32(w10);
            float32x4_t vW11 = vdupq_n_f32(w11);
            
            for (int dy = -win_r; dy <= win_r; ++dy) {
                // Pointers
                const uint8_t* pPrev = prev_img.getData() + (iy + dy) * w + ix - win_r;
                const int16_t* pIx   = Ix_img.data.data() + (iy + dy) * w + ix - win_r;
                const int16_t* pIy   = Iy_img.data.data() + (iy + dy) * w + ix - win_r;
                
                const uint8_t* pCurrRow0 = curr_img.getData() + (cy_i + dy) * w + cx_i - win_r;
                const uint8_t* pCurrRow1 = curr_img.getData() + (cy_i + dy + 1) * w + cx_i - win_r; // for Y interp
                
                // We handle 7 pixels. 
                // Load 8 (safe since we have border)
                uint8x8_t vPrev = vld1_u8(pPrev);
                
                // Current Rows: Need TR/BR (offset +1). 
                // Load 8 from offset 0, 8 from offset 1 -> or just load 16 unaligned and pick?
                // Load 8 is fine. pCurrRow0[0..7] covers -3..+4. logic needs 0..1 (offset).
                // Wait, if dx goes -3 to +3. p[dx] and p[dx+1].
                // So index 0..6 need neighbors 1..7.
                // Loading 8 pixels (0..7) gives neighbors for 0..6!
                
                uint8x8_t vC00 = vld1_u8(pCurrRow0);    // Top-Lefts
                uint8x8_t vC01 = vld1_u8(pCurrRow0+1);  // Top-Rights
                uint8x8_t vC10 = vld1_u8(pCurrRow1);    // Bot-Lefts
                uint8x8_t vC11 = vld1_u8(pCurrRow1+1);  // Bot-Rights
                
                // Convert to float
                // Use vmovl to u16 then vcvt to f32?
                // Only need low 8 bytes (actually only first 7 lanes used).
                
                uint16x8_t vPrev16 = vmovl_u8(vPrev);
                uint16x8_t vC00_16 = vmovl_u8(vC00);
                uint16x8_t vC01_16 = vmovl_u8(vC01);
                uint16x8_t vC10_16 = vmovl_u8(vC10);
                uint16x8_t vC11_16 = vmovl_u8(vC11);
                
                float32x4_t vPrevF_L = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vPrev16)));
                float32x4_t vPrevF_H = vcvtq_f32_u32(vmovl_u16(vget_high_u16(vPrev16)));
                
                float32x4_t vC00F_L = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vC00_16)));
                float32x4_t vC00F_H = vcvtq_f32_u32(vmovl_u16(vget_high_u16(vC00_16)));
                float32x4_t vC01F_L = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vC01_16)));
                float32x4_t vC01F_H = vcvtq_f32_u32(vmovl_u16(vget_high_u16(vC01_16)));
                float32x4_t vC10F_L = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vC10_16)));
                float32x4_t vC10F_H = vcvtq_f32_u32(vmovl_u16(vget_high_u16(vC10_16)));
                float32x4_t vC11F_L = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vC11_16)));
                float32x4_t vC11F_H = vcvtq_f32_u32(vmovl_u16(vget_high_u16(vC11_16)));
                
                // Interpolate
                // val = C00*w00 + C01*w01 + C10*w10 + C11*w11
                float32x4_t vInterp_L = vmulq_f32(vC00F_L, vW00);
                vInterp_L = vmlaq_f32(vInterp_L, vC01F_L, vW01);
                vInterp_L = vmlaq_f32(vInterp_L, vC10F_L, vW10);
                vInterp_L = vmlaq_f32(vInterp_L, vC11F_L, vW11);

                float32x4_t vInterp_H = vmulq_f32(vC00F_H, vW00);
                vInterp_H = vmlaq_f32(vInterp_H, vC01F_H, vW01);
                vInterp_H = vmlaq_f32(vInterp_H, vC10F_H, vW10);
                vInterp_H = vmlaq_f32(vInterp_H, vC11F_H, vW11);
                
                // Diff = Interp - Prev
                float32x4_t vDiff_L = vsubq_f32(vInterp_L, vPrevF_L);
                float32x4_t vDiff_H = vsubq_f32(vInterp_H, vPrevF_H);
                
                // Load Gradients
                int16x8_t vIx = vld1q_s16(pIx);
                int16x8_t vIy = vld1q_s16(pIy);
                
                float32x4_t vIxF_L = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vIx)));
                float32x4_t vIxF_H = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vIx)));
                float32x4_t vIyF_L = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vIy)));
                float32x4_t vIyF_H = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vIy)));
                
                // Accumulate Sum(Ix*Diff)
                // Only 7 lanes (index 0..6). Lane 7 should be zeroed or handled.
                // We'll mask logic later or simpler:
                // Just use vsetq_lane to 0 for lane 3 of High part (idx 7).
                vDiff_H = vsetq_lane_f32(0.0f, vDiff_H, 3);
                
                vBox = vmlaq_f32(vBox, vIxF_L, vDiff_L);
                vBox = vmlaq_f32(vBox, vIxF_H, vDiff_H);
                vBoy = vmlaq_f32(vBoy, vIyF_L, vDiff_L);
                vBoy = vmlaq_f32(vBoy, vIyF_H, vDiff_H);
            }
            
            // Horizontal Sum
            bx = vgetq_lane_f32(vBox, 0) + vgetq_lane_f32(vBox, 1) + vgetq_lane_f32(vBox, 2) + vgetq_lane_f32(vBox, 3);
            by = vgetq_lane_f32(vBoy, 0) + vgetq_lane_f32(vBoy, 1) + vgetq_lane_f32(vBoy, 2) + vgetq_lane_f32(vBoy, 3);
#else
            // Scalar Mismatch calculation
            for (int dy = -win_r; dy <= win_r; ++dy) {
                int row_offset = (iy + dy) * w + ix;
                int row_offset_curr = (cy_i + dy) * w + cx_i;
                for (int dx = -win_r; dx <= win_r; ++dx) {
                     float valPrev = (float)prev_img.getData()[row_offset + dx]; // Can use direct ptr
                     float valIx = (float)Ix_img.data[row_offset + dx];
                     float valIy = (float)Iy_img.data[row_offset + dx];
                     
                     // Bilinear sample curr
                     int c_idx = row_offset_curr + dx;
                     const uint8_t* ptr = curr_img.getData() + c_idx;
                     float valCurr = w00 * ptr[0] + w01 * ptr[1] + 
                                     w10 * ptr[w] + w11 * ptr[w+1];
                                     
                     float diff = valCurr - valPrev;
                     bx += valIx * diff;
                     by += valIy * diff;
                }
            }
#endif
            
            // Compute Delta
            float delta_x = (Gyy * bx - Gxy * by) * inv_det;
            float delta_y = (Gxx * by - Gxy * bx) * inv_det;
            
            curr_x += delta_x;
            curr_y += delta_y;
            
            if (std::abs(delta_x) < 0.05f && std::abs(delta_y) < 0.05f) break;
        }
    }
    // Pyramid LK Entry Point
    void computeOpticalFlowPyrLK(const ::Image& prev, const ::Image& curr, 
                                 const std::vector<int>& pixels, 
                                 std::vector<float>& dx_out, 
                                 std::vector<float>& dy_out, 
                                 std::vector<float>& dir_out,
                                 int levels=3) 
    {
        int w = curr.width();
        
        dx_out.assign(pixels.size(), 0.0f);
        dy_out.assign(pixels.size(), 0.0f);
        dir_out.assign(pixels.size(), 0.0f);
        
        // Build Pyramids
        ImagePyramid prev_pyr, curr_pyr;
        buildPyramid(prev, prev_pyr, levels);
        buildPyramid(curr, curr_pyr, levels);
        
        for (size_t i = 0; i < pixels.size(); ++i) {
            int idx = pixels[i];
            int py = idx / w;
            int px = idx % w;
            
            // Initial guess (0 flow)
            float flow_x = 0;
            float flow_y = 0;
            
            // Iterate levels
            for (int l = levels - 1; l >= 0; --l) {
                if (l < levels - 1) {
                    flow_x *= 2.0f;
                    flow_y *= 2.0f;
                }
                
                float scaler = 1.0f / (float)(1 << l);
                float p_lvl_x = px * scaler;
                float p_lvl_y = py * scaler;
                
                float c_lvl_x = p_lvl_x + flow_x;
                float c_lvl_y = p_lvl_y + flow_y;
                
                // Refine
                computeLK_Level(prev_pyr, curr_pyr, l, p_lvl_x, p_lvl_y, c_lvl_x, c_lvl_y);
                
                flow_x = c_lvl_x - p_lvl_x;
                flow_y = c_lvl_y - p_lvl_y;
            }
            
            dx_out[i] = flow_x;
            dy_out[i] = flow_y;
            dir_out[i] = std::atan2(dy_out[i], dx_out[i]);
        }
    }
} // namespace LK_Utils



// Alias or Wrapper for Bed Region Mask
::Image createBedRegionMask(int width, int height, const std::vector<std::pair<int, int>>& points) {
    std::vector<std::pair<float, float>> floatPoints;
    for(auto& p : points) floatPoints.push_back({(float)p.first, (float)p.second});
    return createTrapezoidMask(width, height, floatPoints);
}



    struct FallCandidate {
        int id;
        float startX;
        float startY;
        int frames_monitored;
        int max_dist_detected; // Just for debug
    };

    struct ObservationState {
        int object_id;
        int trigger_frame;           // Frame when high momentum detected
        int frames_observed;         // Frames observed so far (in observation phase)
        int frames_waiting;          // Frames spent waiting for deceleration
        std::vector<float> momentum_samples;  // Momentum values during observation phase
        bool is_active;              // Whether currently in observation mode
        bool waiting_for_deceleration; // Whether waiting for momentum to drop before observation
        
        // Perspective Filter State
        int aligned_frames;
        int valid_angle_frames;
        
        // Rotation Check (Head-First Fall)
        std::deque<float> angle_history;
        bool rotation_detected;
        
        // Projection Check (Projected Dimensions)
        std::vector<float> proj_widths;
        std::vector<float> proj_heights;
        std::vector<float> proj_areas;
        std::vector<float> fg_bbox_areas; // NEW: For tracking true pixel bbox area of fg_obj
        // Posture State
        int flat_posture_frames;
        
        // Bed State
        float accumulated_bed_ratio;
        int frames_observed_wait;      // NEW: Frames during wait phase
        float accumulated_bed_ratio_wait; // NEW: Accumulated ratio during wait phase
        float peak_bed_ratio_wait = 0.0f;
        int edge_touch_frames_obs; // NEW: Edge Drop tracking
        
        // FG Object Tracking (Stability)
        float last_fg_cx = -1.0f;
        float last_fg_cy = -1.0f;
        bool last_fg_valid = false;
        bool center_ever_in_bed = false; // NEW
        bool has_matched_fg = false;      // NEW: Track if we've ever matched an FG since trigger
        int unmatched_fg_frames = 0; // NEW: Track continuous FG match failures
        
        // Momentum Tracking
        float peak_momentum = 0.0f; // NEW: Track peak during Wait phase

        ObservationState() : object_id(-1), trigger_frame(-1), frames_observed(0), 
                            frames_waiting(0), is_active(false), waiting_for_deceleration(false),
                            aligned_frames(0), valid_angle_frames(0), rotation_detected(false), flat_posture_frames(0), 
                            accumulated_bed_ratio(0.0f), frames_observed_wait(0), accumulated_bed_ratio_wait(0.0f),
                            peak_bed_ratio_wait(0.0f), edge_touch_frames_obs(0), center_ever_in_bed(false), 
                            has_matched_fg(false), unmatched_fg_frames(0), peak_momentum(0.0f),
                            trigger_pixel_count(0), accumulated_pixel_count(0) {}

        // Area Tracking
        int trigger_pixel_count;
        long accumulated_pixel_count;
        int last_case_num = 0; // NEW: Persist the triggering case ID

        // Fall Visualization Persistence
        int post_fall_counter = 0;
        float fall_snapshot_dx = 0.0f;
        float fall_snapshot_dy = 0.0f;
        float fall_snapshot_mom = 0.0f;

        // Post-Bed-Exit Threshold Window
        int post_bed_exit_counter = 0;  // Counts down for N frames after bed exit trigger
    };

class FallDetector::Impl {
public:
    hermes_safety::Guard safety;
    const int observation_frame_limit = [](){
        const char* value=std::getenv("HERMES_OBSERVATION_FRAMES");
        if(!value)return 45;
        char* end=nullptr;long n=std::strtol(value,&end,10);
        if(end==value||*end||n<1||n>10000)throw std::runtime_error("Invalid HERMES_OBSERVATION_FRAMES");
        return int(n);
    }();
    hermes_identity_a::Model<MotionObject, ::VisionSDK::ObjectFeatures> identity_a{true};
    std::vector<uint8_t> safety_input;
#ifdef HERMES_ENABLE_PERSON
    hermes_person::PersonBgController person_bg;
    hermes_person::FgReplayWriter fg_replay;
#endif
#ifdef HERMES_BG_STABILITY
    hermes_bg_stability::Model bg_stability{true};
#endif
public:
    std::unique_ptr<OptimizedBlockMotionEstimator> estimator;
    // perf(B): per-frame scratch buffers hoisted to members to avoid re-allocating
    // ~W*H every frame. Both are fully overwritten before being read each frame, so
    // reusing them across frames is byte-identical to the old per-frame locals.
    ::Image wrapper_buf;                   // B2: grayscale working image
    std::vector<unsigned char> mask_buf;   // B1: BG-diff foreground mask
    std::vector<MotionObject> current_objects;
    std::vector<std::vector<MotionObject>> object_history;
    InternalConfig config; // Use unified Config
    std::vector<::VisionSDK::ObjectFeatures> full_frame_objects;
    
    // New fields
    // Bed Region
    std::vector<std::pair<int, int>> bed_region = {{0,0}, {100,0}, {100,100}, {0,100}}; // Default
    bool has_homography = false;
    float homography_matrix[9];

    // Logic
    int fall_confirmation_counter = 0;
    bool in_fall_state = false;
    long long absolute_frame_count = 0; // Persistent frame counter

    // Face Detector
    FaceDetector faceDetector;
    // bool face_model_inited = false; // Removed duplicate
    
    // Profiling
    struct ProfilingData {
        long long total_time = 0;
        long long motion_est_time = 0;
        long long face_detect_time = 0; // Resize + Detect
        long long fall_logic_time = 0;
        int frame_count = 0;
        
        void Reset() {
             total_time = 0; 
             motion_est_time = 0; 
             face_detect_time = 0; 
             fall_logic_time = 0;
             frame_count = 0;
        }
    } prof;

    // Helper for timing
    long long get_now_us() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (long long)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
    }
    ::Image bedMask;
    bool hasBedMask = false;

    VisionSDKCallback callback;
    // bool is_bed_exit = false; // REMOVED GLOBAL
    std::map<int, bool> object_bed_exit_status; // Per-object status

    // ---- [DEBUG LOG] Per-frame CSV logging ----
    bool debug_log_enabled = false;
    BackgroundStatus_v1 background_status;
    std::ofstream debug_log_file;
    // ---- [DEBUG LOG] end ----
    
    uint64_t last_timestamp = 0; // Timestamp of previous frame
    hermes_timing::Recorder stage_timing{"input", "face_prepare_poll", "gray_geometry", "bg_mask_unknown", "foreground", "motion", "tracking", "pixel_stats", "bg_stability", "safety_history", "fall_logic", "post_logic", "bg_controller", "confirmation", "trace_output", "face_submit", "callback", "tail", "fg_mask", "fg_components", "fg_sort", "debug_csv"};
    hermes_timing::Recorder tracking_timing{
        {"setup", "extract", "merge", "identity_begin", "associate", "reconstruct", "copy_results", "metadata", "expired_cleanup", "stale_cleanup", "coasting", "safe_area", "bed_history", "workload", "legacy_associate"},
        {"identity_enabled", "active_blocks", "fg_count", "fg_pixels", "fg_max_pixels", "extracted_objects", "association_objects", "tracks_before", "mature_tracks", "footprint_pixels", "footprint_max_pixels", "cost_pairs", "cost_matrix_cells", "tracks_after", "objects_after", "assisted_count", "assisted_pixels", "expired_tracks", "stale_tracks", "persistent_ids", "observation_ids", "object_history_frames", "bed_history_ids", "bed_history_samples"}};
    std::vector<MotionObject> previous_objects; // Added for tracking
    int frame_idx = 0; // Added frame_idx definition
    
    // Fix: Move static variable from Detect() to here
    int fall_consecutive_frames = 0;
    
    // Bed Exit History: stores {inside_ratio, outside_ratio} per object
    // std::deque<std::pair<float, float>> bed_stats_history; // REMOVED GLOBAL
    std::map<int, std::deque<std::pair<float, float>>> object_bed_stats_history;
    
    // Slow Fall Logic: Accumulated descent distance (pixels) per object
    std::map<int, float> object_accumulated_descent;

    // --- Future-Based Post-Fall Check ---
    std::vector<FallCandidate> candidates;
    bool was_inside_bed = false; // State tracking

    // --- Case 5: Momentum Transition Observation ---
    std::map<int, ObservationState> observation_states;

    // Debug Visualization Mask Storage
    std::vector<uint8_t> lastMaskData;
    int lastMaskW = 0;
    int lastMaskH = 0;
    // Face Model Init State
    bool face_model_inited = false;
    bool last_has_face = false;
    FaceROI last_face_roi = {0,0,0,0,0.0f};
#ifdef HERMES_ENABLE_NPU_PERSON
    uint64_t face_source_stamp=0,face_stream_stamp=0;
    bool face_stream_started=false;
    int face_stream_w=0,face_stream_h=0;
    int face_crop_x=0,face_crop_y=0,face_crop_w=128,face_crop_h=128;
#endif
    
    // Tracking
    std::map<int, KalmanFilter> kalmanFilters;
    std::map<int, int> track_ttl; // NEW: Persistence counter
    int global_id_counter = 1000;

    // === NEW: Entry Filter and FG Verification ===
    
    // Entry Filter: Track when each object ID first appeared
    std::map<int, int> object_first_seen_frame;  // ID -> frame when first seen
    std::map<int, bool> object_is_new_entry;     // ID -> true if entered from edge
    
    // Pending Fall Verification with FG trend analysis
    struct PendingFall {
        int object_id;
        int trigger_frame;
        int lookback_start;
        std::vector<int> fg_history;  // FG count history from lookback start
        int frames_monitored;
        bool confirmed;
        bool rejected;
        bool is_high_landing; // New: Flag for high landing candidates requiring strict verification
        // NEW: Motion History for advanced verification
        std::vector<float> dx_history;
        std::vector<float> dy_history;
        std::vector<float> strength_history;
        float sf_verified_max_str = 0.0f; // V11/V12 Recall Check: Store Trigger MaxStr to survive verification history resets
        float sf_verified_up_cons = 0.0f; // V11/V12 Recall Check: Store Trigger UpCons to handle post-fall bounces
        float sf_verified_dir_var = 999.0f; // V12 Tuning: Store Trigger Direction Variance (Consistency)
        float pd_trigger_safe_ratio = 0.0f; // V17.1: Store Bed Safe Ratio at trigger
        float historical_bed_max = 0.0f; // V17.5: Max Safe Ratio in lookback window

    };
    std::vector<PendingFall> pending_falls;
    
    // Global FG history buffer (last 120 frames)
    std::deque<int> fg_count_history_buffer;
    
    
    // NEW: Persistent Object Block Cache for Robust FG Tracking (Object-local stats)
    
    // NEW: Persistent Object Block Cache for Robust FG Tracking (Object-local stats)
    std::map<int, std::vector<int>> persistent_object_blocks;
    
    // Stale Object Tracking: last frame each ID had real motion (strength > 0)
    std::map<int, long long> object_last_active_frame;
    
    // NEW: Store previous frame's foreground objects for ID matching & Rescue Mode
    std::vector<::VisionSDK::ObjectFeatures> previous_full_frame_objects;
    
    // Parameters
    static constexpr int LOOKBACK_FRAMES = 40;
    static constexpr int OBSERVATION_WINDOW = 30;
    static constexpr float DECLINE_THRESHOLD = 0.75f;
    static constexpr int ENTRY_SUPPRESS_FRAMES = 30;

    // Optical Flow Frame History
    //std::deque<::Image> raw_frame_history;

    // Simple 3x3 Box Blur for noise reduction
    void smoothImage(const ::Image& src, ::Image& dst) {
        int w = src.width();
        int h = src.height();
        if (dst.width() != w || dst.height() != h) {
            dst = src.clone(); // Ensure same size/format
        }
        const uint8_t* p_src = src.getData();
        uint8_t* p_dst = dst.getData();

        for (int y = 1; y < h - 1; ++y) {
            for (int x = 1; x < w - 1; ++x) {
                int sum = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        sum += p_src[(y + dy) * w + (x + dx)];
                    }
                }
                p_dst[y * w + x] = (uint8_t)(sum / 9);
            }
        }
    }

    // Integer-only Lucas-Kanade Optical Flow (PC Version)
    // Integer-only Lucas-Kanade Optical Flow (Replaced by Pyramid LK)
    void computeIntegerLK(const ::Image& prev, const ::Image& curr, 
                          const std::vector<int>& pixels, 
                          std::vector<float>& dx_out, 
                          std::vector<float>& dy_out, 
                          std::vector<float>& dir_out) {
         // Forward to Pyramid implementation (default 3 levels)
         LK_Utils::computeOpticalFlowPyrLK(prev, curr, pixels, dx_out, dy_out, dir_out, 3);
    }

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    // NEON-optimized Integer-only Lucas-Kanade (Replaced by Pyramid LK)
    void computeIntegerLK_NEON(const ::Image& prev, const ::Image& curr, 
                               const std::vector<int>& pixels, 
                               std::vector<float>& dx_out, 
                               std::vector<float>& dy_out, 
                               std::vector<float>& dir_out) {
         // Forward to Pyramid implementation (NEON inside)
         LK_Utils::computeOpticalFlowPyrLK(prev, curr, pixels, dx_out, dy_out, dir_out, 3);
    }
#endif

    hermes_diagnostics::EligibilityRecorder eligibility_diagnostics;
    std::map<int, hermes_fall_policy::Evidence> retained_triggers;
    hermes_diagnostics::EligibilityRow EligibilitySnapshot(const MotionObject& object,uint64_t stamp,bool bg_ready) {
        hermes_diagnostics::EligibilityRow row;
        row.frame=absolute_frame_count-1;row.stamp=stamp;row.id=object.id;row.bg_ready=bg_ready;
        row.identity_enabled=identity_a.enabled();
        row.identity_eligible=!row.identity_enabled||identity_a.eligible(object.id);
        auto track=identity_a.tracks.find(object.id);
        if(track!=identity_a.tracks.end()){
            row.mature=track->second.mature;
            row.confirmation_samples=track->second.confirmation_samples;
        }
        auto link=identity_a.links.find(object.id);
        if(link!=identity_a.links.end())row.ambiguous=link->second.ambiguous;
        row.history=hermes_diagnostics::examine_history(object_history,object.id);
        auto observation=observation_states.find(object.id);
        if(observation!=observation_states.end()){
            row.active=observation->second.is_active;
            row.waiting=observation->second.waiting_for_deceleration;
            row.post_fall=observation->second.post_fall_counter;
            if(config.enable_post_bed_exit_threshold&&observation->second.post_bed_exit_counter>0)
                row.threshold=20.0f*config.post_bed_exit_threshold_multiplier;
        }
        row.pixels=object.pixel_count;row.fg_area=object.fg_area;
        row.area_metric=config.use_fg_area_trigger?object.fg_area:object.pixel_count;
        row.area_threshold=config.use_fg_area_trigger?config.min_trigger_fg_area:3000;
        row.measured=safety.measured(object.id);
        // Bounds use the same block mapping as the confirmation path.
        const auto box=hermes_safety::Guard::bounds(object,wrapper_buf.width(),wrapper_buf.height(),config.grid_cols,config.grid_rows);
        row.x1=box.x1;row.y1=box.y1;row.x2=box.x2;row.y2=box.y2;
        return row;
    }
    std::ofstream diagnostic_trace;
    void LogTrace(int id, int frame, const char* type, float val, const std::string& msg) {
        if(!hermes_io::enabled())return;
        static const bool enabled=[](){const char* s=std::getenv("HERMES_FALL_REASON_TRACE");return s&&std::string(s)=="1";}();
        if(!enabled)return;
        if(!diagnostic_trace.is_open()) {
            diagnostic_trace.open("fall_reasons.csv");
            diagnostic_trace<<"sdk_frame,track_id,event,value,message\n";
        }
        diagnostic_trace<<frame<<','<<id<<','<<type<<','<<val<<','<<msg<<'\n';
    }

    Impl() {
        // Initialize estimator with default config
        estimator = std::unique_ptr<OptimizedBlockMotionEstimator>(
            new OptimizedBlockMotionEstimator(config.grid_cols, config.grid_rows, config.block_size, config.search_range)
        );
        estimator->setDiffCheckRange(config.history_size);
        estimator->setSearchMode(config.search_mode);
    }
    // Vectors reused per frame
    std::vector<MotionVector> motion_vectors;
    std::vector<BlockPosition> positions;
    std::vector<bool> changed_mask;
    std::vector<::Image> active_blocks;
    std::vector<int> active_indices;
    std::deque<int> global_pixel_history; // NEW for Fall Logic
    
    // Background Update Logic
    ::Image backgroundFrame;
    int bg_update_counter = 0;
    std::vector<int32_t> bg_accumulator; // For accumulating frames during init
    int bg_accumulated_count = 0;
    bool background_initialized_externally = false; // NEW
    std::vector<int> block_fg_scores_;    // NEW: per-block FG pixel count (mirrored for updateBackground)
    std::vector<int> block_protect_ttl_;  // NEW: consecutive frames each block has been FG-protected
    
    void updateBackground(const ::Image& current, const InternalConfig& cfg, int frame_idx, const std::vector<MotionObject>& objects) {
        // DEBUG_PRINT("[Debug] updateBackground called for frame %d\n", frame_idx);
        if (backgroundFrame.width() != current.width() || backgroundFrame.height() != current.height()) {
            backgroundFrame = current.clone();
            // Reset accumulator if size changes
            bg_accumulator.assign(current.width() * current.height() * current.getChannels(), 0);
            bg_accumulated_count = 0;
            DEBUG_PRINT("[Debug] updateBackground Reset Accumulator\n");
            return;
        }
        
        // 1. Initialization Phase (Average Logic)
        if (!background_initialized_externally && cfg.bg_init_start_frame > 0 && cfg.bg_init_end_frame > cfg.bg_init_start_frame) {
            if (frame_idx >= cfg.bg_init_start_frame && frame_idx <= cfg.bg_init_end_frame) {
                int size = current.width() * current.height() * current.getChannels();
                if(bg_accumulator.size() != size) bg_accumulator.resize(size, 0);
                
                const unsigned char* curr_ptr = current.getData();
                for(int i=safety.exclude?current.width()*(current.height()/cfg.grid_rows)*current.getChannels():0; i<size; ++i) {
                    bg_accumulator[i] += curr_ptr[i];
                }
                bg_accumulated_count++;
                
                // If this is the END frame, compute average
                if (frame_idx == cfg.bg_init_end_frame && bg_accumulated_count > 0) {
                     unsigned char* bg_ptr = backgroundFrame.getData();
                     for(int i=safety.exclude?current.width()*(current.height()/cfg.grid_rows)*current.getChannels():0; i<size; ++i) {
                         bg_ptr[i] = (unsigned char)(bg_accumulator[i] / bg_accumulated_count);
                     }
                     // Clear accumulator
                     std::vector<int32_t>().swap(bg_accumulator);
                     bg_accumulated_count = 0;
                     DEBUG_PRINT("[Debug] updateBackground Init Phase Complete.\n");
                }
                return; // During init, don't run normal update
            }
        }
        // 2. Periodic Update Phase
        float alpha = cfg.bg_update_alpha;
        if (alpha <= 0.0f) return;
        
        // Weighted Average
        // bg = (1-alpha)*bg + alpha*curr
        int alpha_int = (int)(alpha * 256.0f);
        if (alpha_int < 0) alpha_int = 0;
        if (alpha_int > 256) alpha_int = 256;
        int inv_alpha = 256 - alpha_int;
        
        // NEW: Create efficient FG Block Map
        // We only update background if the block is NOT occupied by an object
        std::vector<bool> is_fg_block(cfg.grid_cols * cfg.grid_rows, false);
        int total_fg_blocks = 0;
        
        for (const auto& obj : objects) {
            for (int b : obj.blocks) {
                if (b >= 0 && b < (int)is_fg_block.size()) {
                    is_fg_block[b] = true;
                    total_fg_blocks++;
                }
            }
        }

        // NEW anti-ghost: protection based on the FULL foreground coverage
        // (block_fg_scores_), not just the shrinking motion blocks -- so a person who
        // pauses stays protected and is not baked into the background. Bounded to
        // bg_protect_max_frames CONSECUTIVE covered frames per block, after which the
        // block is allowed to absorb (a permanently-static object still becomes BG).
        // block_protect_ttl_ counts in real frames (incremented by the update interval).
        if (cfg.bg_protect_max_frames > 0) {
            int nblk = cfg.grid_cols * cfg.grid_rows;
            if ((int)block_protect_ttl_.size() != nblk) block_protect_ttl_.assign(nblk, 0);
            const int inc = (cfg.bg_update_interval_frames > 0) ? cfg.bg_update_interval_frames : 1;
            for (int b = 0; b < nblk; ++b) {
                bool fg_cov = (b < (int)block_fg_scores_.size() &&
                               block_fg_scores_[b] >= cfg.bg_protect_min_fg);
                if (fg_cov) {
                    if (block_protect_ttl_[b] < cfg.bg_protect_max_frames) {
                        is_fg_block[b] = true;          // still within grace window -> protect
                        block_protect_ttl_[b] += inc;
                    }
                    // else: grace exhausted -> allow absorb (leave is_fg_block unchanged)
                } else {
                    block_protect_ttl_[b] = 0;          // coverage gone -> reset grace window
                }
            }
        }
        // Optimization: Pre-calculate block dimensions
        int W = current.width();
        int H = current.height();
        int C = current.getChannels();
        int bw = W / cfg.grid_cols;
        int bh = H / cfg.grid_rows;
        int bw_x_bh_C = bw * bh * C;

        unsigned char* bg_ptr = backgroundFrame.getData();
        const unsigned char* curr_ptr = current.getData();  
        
        int skipped_pixels = 0;
        
        // Iterate by Blocks to maximize check efficiency
        for (int r = 0; r < cfg.grid_rows; ++r) {
            for (int c = 0; c < cfg.grid_cols; ++c) {
                int block_idx = r * cfg.grid_cols + c;
                if(safety.exclude && r==0)continue;
                
                // If FG Block -> Skip Update (Selective Update)
                if (is_fg_block[block_idx]) {
                    // Count skipped pixels for debug?
                    skipped_pixels += bw_x_bh_C;
                    continue; 
                }
                
                // Else -> Update this block's pixels
                int y_start = r * bh;
                int y_end = (r == cfg.grid_rows - 1) ? H : (r + 1) * bh;
                int x_start = c * bw;
                int x_end = (c == cfg.grid_cols - 1) ? W : (c + 1) * bw;
                
                // Use Bed Mask for Fast Update if available
                const unsigned char* bed_ptr = hasBedMask ? bedMask.getData() : nullptr;
                int bed_w = hasBedMask ? bedMask.width() : 0;
                
                for (int y = y_start; y < y_end; ++y) {
                    int row_offset = y * W * C;
                    int bed_row_offset = y * bed_w;
                    
                    int x = x_start;
                    
                    if (bed_ptr == nullptr) {
                        // NO BED MASK: Fast NEON Path
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
                        int vec_len = x_end - x;
                        uint16x8_t valpha = vdupq_n_u16(alpha_int);
                        uint16x8_t vinv_alpha = vdupq_n_u16(inv_alpha);
                        
                        while (vec_len >= 16) {
                            int pix_idx = row_offset + x * C;
                            
                            if (C == 3) {
                                // Load 16 RGB pixels (48 bytes)
                                uint8x16x3_t vbg = vld3q_u8(bg_ptr + pix_idx);
                                uint8x16x3_t vcurr = vld3q_u8(curr_ptr + pix_idx);
                                
                                for (int k = 0; k < 3; ++k) {
                                    // Process low 8 pixels
                                    uint16x8_t bg_lo = vmovl_u8(vget_low_u8(vbg.val[k]));
                                    uint16x8_t curr_lo = vmovl_u8(vget_low_u8(vcurr.val[k]));
                                    uint16x8_t res_lo = vmulq_u16(bg_lo, vinv_alpha);
                                    res_lo = vmlaq_u16(res_lo, curr_lo, valpha);
                                    uint8x8_t out_lo = vmovn_u16(vshrq_n_u16(res_lo, 8));
                                    
                                    // Process high 8 pixels
                                    uint16x8_t bg_hi = vmovl_u8(vget_high_u8(vbg.val[k]));
                                    uint16x8_t curr_hi = vmovl_u8(vget_high_u8(vcurr.val[k]));
                                    uint16x8_t res_hi = vmulq_u16(bg_hi, vinv_alpha);
                                    res_hi = vmlaq_u16(res_hi, curr_hi, valpha);
                                    uint8x8_t out_hi = vmovn_u16(vshrq_n_u16(res_hi, 8));
                                    
                                    vbg.val[k] = vcombine_u8(out_lo, out_hi);
                                }
                                
                                vst3q_u8(bg_ptr + pix_idx, vbg);
                                
                            } else if (C == 1) {
                                uint8x16_t vbg = vld1q_u8(bg_ptr + pix_idx);
                                uint8x16_t vcurr = vld1q_u8(curr_ptr + pix_idx);
                                
                                uint16x8_t bg_lo = vmovl_u8(vget_low_u8(vbg));
                                uint16x8_t curr_lo = vmovl_u8(vget_low_u8(vcurr));
                                uint16x8_t res_lo = vmulq_u16(bg_lo, vinv_alpha);
                                res_lo = vmlaq_u16(res_lo, curr_lo, valpha);
                                uint8x8_t out_lo = vmovn_u16(vshrq_n_u16(res_lo, 8));
                                
                                uint16x8_t bg_hi = vmovl_u8(vget_high_u8(vbg));
                                uint16x8_t curr_hi = vmovl_u8(vget_high_u8(vcurr));
                                uint16x8_t res_hi = vmulq_u16(bg_hi, vinv_alpha);
                                res_hi = vmlaq_u16(res_hi, curr_hi, valpha);
                                uint8x8_t out_hi = vmovn_u16(vshrq_n_u16(res_hi, 8));
                                
                                vst1q_u8(bg_ptr + pix_idx, vcombine_u8(out_lo, out_hi));
                            }
                            
                            x += 16;
                            vec_len -= 16;
                        }
#endif
                        // Scalar tail for NO BED MASK
                        for (; x < x_end; ++x) {
                            int pix_idx = row_offset + x * C;
                            for (int k = 0; k < C; ++k) {
                                int idx = pix_idx + k;
                                int val = (bg_ptr[idx] * inv_alpha + curr_ptr[idx] * alpha_int) >> 8;
                                bg_ptr[idx] = (unsigned char)val;
                            }
                        }
                    } else 
                    {
                        // BED MASK: Scalar Path (due to varying per-pixel alpha)
                        int fast_alpha = (int)(alpha_int * cfg.bed_update_alpha_multiplier); 
                        if (fast_alpha > 256) fast_alpha = 256;
                        int fast_inv_alpha = 256 - fast_alpha;

#if defined(__ARM_NEON)
                        uint16x8_t v_alpha = vdupq_n_u16(alpha_int);
                        uint16x8_t v_inv_alpha = vdupq_n_u16(inv_alpha);
                        uint16x8_t v_f_alpha = vdupq_n_u16(fast_alpha);
                        uint16x8_t v_f_inv_alpha = vdupq_n_u16(fast_inv_alpha);
                        uint16x8_t zero_u16 = vdupq_n_u16(0);

                        int vec_len = x_end - x;
                        while(vec_len >= 16 && x + 16 <= bed_w) {
                            uint8x16_t v_bed = vld1q_u8(&bed_ptr[bed_row_offset + x]);
                            uint16x8_t bed_lo = vmovl_u8(vget_low_u8(v_bed));
                            uint16x8_t bed_hi = vmovl_u8(vget_high_u8(v_bed));
                            
                            // mask = 0xFFFF where bed == 0
                            uint16x8_t mask_lo = vceqq_u16(bed_lo, zero_u16);
                            uint16x8_t mask_hi = vceqq_u16(bed_hi, zero_u16);

                            uint16x8_t cur_a_lo = vbslq_u16(mask_lo, v_f_alpha, v_alpha);
                            uint16x8_t cur_a_hi = vbslq_u16(mask_hi, v_f_alpha, v_alpha);
                            
                            uint16x8_t cur_inv_a_lo = vbslq_u16(mask_lo, v_f_inv_alpha, v_inv_alpha);
                            uint16x8_t cur_inv_a_hi = vbslq_u16(mask_hi, v_f_inv_alpha, v_inv_alpha);
                            
                            int pix_idx = row_offset + x * C;
                            
                            if (C == 3) {
                                uint8x16x3_t vbg = vld3q_u8(bg_ptr + pix_idx);
                                uint8x16x3_t vcurr = vld3q_u8(curr_ptr + pix_idx);
                                
                                for (int k = 0; k < 3; ++k) {
                                    uint16x8_t bg_lo = vmovl_u8(vget_low_u8(vbg.val[k]));
                                    uint16x8_t curr_lo = vmovl_u8(vget_low_u8(vcurr.val[k]));
                                    uint16x8_t res_lo = vmulq_u16(bg_lo, cur_inv_a_lo);
                                    res_lo = vmlaq_u16(res_lo, curr_lo, cur_a_lo);
                                    uint8x8_t out_lo = vmovn_u16(vshrq_n_u16(res_lo, 8));
                                    
                                    uint16x8_t bg_hi = vmovl_u8(vget_high_u8(vbg.val[k]));
                                    uint16x8_t curr_hi = vmovl_u8(vget_high_u8(vcurr.val[k]));
                                    uint16x8_t res_hi = vmulq_u16(bg_hi, cur_inv_a_hi);
                                    res_hi = vmlaq_u16(res_hi, curr_hi, cur_a_hi);
                                    uint8x8_t out_hi = vmovn_u16(vshrq_n_u16(res_hi, 8));
                                    
                                    vbg.val[k] = vcombine_u8(out_lo, out_hi);
                                }
                                vst3q_u8(bg_ptr + pix_idx, vbg);
                            } else if (C == 1) {
                                uint8x16_t vbg = vld1q_u8(bg_ptr + pix_idx);
                                uint8x16_t vcurr = vld1q_u8(curr_ptr + pix_idx);
                                
                                uint16x8_t bg_lo = vmovl_u8(vget_low_u8(vbg));
                                uint16x8_t curr_lo = vmovl_u8(vget_low_u8(vcurr));
                                uint16x8_t res_lo = vmulq_u16(bg_lo, cur_inv_a_lo);
                                res_lo = vmlaq_u16(res_lo, curr_lo, cur_a_lo);
                                uint8x8_t out_lo = vmovn_u16(vshrq_n_u16(res_lo, 8));
                                
                                uint16x8_t bg_hi = vmovl_u8(vget_high_u8(vbg));
                                uint16x8_t curr_hi = vmovl_u8(vget_high_u8(vcurr));
                                uint16x8_t res_hi = vmulq_u16(bg_hi, cur_inv_a_hi);
                                res_hi = vmlaq_u16(res_hi, curr_hi, cur_a_hi);
                                uint8x8_t out_hi = vmovn_u16(vshrq_n_u16(res_hi, 8));
                                
                                vst1q_u8(bg_ptr + pix_idx, vcombine_u8(out_lo, out_hi));
                            }
                            
                            x += 16;
                            vec_len -= 16;
                        }
#endif
                        
                        // BED MASK: Scalar tail
                        for (; x < x_end; ++x) 
                        {
                            int pix_idx = row_offset + x * C;
                            
                            int current_alpha = alpha_int;
                            int current_inv_alpha = inv_alpha;
                            
                            if (x < bed_w && bed_ptr[bed_row_offset + x] == 0) {
                                current_alpha = fast_alpha; 
                                current_inv_alpha = fast_inv_alpha;
                            }

                            for (int k = 0; k < C; ++k) {
                                int idx = pix_idx + k;
                                int val = (bg_ptr[idx] * current_inv_alpha + curr_ptr[idx] * current_alpha) >> 8;
                                bg_ptr[idx] = (unsigned char)val;
                            }
                        }
                    }
                }
            }
        }
        if (total_fg_blocks > 0) {
            // DEBUG_PRINT("[Debug] updateBackground Selective: Skipped %d FG blocks.\n", total_fg_blocks);
        }
    }

    void Release() {
        eligibility_diagnostics.finish();
        stage_timing.finish("algorithm_timing.csv");
        tracking_timing.finish("tracking_timing.csv");
        if(diagnostic_trace.is_open()){diagnostic_trace.flush();diagnostic_trace.close();}
#ifdef HERMES_ENABLE_PERSON
        fg_replay.Finish();
        person_bg.Finish();
        safety.finish();
        identity_a.finish();
#endif
#ifdef HERMES_BG_STABILITY
        bg_stability.finish();bg_stability.reset();
#endif
        // 1. Release NPU Face Detector MMZ memory
        faceDetector.Release();

        // 2. Clear STL containers to free CPU memory
        current_objects.clear();
        current_objects.shrink_to_fit();
        
        object_history.clear();
        object_history.shrink_to_fit();
        
        full_frame_objects.clear();
        full_frame_objects.shrink_to_fit();
        
        bed_region.clear();
        bed_region.shrink_to_fit();
        // Restore default bed region
        bed_region = {{0,0}, {100,0}, {100,100}, {0,100}};
        
        object_bed_exit_status.clear();
        object_bed_stats_history.clear();
        object_accumulated_descent.clear();
        candidates.clear();
        candidates.shrink_to_fit();
        
        safety.reset();
        identity_a.reset();
        observation_states.clear();
        retained_triggers.clear();
        
        lastMaskData.clear();
        lastMaskData.shrink_to_fit();
        lastMaskW = 0;
        lastMaskH = 0;
        
        kalmanFilters.clear();
        track_ttl.clear();
        
        object_first_seen_frame.clear();
        object_is_new_entry.clear();
        
        pending_falls.clear();
        pending_falls.shrink_to_fit();
        
        fg_count_history_buffer.clear();
        persistent_object_blocks.clear();
        object_last_active_frame.clear();
        
        previous_full_frame_objects.clear();
        previous_full_frame_objects.shrink_to_fit();

        previous_objects.clear();
        previous_objects.shrink_to_fit();

        // 3. Reset state counters
        fall_confirmation_counter = 0;
        in_fall_state = false;
        absolute_frame_count = 0;
        background_status=BackgroundStatus_v1{};
        backgroundFrame=::Image();
        bg_update_counter=bg_accumulated_count=0;
        bg_accumulator.clear();background_initialized_externally=false;
        block_fg_scores_.clear();block_protect_ttl_.clear();
        global_pixel_history.clear();estimator.reset();
        frame_idx = 0;
        fall_consecutive_frames = 0;
        face_model_inited = false;
#ifdef HERMES_ENABLE_NPU_PERSON
        face_stream_started=false;
#endif
        last_has_face = false;
        last_face_roi = {0,0,0,0,0.0f};
        hasBedMask = false;
        global_id_counter = 1000;
        last_timestamp = 0;
        
        prof.Reset();
    }
};

FallDetector::FallDetector() : pImpl(std::make_shared<Impl>()) {}
FallDetector::~FallDetector() = default;

void FallDetector::Release() {
    pImpl->Release();
}


void FallDetector::SetConfig(const InternalConfig& config) {
    bool gridChanged = (config.grid_cols != pImpl->config.grid_cols ||
                        config.grid_rows != pImpl->config.grid_rows ||
                        config.block_size != pImpl->config.block_size ||
                        config.search_range != pImpl->config.search_range);
    
#ifdef HERMES_ENABLE_NPU_PERSON
    if(!config.enable_face_detection || gridChanged){
        pImpl->faceDetector.ResetAsync();pImpl->last_has_face=false;pImpl->last_face_roi={};
    }
#endif
    pImpl->config = config;
    if(!hermes_io::enabled()) {
        pImpl->config.only_save_raw=false;
        pImpl->config.enable_save_images=false;
        pImpl->config.enable_save_bg_mask=false;
    } // Update internal config

    if (gridChanged || !pImpl->estimator) {
        pImpl->estimator.reset(new OptimizedBlockMotionEstimator(
            config.grid_cols, config.grid_rows, config.block_size, config.search_range));
    }
    
    pImpl->estimator->setDiffCheckRange(config.history_size);
    pImpl->estimator->setSearchMode(config.search_mode);
    pImpl->estimator->setBlockDecay(config.enable_block_decay, config.block_decay_frames);
    pImpl->estimator->setBlockDilation(config.enable_block_dilation);

    // Re-verify bed region
    if (!pImpl->bed_region.empty()) {
        pImpl->bedMask = createBedRegionMask(800, 600, pImpl->bed_region); // Assume size or handle resize dynamically?
    }
    pImpl->hasBedMask = !pImpl->bed_region.empty();

    // Initialize Face Detector
    // Update Verification Flags - Handled in HermesII_sdk.cpp via pImpl->config

    if (pImpl->config.enable_face_detection && !pImpl->face_model_inited) {
         if (ENABLE_DEBUG_PRINT) std::cout << "[FallDetector::SetConfig] Initializing FaceDetector..." << std::endl;
         std::string path = pImpl->config.model_path.empty() ? "res/blaze_face_detect_nnp310_128x128.ty" : pImpl->config.model_path;
         StatusCode ret = pImpl->faceDetector.Init(path);
         if (ret != StatusCode::OK) {
             //if (ENABLE_DEBUG_PRINT) 
             std::cout << "[FallDetector::SetConfig] FaceDetector Init Failed: " << (int)ret << std::endl;
#ifdef HERMES_ENABLE_NPU_PERSON
             throw std::runtime_error("Enabled face backend could not initialize");
#endif
             // Do NOT set true, allows retry on next Config call or manually? 
             // Actually, Config is usually called once. If it fails, maybe we should try in Detect too?
             // But let's stick to Config first.
         } else {
             //if (ENABLE_DEBUG_PRINT) 
             std::cout << "[FallDetector::SetConfig] FaceDetector Init OK" << std::endl;
             pImpl->face_model_inited = true;
         }
    }
}

void FallDetector::SetBedRegion(const std::vector<std::pair<int, int>>& points) {
#ifdef HERMES_BG_STABILITY
    pImpl->bg_stability.reset();
    pImpl->background_status=BackgroundStatus_v1{};
    if(pImpl->bg_stability.enabled)pImpl->background_status.state=BackgroundState::WaitingInitialBackground;
#endif
#ifdef HERMES_ENABLE_NPU_PERSON
    pImpl->faceDetector.ResetAsync();pImpl->last_has_face=false;pImpl->last_face_roi={};
#endif
    pImpl->bed_region = points;
    pImpl->hasBedMask = false; 
    if (!points.empty()) {
        pImpl->hasBedMask = true; // Signal that we have a region
        if(points.size() == 4) 
        {
             pImpl->has_homography = computeHomography(points, 100.0f, 200.0f, pImpl->homography_matrix);
             if(pImpl->has_homography) DEBUG_PRINT("[FallDetector] Homography Computed Successfully.\n");
             else DEBUG_PRINT("[FallDetector] Failed to compute Homography (Singular?).\n");
             
             std::cout << "[FallDetector] Bed Region Set Successfully, point " << points[0].first << ", " << points[0].second << ", " << points[1].first << ", " << points[1].second << ", " << points[2].first << ", " << points[2].second << ", " << points[3].first << ", " << points[3].second << ", " << std::endl;
        } else {
             pImpl->has_homography = false;
        }
    } else {
        pImpl->has_homography = false;
    }
    pImpl->bedMask = ::Image(); // Clear
}


void FallDetector::RegisterCallback(VisionSDKCallback cb) {
    // NEW: Save current full_frame_objects for Rescue Mode in next frame
    pImpl->previous_full_frame_objects = pImpl->full_frame_objects;
    pImpl->callback = cb;
}

void FallDetector::SetHistorySize(int n) {
  pImpl->config.history_size = n;
  if(pImpl->estimator) pImpl->estimator->setDiffCheckRange(n);
}

// ---- [DEBUG LOG] EnableDebugLog ----
void FallDetector::EnableDebugLog(const std::string& filepath) {
    if(!hermes_io::enabled())return;
    pImpl->debug_log_file.open(filepath, std::ios::out | std::ios::trunc);
    if (pImpl->debug_log_file.is_open()) {
        pImpl->debug_log_enabled = true;
        // Write CSV header
        pImpl->debug_log_file
            << "frame_idx,obj_id,num_objects,global_fg_count,"
            << "centerX,centerY,avgDx,avgDy,strength,acceleration,"
            << "pixel_count,safe_area_ratio,block_count,"
            << "matched_fg_id,fg_match_dist,"
            << "detect_duration_us,total_changed_blocks,"
            << "detection_phase,"
            << "frames_observed,frames_waiting,"
            << "peak_momentum,momentum_samples_count,"
            << "flat_posture_frames,center_ever_in_bed,acc_bed_ratio,"
            << "proj_w_median,proj_h_median,proj_area_median,"
            << "bed_exit_status,"
            << "bed_inside_ratio_avg_old,bed_inside_ratio_avg_new,"
            << "bed_outside_ratio_avg_old,bed_outside_ratio_avg_new,"
            << "post_fall_counter,is_fall_this_frame,fall_type,"
            << "has_face,face_x1,face_y1,face_x2,face_y2,face_score,face_ran_this_frame" << std::endl;
        pImpl->debug_log_file.flush();
        std::cout << "[SDK] Debug log opened: " << filepath << std::endl;
    } else {
        std::cerr << "[SDK] Warning: Cannot open debug log: " << filepath << std::endl;
    }
}
// ---- [DEBUG LOG] end ----

// Removed SetBedRegion and SetTrapPoints as they are replaced by LoadBedRegion
// void FallDetector::SetBedRegion(const ::Image& bedRegion) {
//     pImpl->bedRegion = bedRegion.clone();
// }

// void FallDetector::SetTrapPoints(const std::vector<std::pair<float, float>>& points) {
//     pImpl->trapPoints = points;
// }



// Helper: Calculate Overlap Percentage (Block Intersection / Prev Size)
float calculateOverlap(const MotionObject& curr, const MotionObject& prev) {
    if (prev.blocks.empty()) return 0.0f;
    int intersection = 0;
    // Assuming blocks are sorted or we use a set for O(N log N) or unsorted O(N*M)
    // Since vectors are small (blocks), O(N*M) is fine.
    for (int cb : curr.blocks) {
        for (int pb : prev.blocks) {
            if (cb == pb) {
                intersection++;
                break;
            }
        }
    }
    return (float)intersection / prev.blocks.size();
}

void TrackObjects(std::vector<MotionObject>& current, const std::vector<MotionObject>& previous, 
                  const InternalConfig& config, 
                  std::map<int, KalmanFilter>& kalmanFilters,
                  std::map<int, int>& track_ttl,
                  int& global_id_counter,
                  std::map<int, int>& object_first_seen_frame,
                  std::map<int, bool>& object_is_new_entry,
                  std::map<int, std::vector<int>>& persistent_object_blocks,
                  int frame_idx,
                  std::vector<int>& expired_ids,
                   const std::map<int, ObservationState>& observation_states) 
{
    DEBUG_PRINT("[Debug] TrackObjects Start. Current: %zu Previous: %zu\n", current.size(), previous.size());
    float threshold = config.tracking_overlap_threshold;
    int mode = config.tracking_mode; // 1=Original, 2=Hungarian, 3=Kalman, 4=SORT
    int grid_cols = config.grid_cols;
    int grid_rows = config.grid_rows;

    // Coordinates in this function are in GRID BLOCK units (whole grid is only
    // ~10x6 .. 50x28 blocks), NOT pixels. Gates must therefore be block-scale:
    // a track that cannot find an object within kMaxMatchDistBlocks must go to
    // coasting/TTL instead of grabbing a blob on the other side of the frame,
    // and two tracks only count as duplicates when they practically coincide.
    // (Previously these were 50/100 "pixel-scale" values, which never rejected
    // anything on a grid: the oldest ID hopped between distinct objects and
    // the newer ID got killed as a "duplicate" every frame.)
    const float kMaxMatchDistBlocks = 3.0f;   // same scale as Mode 1's dist<3.0
    const float kDuplicateDistBlocks = 1.5f;

    // Helper lambda to detect edge entry
    auto detectEdgeEntry = [&](const MotionObject& obj, int new_id) {
        // Calculate bounding box from blocks
        int min_r = grid_rows, max_r = 0, min_c = grid_cols, max_c = 0;
        for (int blk : obj.blocks) {
            int r = blk / grid_cols;
            int c = blk % grid_cols;
            if (r < min_r) min_r = r;
            if (r > max_r) max_r = r;
            if (c < min_c) min_c = c;
            if (c > max_c) max_c = c;
        }
        
        // Check if touches any edge
        bool touches_edge = (min_r == 0 || max_r >= grid_rows - 1 || 
                            min_c == 0 || max_c >= grid_cols - 1);
        
        object_first_seen_frame[new_id] = frame_idx;
        object_is_new_entry[new_id] = touches_edge;
        
        if (touches_edge) {
            DEBUG_PRINT("[EntryFilter] New object ID %d touches edge at frame %d\n", new_id, frame_idx);
        }
    };

    if (previous.empty()) {
        for (auto& obj : current) {
             bool was_new = (obj.id < 1000);
             if (was_new) obj.id = global_id_counter++; // New ID
             PushTrajectoryPoint(obj, (int)obj.centerX, (int)obj.centerY);
             
             // Track entry filter info for new objects
             if (was_new) {
                 detectEdgeEntry(obj, obj.id);
             }
             
             // Init Kalman for new objects (Mode 3/4)
             if (mode >= 3) {
                 KalmanFilter kf(obj.centerX, obj.centerY);
                 kalmanFilters.insert({obj.id, kf});
             }
        }
        DEBUG_PRINT("[Debug] TrackObjects End (No Previous Objects).\n");
        return;
    }

    // --- MODE 1: ORIGINAL (Greedy based on Overlap + Distance with Split/Merge) ---
    if (mode == 1) {
        // Association Map: Curr -> [Prev Indices]
        std::map<int, std::vector<int>> currToPrev;
        std::map<int, std::vector<int>> prevToCurr;

        // 1. Identify Overlaps
        for (size_t i = 0; i < current.size(); ++i) {
            for (size_t j = 0; j < previous.size(); ++j) {
                float overlap = calculateOverlap(current[i], previous[j]);
                bool is_match = false;
                if (overlap > threshold) {
                    is_match = true;
                } else {
                    float dx = current[i].centerX - previous[j].centerX;
                    float dy = current[i].centerY - previous[j].centerY;
                    float dist = std::sqrt(dx*dx + dy*dy);
                    if (dist < 3.0f) is_match = true;
                }
                
                if (is_match) {
                    currToPrev[i].push_back(j);
                    prevToCurr[j].push_back(i);
                }
            }
        }

        // 2. Process Associations (Split/Merge/Match)
        // Case A: Split (One Prev -> Many Curr)
        for (auto const& item : prevToCurr) {
            int prevIdx = item.first;
            auto& currIndices = item.second;
            if (currIndices.size() > 1) {
                const auto& pObj = previous[prevIdx];
                float sumX = 0, sumY = 0;
                for (int objIdx : currIndices) {
                     sumX += current[objIdx].centerX;
                     sumY += current[objIdx].centerY;
                }
                float avgX = sumX / currIndices.size();
                float avgY = sumY / currIndices.size();
                
                for (int objIdx : currIndices) {
                    current[objIdx].id = pObj.id;
                    current[objIdx].trajectory = pObj.trajectory;
                    PushTrajectoryPoint(current[objIdx], (int)avgX, (int)avgY);
                    
                    // Fallback Strength Calculation (Centroid Speed)
                    float cx = current[objIdx].centerX;
                    float cy = current[objIdx].centerY;
                    float px = pObj.centerX;
                    float py = pObj.centerY;
                    float dist_blocks = std::sqrt(std::pow(cx-px, 2) + std::pow(cy-py, 2));
                    
                    // If ME strength is suspiciously low but object moved, use centroid speed
                    // Threshold: 0.05 blocks (e.g. ~1-2 pixels)
                    // DEBUG: Print diff
                    // DEBUG_PRINT("[TrackDebug] ID:%d Str:%.2f DistBlk:%.3f\n", current[objIdx].id, current[objIdx].strength, dist_blocks);
                    
                    if (current[objIdx].strength < 0.5f && dist_blocks > 0.05f) {
                        float pixel_dist = dist_blocks * config.block_size;
                        current[objIdx].strength = pixel_dist;
                        // Also update avgDx/avgDy to reflect this?
                        current[objIdx].avgDx = (cx - px) * config.block_size;
                        current[objIdx].avgDy = (cy - py) * config.block_size;
                        DEBUG_PRINT("[TrackFallback] ID %d Used Centroid Speed (Blocks: %.3f -> Pixels: %.1f)\n", current[objIdx].id, dist_blocks, pixel_dist);
                    }
                    
                    current[objIdx].acceleration = current[objIdx].strength - pObj.strength;
                }
            }
        }

        // Case B: Merge or 1-to-1
        for (auto const& item : currToPrev) {
            int currIdx = item.first;
            auto& prevIndices = item.second;
             if (prevIndices.size() > 1) {
                 // Merge
                 int minID = 999999;
                 int bestPrevIdx = -1;
                 for (int pIdx : prevIndices) {
                     if (previous[pIdx].id < minID) {
                         minID = previous[pIdx].id;
                         bestPrevIdx = pIdx;
                     }
                 }
                 // Logic: Inherit Smallest ID
                 current[currIdx].id = minID;
                 current[currIdx].trajectory = previous[bestPrevIdx].trajectory;
                 float avgPrevStrength = 0;
                 for (int pIdx : prevIndices) avgPrevStrength += previous[pIdx].strength;
                 avgPrevStrength /= prevIndices.size();
                 
                 // Fallback Strength
                 float dist = 0.0f; // Hard to define dist for merge. Use ME strength.
                 
                 current[currIdx].acceleration = current[currIdx].strength - avgPrevStrength;
                 PushTrajectoryPoint(current[currIdx], (int)current[currIdx].centerX, (int)current[currIdx].centerY);
             } 
             else if (prevIndices.size() == 1) {
                 int pIdx = prevIndices[0];
                 if (prevToCurr[pIdx].size() == 1) {
                     // 1-to-1
                     current[currIdx].id = previous[pIdx].id;
                     current[currIdx].trajectory = previous[pIdx].trajectory;
                     
                     // Fallback Strength (Centroid)
                     float cx = current[currIdx].centerX;
                     float cy = current[currIdx].centerY;
                     float px = previous[pIdx].centerX;
                     float py = previous[pIdx].centerY;
                     float dist_blocks = std::sqrt(std::pow(cx-px, 2) + std::pow(cy-py, 2));
                     
                     if (current[currIdx].strength < 0.5f && dist_blocks > 0.05f) {
                         float pixel_dist = dist_blocks * config.block_size;
                         current[currIdx].strength = pixel_dist;
                         current[currIdx].avgDx = (cx - px) * config.block_size;
                         current[currIdx].avgDy = (cy - py) * config.block_size;
                         DEBUG_PRINT("[TrackFallback] ID %d Used Centroid Speed (Blocks: %.3f -> Pixels: %.1f)\n", current[currIdx].id, dist_blocks, pixel_dist);
                     }

                     PushTrajectoryPoint(current[currIdx], (int)cx, (int)cy);
                     current[currIdx].acceleration = current[currIdx].strength - previous[pIdx].strength;
                 }
             }
        }
    }
    // --- MODE 2, 3, 4: Standard Matching (1-to-1) ---
    // --- MODE 2, 3, 4: Standard Matching (1-to-1) ---
    else {
        // Prepare Cost Matrix
        // Rows: Active Tracks (from Kalman Filters) for Mode 3/4, or Previous for Mode 2
        // Cols: Current Objects
        
        std::vector<int> trackIDs;
        std::vector<std::pair<float, float>> trackPositions; // Predicted or Last Known

        if (mode >= 3) {
            // Use PERSISTENT TRACKS (Coasting)
            for (auto& kv : kalmanFilters) {
                trackIDs.push_back(kv.first);
                KalmanFilter& kf = kv.second;
                // Restore the predict step (advance by velocity + add process noise so
                // the covariance/gain stay responsive). A refactor dropped this call,
                // which made the filter freeze/lag and split continuing tracks.
                if (config.enable_kalman_predict) kf.Predict();
                float kx, ky;
                kf.GetState(kx, ky);
                trackPositions.push_back({kx, ky});
                //DEBUG_PRINT("[TrackDebug] TrackID %d (TTL %d) Pos (%.1f, %.1f)\n", kv.first, track_ttl[kv.first], kx, ky);
            }
        } else {
            // Mode 2: Use Previous Frame Objects
            for (const auto& p : previous) {
                trackIDs.push_back(p.id);
                trackPositions.push_back({p.centerX, p.centerY});
            }
        }

        int rows = trackIDs.size();
        int cols = current.size();
        std::vector<std::vector<float>> costMatrix(rows, std::vector<float>(cols));

        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                float cost = 0;
                float tx = trackPositions[i].first;
                float ty = trackPositions[i].second;
                float dx = current[j].centerX - tx;
                float dy = current[j].centerY - ty;
                cost = std::sqrt(dx*dx + dy*dy);
                
                //DEBUG_PRINT("[TrackDebug] Cost T%d -> Obj%d (%.1f, %.1f) vs (%.1f, %.1f) = Dist %.2f\n", 
                //        trackIDs[i], j, tx, ty, current[j].centerX, current[j].centerY, cost);
                
                // Gating (block units)
                if (cost > kMaxMatchDistBlocks) cost = 99999.0f;
                costMatrix[i][j] = cost;
            }
        }

        std::vector<int> assignment;
        if (mode == 3) {
             // Greedy
             assignment.assign(rows, -1);
             std::vector<bool> colUsed(cols, false);
             for(int i=0; i<rows; ++i) {
                 float minC = 9999.0f;
                 int bestJ = -1;
                 for(int j=0; j<cols; ++j) {
                     if(!colUsed[j] && costMatrix[i][j] < minC) {
                         minC = costMatrix[i][j];
                         bestJ = j;
                     }
                 }
                 if(bestJ != -1 && minC <= kMaxMatchDistBlocks) {
                     assignment[i] = bestJ;
                     colUsed[bestJ] = true;
                 }
             }
        } else {
            // Hungarian (Mode 2 & 4)
            assignment = HungarianAlgorithm::Solve(costMatrix);
        }

        // Apply Assignment
        std::vector<bool> currentMatched(cols, false);
        
        // 1. Process Tracks (Rows)
        for (int i = 0; i < rows; ++i) {
            int trackID = trackIDs[i];
            int j = assignment[i];
            
            bool matched = false;
            
            if (j >= 0 && j < cols) {
                //DEBUG_PRINT("[TrackDebug] Assignment T%d -> Obj%d. Cost %.2f\n", trackID, j, costMatrix[i][j]);
                if (costMatrix[i][j] <= kMaxMatchDistBlocks) {
                    matched = true;
                    currentMatched[j] = true;
                    
                    // Inherit ID
                    //DEBUG_PRINT("[TrackDebug] MERGE: Obj %d inherits T%d\n", j, trackID);
                    current[j].id = trackID;
                    
                    // Inherit Trajectory? 
                    // Previous trajectory is in `previous` vector, but `trackID` comes from Map.
                    // We might not have trajectory history if it was coasting (not in previous).
                    // This is a limitation: Trajectory vector is in MotionObject, not in KalmanFilter.
                    // It's acceptable for now: resumed object has ID, trajectory starts fresh or from last point?
                    // User asked for "Inherit ID". Trajectory is nice to have but secondary.
                    
                    // Update Kalman
                         kalmanFilters.at(trackID).Update(current[j].centerX, current[j].centerY);
                         
                         // Use Kalman Velocity for Strength if ME failed
                         float kvx = kalmanFilters.at(trackID).x[2];
                         float kvy = kalmanFilters.at(trackID).x[3];
                         float k_strength = std::sqrt(kvx*kvx + kvy*kvy);
                         
                         // Threshold 0.5 pixels
                         if (current[j].strength < 0.5f && k_strength > 0.5f) {
                              current[j].strength = k_strength;
                              current[j].avgDx = kvx;
                              current[j].avgDy = kvy;
                          }
                          
                          // Calculate Acceleration (if we can find previous strength)
                          // Note: previous vector might not align with trackIDs if coasting.
                          // Limitation: If coasting, we lost previous strength history unless stored in Kalman/Map.
                          // Iterate previous to find strength?
                          float prevStrength = 0.0f;
                          bool foundPrev = false;
                          for(const auto& p : previous) {
                              if(p.id == trackID) {
                                  prevStrength = p.strength;
                                  foundPrev = true; 
                                  break;
                              }
                          }
                          // If not in previous (was coasting), assume constant velocity (acc=0) or 0 strength?
                          // For now, if found, calc accel.
                          if (foundPrev) {
                               current[j].acceleration = current[j].strength - prevStrength;
                          } else {
                               current[j].acceleration = 0.0f; // Reset if resumed from coasting
                          }

                    // RESET TTL
                    track_ttl[trackID] = config.tracking_ttl; // Configurable TTL
                }
            }

            if (!matched && mode >= 3) {
                 // TRACK LOST (Coasting)
                 
                 // NEW: TTL Reward for Case 5 (Keep alive during observation)
                 bool in_observation = false;
                 if (observation_states.count(trackID)) {
                     const auto& state = observation_states.at(trackID);
                     if (state.is_active || state.waiting_for_deceleration) {
                         in_observation = true;
                     }
                 }

                 if (in_observation) {
                     track_ttl[trackID] = config.tracking_ttl; // Constant reward / protection
                 } else {
                     // Decrement TTL
                     if (track_ttl.find(trackID) == track_ttl.end()) track_ttl[trackID] = config.tracking_ttl;
                     track_ttl[trackID]--;
                 }

                 if (track_ttl[trackID] <= 0) {
                     kalmanFilters.erase(trackID);
                     track_ttl.erase(trackID);
                     expired_ids.push_back(trackID);
                     // std::cout << "Track " << trackID << " Expired." << std::endl;
                 }
            }
        }
        
        // --- DUPLICATE REMOVAL LOGIC (Fix ID Flickering) ---
        // Check if any "Zombie" tracks are colliding with "Assigned" objects
        if (mode >= 3) {
            std::vector<int> tracksToRemove;
            for(int j=0; j<cols; ++j) {
                if(currentMatched[j]) {
                    int assignedID = current[j].id;
                    float cx = current[j].centerX;
                    float cy = current[j].centerY;
                    
                    // Check against ALL existing tracks (potential zombies)
                    for(auto& kv : kalmanFilters) {
                        int otherID = kv.first;
                        if (otherID == assignedID) continue; // Skip self
                        
                        // Check distance
                        float kx, ky; 
                        kv.second.GetState(kx, ky);
                        float dx = cx - kx;
                        float dy = cy - ky;
                        float dist = std::sqrt(dx*dx + dy*dy);
                        
                        if (dist < kDuplicateDistBlocks) {
                             // COLLISION DETECTED
                             // Scenario: Assigned 1011, but 1010 is also right here.
                             // Prefer Older ID (Smaller)
                             if (otherID < assignedID) {
                                 // Swap! Inherit the older ID
                                 DEBUG_PRINT("[TrackFix] Swap ID %d -> %d (Prefer Older). Kill %d.\n", assignedID, otherID, assignedID);
                                 tracksToRemove.push_back(assignedID); // Kill the newer one we just assigned
                                 current[j].id = otherID; // Update object to older ID
                                 
                                 // Update Assignment Ref for future loops (though we break/continue)
                                 assignedID = otherID; 
                                 
                                 // Also need to Update the Kalman Filter for the SWAPPED ID (otherID)
                                 kalmanFilters.at(otherID).Update(cx, cy);
                                 track_ttl[otherID] = config.tracking_ttl; // Reset TTL for revived old track
                             } else {
                                 // Zombie is newer (or just duplicate). Kill it.
                                 DEBUG_PRINT("[TrackFix] Kill Duplicate Track %d (Assigned %d is Older/Better)\n", otherID, assignedID);
                                 tracksToRemove.push_back(otherID);
                             }
                        }
                    }
                }
            }
            // Execute Removal
            for(int id : tracksToRemove) {
                kalmanFilters.erase(id);
                track_ttl.erase(id);
                persistent_object_blocks.erase(id);
                expired_ids.push_back(id);
                
                // Also remove from the 'current' object list so we don't return duplicates
                for (size_t k = 0; k < current.size(); ) {
                    if (current[k].id == id) {
                        current.erase(current.begin() + k);
                        if (k < currentMatched.size()) {
                            currentMatched.erase(currentMatched.begin() + k);
                        }
                        // Update cols dynamically to keep in sync with current.size()
                        cols = current.size();
                    } else {
                        k++;
                    }
                }
            }
        }
        
        // Handle Unmatched Current Objects (New IDs)
        for(int j=0; j<cols; ++j) {
            if(!currentMatched[j]) {
                // New Object
                bool was_new = (current[j].id < 1000);
                if (was_new) current[j].id = global_id_counter++;
                 PushTrajectoryPoint(current[j], (int)current[j].centerX, (int)current[j].centerY);
                 
                 // Track entry filter info for new objects
                 if (was_new) {
                     detectEdgeEntry(current[j], current[j].id);
                 }
                 
                 // Init Kalman
                 if (mode >= 3) {
                     KalmanFilter kf(current[j].centerX, current[j].centerY);
                     kalmanFilters.insert({current[j].id, kf});
                     track_ttl[current[j].id] = config.tracking_ttl; // Configurable TTL
                 }
            }
        }
    }

    // FINAL SAFETY: Guarantee Unique IDs
    // The previous logic (swaps, etc.) might have left duplicates.
    // We sort by ID, then unique them to ensure downstream can trust ID Uniqueness.
    if (!current.empty()) {
        std::sort(current.begin(), current.end(), [](const MotionObject& a, const MotionObject& b){
            return a.id < b.id;
        });
        auto last = std::unique(current.begin(), current.end(), [](const MotionObject& a, const MotionObject& b){
            return a.id == b.id; 
        });
        current.erase(last, current.end());
    }

    // Mode 1 (Legacy) - No change
    if (mode == 1) {
        for (auto& obj : current) {
            if (obj.trajectory.empty()) {
                bool was_new = (obj.id < 1000);
                if (was_new) obj.id = global_id_counter++;
                PushTrajectoryPoint(obj, (int)obj.centerX, (int)obj.centerY);
                if (was_new) {
                    detectEdgeEntry(obj, obj.id);
                }
            }
        }
    }
    
    // NEW: Update Persistent Block Cache for all current (matched) objects
    for (const auto& obj : current) {
        if (obj.id >= 1000) {
            persistent_object_blocks[obj.id] = obj.blocks;
        }
    }

    DEBUG_PRINT("[Debug] TrackObjects End.\n");
}


// ==================================================================================
//  NEW Fall Detection Logic (Momentum Trend + Pixel Trend)
// ==================================================================================

// Helper: Calculate Trend (Check for "High to Low" pattern)
// Returns true if there is a significant decreasing trend.
// Also validates that the "High" part is high enough.
bool calculateTrend(const std::vector<float>& data, float threshold, bool& outIsHighEnough) {
    if (data.size() < 4) return false;

    // Split into two halves
    size_t half = data.size() / 2;
    float sum1 = 0, sum2 = 0;
    float max1 = 0;

    for (size_t i = 0; i < half; ++i) {
        sum1 += data[i];
        if(data[i] > max1) max1 = data[i];
    }
    for (size_t i = half; i < data.size(); ++i) {
        sum2 += data[i];
    }

    float avg1 = sum1 / half;
    float avg2 = sum2 / (data.size() - half);

    // "High to Low" means first half is significantly higher than second half
    // User Requirement: "High part average must be higher than threshold"
    outIsHighEnough = (avg1 > threshold);
    
    // Trend check: Avg1 should be significantly larger than Avg2
    // e.g. Avg1 > Avg2 * 1.5 or Diff > X?
    return (avg1 > avg2 * 1.2f); // 20% drop at least
}

// Helper: Calculate Trend with Time Window (Check if peak was recent)
// Returns true if a peak occurred within the last 'window' frames and is now lower.
// This allows for lag between Momentum Trend and Pixel Trend.
bool calculateTrendRelaxed(const std::vector<float>& data, int window, float threshold, bool& outIsHighEnough) {
    if (data.size() < (size_t)window) return false;
    
    // Check if there was a peak in the last 'window' frames
    float max_val = -99999.0f;
    int max_idx = -1;
    
    // Look at the "recent past" part of data
    // Data is chronologically ordered? 
    // In detectFallMomentumTrend, we reverse them to be chronological.
    // So data.back() is current.
    
    // Find max in last 'window' frames
    int start_check = std::max(0, (int)data.size() - window);
    for(int i=start_check; i<(int)data.size(); ++i) {
        if(data[i] > max_val) {
            max_val = data[i];
            max_idx = i;
        }
    }
    
    outIsHighEnough = (max_val > threshold);
    if (!outIsHighEnough) return false;
    
    // Check if current is significantly lower than peak
    float current = data.back();
    // Adjusted sensitivity for FN 1696-1730
    return (current < max_val * 0.85f); // Relaxed: Current is < 85% of Peak (15% drop)
}

// Helper: Calculate Consistency
// Returns a score (lower is better/more consistent). 
// Using circular variance approximation or dot products.
float calculateConsistency(const std::vector<float>& dxs, const std::vector<float>& dys) {
    if (dxs.empty()) return 1.0f; // High variance if empty

    float sum_dx = 0, sum_dy = 0;
    float sum_mag = 0;

    for (size_t i = 0; i < dxs.size(); ++i) {
        sum_dx += dxs[i];
        sum_dy += dys[i];
        sum_mag += std::sqrt(dxs[i]*dxs[i] + dys[i]*dys[i]);
    }

    float res_mag = std::sqrt(sum_dx*sum_dx + sum_dy*sum_dy);
    
    // Consistency = 1.0 - (Resultant Magnitude / Sum of Magnitudes)
    // If all aligned, Res == Sum, Consistency = 0.
    if (sum_mag < 0.001f) return 1.0f; // No motion, inconsistent?
    
    return 1.0f - (res_mag / sum_mag);
}

// Global Safety: Check if large portion of screen is moving
bool isGlobalMotionExcessive(int changed_block_count, int total_blocks) {
    return (changed_block_count > total_blocks / 4);
}

// Helper: Check if point is exiting screen (Margin check)
bool isExitingScreen(float x, float y, int w, int h) {
    // 5% margin?
    int marginX = w * 0.05;
    int marginY = h * 0.05;
    bool x_edge = (x < marginX) || (x > w - marginX);
    bool y_edge = (y < marginY) || (y > h - marginY);
    return x_edge || y_edge;
}

void detectFallMomentumTrend(
    const std::vector<std::vector<MotionObject>>& history, // Changed to vector
    const std::deque<int>& pixel_history,
    const std::vector<MotionObject>& current_objects,
    int n_history, // For Consistency (e.g. 10)
    int m_trend,   // For Trend (e.g. 20)
    float strength_thresh,
    int w, int h,
    int total_blocks,
    int changed_blocks,
    const uint8_t* bed_mask,
    std::vector<int>& outTriggeredIds,
    std::string& outWarning,
    const std::map<int, int>& object_first_seen_frame,
    const std::map<int, bool>& object_is_new_entry,
    int frame_idx,
    int entry_suppress_frames = 30
) {
    int hist_size = history.size();
    if (hist_size < std::max(n_history, m_trend)) { 
        // DEBUG_PRINT("[TrendTrace] Early Exit: HistSize %d  Req %d\n", hist_size, std::max(n_history, m_trend));
        return; 
    }
    if (pixel_history.size() < (size_t)m_trend) {
        return;
    }

    for (const auto& curr_obj : current_objects) {
         // 0. Safety: Global Motion (Disabled - Risk to large objects/noise)
        /*
        if (isGlobalMotionExcessive(changed_blocks, total_blocks)) {
             continue;
        }
        */

        // 1. Gather History for this object
        std::vector<float> dxs, dys, mags;
        std::vector<float> recent_dxs, recent_dys; 
        
        bool found_history = true;
        int collected = 0;
        
        for (int i = hist_size - 1; i >= 0 && collected < m_trend; --i) {
            bool found = false;
            for (const auto& h_obj : history[i]) {
                if (h_obj.id == curr_obj.id) {
                    dxs.push_back(h_obj.avgDx);
                    dys.push_back(h_obj.avgDy);
                    mags.push_back(h_obj.strength);
                    
                    if (collected < n_history) {
                        recent_dxs.push_back(h_obj.avgDx);
                        recent_dys.push_back(h_obj.avgDy);
                    }
                    found = true;
                    break;
                }
            }
            if (!found) { found_history = false; break; }
            collected++;
        }
        
        if (!found_history || collected < m_trend) {
             if (curr_obj.blocks.size() > 10) DEBUG_PRINT("[TrendTrace] Incomplete History for ID %d. Collected: %d\n", curr_obj.id, collected);
             continue;
        }
        
        // Reverse to chronological order
        std::reverse(dxs.begin(), dxs.end());
        std::reverse(dys.begin(), dys.end());
        std::reverse(mags.begin(), mags.end());
        
        // Check Momentum Direction (Most recent / avg)
        float recent_avg_dx = 0, recent_avg_dy = 0;
        for(float v : recent_dxs) recent_avg_dx += v;
        for(float v : recent_dys) recent_avg_dy += v;
        if(!recent_dxs.empty()) {
            recent_avg_dx /= recent_dxs.size();
            recent_avg_dy /= recent_dys.size();
        }
        
        bool y_dominant = std::abs(recent_avg_dy) > std::abs(recent_avg_dx);
        bool potential_fall = false;
        std::string reason = "";
 
        // Prepare pixel history float vector once for reuse
        std::vector<float> pixel_history_float;
        for(int p : pixel_history) pixel_history_float.push_back((float)p); 

        // DEBUG PRINT
        /*
        if (curr_obj.blocks.size() > 10) {
             float avg_mag = 0; for(float m : mags) avg_mag += m; avg_mag /= mags.size();
             DEBUG_PRINT("[Trend] ID %d Size %zu Mag %.2f Dy %.2f Dx %.2f YDom %d\n", 
                    curr_obj.id, curr_obj.blocks.size(), avg_mag, recent_avg_dy, recent_avg_dx, y_dominant);
        }
        */ 

        bool mom_high_enough = false;
        
        // ADAPTIVE THRESHOLD: Top-Down perspective creates weaker optical flow.
        float effective_strength_thresh = strength_thresh;
        if (curr_obj.blocks.size() > 10) {
            effective_strength_thresh = 1.0f;
        }
        
        bool mom_trend_down = calculateTrendRelaxed(mags, m_trend, effective_strength_thresh, mom_high_enough);
        
        // 2. FN Fix for Low Velocity Fall / Slide / Slow Fall
        if (!mom_high_enough) {
             int dom_count = 0;
             float total_disp = 0;
             float current_dom_avg = y_dominant ? recent_avg_dy : recent_avg_dx;
             float dom_sign = (current_dom_avg > 0) ? 1.0f : -1.0f;
             const std::vector<float>& dom_vec = y_dominant ? recent_dys : recent_dxs;
             
             for(float d : dom_vec) {
                 if (d * dom_sign > 0.5f) { 
                     dom_count++;
                     total_disp += d;
                 }
             }
             
             if (dom_count >= (int)(dom_vec.size() * 0.8) && std::abs(total_disp) > 5.0f) {
                  bool pix_high_enough = false; 
                  bool pix_trend_down = calculateTrendRelaxed(pixel_history_float, m_trend * 2, 0, pix_high_enough); 
                  if (pix_trend_down) {
                      potential_fall = true;
                      reason = y_dominant ? "Slow-Vert+Pix" : "Slow-Horiz+Pix";
                  }
             }
        }
         
        if (mom_trend_down && mom_high_enough) {
            std::vector<float> pix_counts;
            size_t pix_start = (pixel_history.size() > (size_t)m_trend) ? pixel_history.size() - m_trend : 0;
            for(size_t i=pix_start; i < pixel_history.size(); ++i) {
                 pix_counts.push_back((float)pixel_history[i]);
            }
            bool pix_high_enough = false; 
            bool pix_trend_down = calculateTrendRelaxed(pix_counts, m_trend, 0, pix_high_enough); 
            
            if (pix_trend_down) {
                potential_fall = true;
                reason = "Vert+Trend(Relaxed)";
            }
        }
        
        if (potential_fall) {
            // Entry Filter: Suppress new edge-entry objects for ENTRY_SUPPRESS_FRAMES
            auto first_seen_it = object_first_seen_frame.find(curr_obj.id);
            auto is_entry_it = object_is_new_entry.find(curr_obj.id);
            
            bool suppress = false;
            if (first_seen_it != object_first_seen_frame.end() && 
                is_entry_it != object_is_new_entry.end()) {
                int age = frame_idx - first_seen_it->second;
                bool is_entry = is_entry_it->second;
                if (is_entry && age < entry_suppress_frames) {
                    suppress = true;
                    DEBUG_PRINT("[EntryFilter] Suppressed trigger for ID %d (age=%d, entry=%d)\n", 
                           curr_obj.id, age, is_entry);
                }
            }
            
            if (!suppress) {
                outTriggeredIds.push_back(curr_obj.id);
                outWarning += reason + "; ";
            }
        }
    }
}

StatusCode FallDetector::Detect(const Image& input_frame, bool& is_fall) 
{
    
    hermes_timing::Frame timing(pImpl->stage_timing,pImpl->absolute_frame_count,input_frame.timestamp);
    Image frame=input_frame;
    if(pImpl->safety.exclude && frame.data && frame.height>0 && frame.width>0) {
        int rows=pImpl->config.grid_rows>0?pImpl->config.grid_rows:16;
        pImpl->safety_input.assign(frame.data,frame.data+size_t(frame.width)*frame.height*frame.channels);
        std::fill_n(pImpl->safety_input.data(),size_t(frame.width)*(frame.height/rows)*frame.channels,0);
        frame.data=pImpl->safety_input.data();
    }
    pImpl->safety.ghosts.clear();
    int edge_threshold = 40;
    is_fall = false;
    pImpl->absolute_frame_count++; // Increment frame counter
    static long int pre_timestamp = 0;
    
    if (pImpl->config.only_save_raw) 
    {
        long int t_frame_diff =0;
        if (pre_timestamp ==0)
        {
            pre_timestamp = frame.timestamp/1000;
        }
        else
        {
            t_frame_diff = frame.timestamp/1000 - pre_timestamp;
            pre_timestamp = frame.timestamp/1000;
        }
        printf("t_frame_diff %llu\n.", t_frame_diff);
        char filename[256];
        snprintf(filename, sizeof(filename), "nfs/test1_raw/raw_frame_%06lld.raw", (long long)pImpl->absolute_frame_count);
        std::ofstream fout(filename, std::ios::binary);
        if (fout.is_open()) {
            fout.write((const char*)frame.data, frame.width * frame.height * frame.channels);
            fout.close();
            DEBUG_PRINT("[SDK] only_save_raw mode: Saved %s (TS: %llu)ms\n", filename, (unsigned long long)(frame.timestamp/1000));
        } else {
            DEBUG_PRINT("[SDK] only_save_raw mode: Failed to open %s\n", filename);
        }
        return StatusCode::OK;
    }
    long long detect_start_time = pImpl->get_now_us();
    DEBUG_PRINT("[Debug] FallDetector::Detect Start Frame %lld (SysTime: %lld us, FrameTS: %llu ms)\n", 
           pImpl->absolute_frame_count, pImpl->get_now_us(), (unsigned long long)frame.timestamp);
  
    // 0. Timestamp Validation
    if (pImpl->config.expected_frame_interval_ms > 0 && pImpl->last_timestamp > 0) {
        uint64_t diff = frame.timestamp - pImpl->last_timestamp;
        int error = std::abs((int)diff - pImpl->config.expected_frame_interval_ms);
        //std::cout<<"diff: "<<diff<<" expected: "<<pImpl->config.expected_frame_interval_ms<<" error: "<<error<<" tolerance: "<<pImpl->config.frame_interval_tolerance_ms<<std::endl;
        if (error > pImpl->config.frame_interval_tolerance_ms) 
        {
            DEBUG_PRINT("[FallDetector] Timestamp Discontinuity Error! Diff: %llu ms, Expected: %d ms, current: %llu, last: %llu\n", 
                   (unsigned long long)diff, pImpl->config.expected_frame_interval_ms, (unsigned long long)frame.timestamp, (unsigned long long)pImpl->last_timestamp);
            pImpl->last_timestamp = frame.timestamp; 
            //return StatusCode::ERROR_TIMESTAMP_DISCONTINUITY;
        }
    }
    pImpl->last_timestamp = frame.timestamp;
    
    // V18 Fix: Declare variables at function scope (V17 Logic that declared them is disabled)
    std::string warningMsg = "";
    std::vector<int> triggered_objects;


    int W = frame.width;
    int H = frame.height;
    int bSize = (pImpl->config.block_size > 0) ? pImpl->config.block_size : 16;
    
    timing.next(1);
    // --- 0. Face Detection Integration ---
    // Face variables declared in outer scope
    #if ENABLE_PERF_PROFILING
    long long t_face_start = pImpl->get_now_us();
    #endif

#ifdef HERMES_ENABLE_NPU_PERSON
    // Source geometry/time discontinuities invalidate cached and in-flight faces.
    if(pImpl->face_stream_started && (frame.timestamp<=pImpl->face_stream_stamp ||
       frame.timestamp-pImpl->face_stream_stamp>1000 || frame.width!=pImpl->face_stream_w || frame.height!=pImpl->face_stream_h)) {
        pImpl->faceDetector.ResetAsync();pImpl->last_has_face=false;pImpl->last_face_roi={};
    }
    pImpl->face_stream_started=true;pImpl->face_stream_stamp=frame.timestamp;
    pImpl->face_stream_w=frame.width;pImpl->face_stream_h=frame.height;
    FaceDetector::Result face_result;
    if(pImpl->faceDetector.TryGetResult(face_result) && face_result.success) {
        pImpl->last_has_face=!face_result.faces.empty();pImpl->face_source_stamp=face_result.timestamp;
        pImpl->last_face_roi={};
        if(pImpl->last_has_face){auto r=face_result.faces[0];
            r.x1=pImpl->face_crop_x+r.x1*pImpl->face_crop_w/128.f;
            r.x2=pImpl->face_crop_x+r.x2*pImpl->face_crop_w/128.f;
            r.y1=pImpl->face_crop_y+r.y1*pImpl->face_crop_h/128.f;
            r.y2=pImpl->face_crop_y+r.y2*pImpl->face_crop_h/128.f;
            pImpl->last_face_roi=r;
        }
    }
    const uint64_t face_max_age=2500;
    if(!pImpl->config.enable_face_detection || frame.timestamp<pImpl->face_source_stamp || frame.timestamp-pImpl->face_source_stamp>face_max_age){pImpl->last_has_face=false;pImpl->last_face_roi={};}
    bool face_prepared=false;int prepared_x=0,prepared_y=0,prepared_w=0,prepared_h=0;
#endif
    bool has_face = pImpl->last_has_face;
    FaceROI face_roi = pImpl->last_face_roi;

    bool should_run_face_detect = pImpl->config.enable_face_detection;
    //should_run_face_detect = false;
    if (should_run_face_detect && pImpl->config.face_detect_interval_frames > 1) {
        if (pImpl->frame_idx % pImpl->config.face_detect_interval_frames != 0) {
            should_run_face_detect = false;
        }
    }

#ifdef HERMES_ENABLE_NPU_PERSON
    if(!pImpl->config.enable_face_detection)pImpl->faceDetector.CancelDemand();
    else if(should_run_face_detect)pImpl->faceDetector.Demand(frame.timestamp);
    // A missed deadline remains eligible, but always uses the current frame.
    should_run_face_detect=pImpl->config.enable_face_detection&&pImpl->faceDetector.CanSubmit();
#endif

    // Retry Init if failed in Config
    if (should_run_face_detect && !pImpl->face_model_inited) {
         std::string path = pImpl->config.model_path.empty() ? "res/blaze_face_detect_nnp310_128x128.ty" : pImpl->config.model_path;
         StatusCode ret = pImpl->faceDetector.Init(path);
         if (ret == StatusCode::OK) {
              pImpl->face_model_inited = true;
         } 
         else 
         {
             if (ENABLE_DEBUG_PRINT) std::cout << "[FallDetector::Detect] FaceDetector not initialized (Retry Failed: " << (int)ret << ")" << std::endl;
         }
    }

    // Resize for Face Detection (Uses RGB frame)
    Image faceInput;
    {
    TimerGuard t_face(g_perf_timer, "1_2_FaceDetect");
    if (should_run_face_detect) {
#ifndef HERMES_ENABLE_NPU_PERSON
        has_face = false; // Synchronous build resets before detection.
#endif
        
        // 1. Check input frame data pointer
        if (!frame.data) {
            std::cout << "[FallDetector::Detect] Warning: Input frame data pointer is NULL. Skipping face detection." << std::endl;
            should_run_face_detect = false;
        }
        
        // 2. Check input frame channels
        if (should_run_face_detect && frame.channels != 1 && frame.channels != 3) {
            std::cout << "[FallDetector::Detect] Warning: Unsupported frame channels: " << frame.channels << ". Skipping face detection." << std::endl;
            should_run_face_detect = false;
        }
    }

    if (should_run_face_detect) {
        // [CROP LOWER HALF OF BED REGION INTO A SQUARE]
        int bed_min_x = frame.width - 1, bed_max_x = 0;
        int bed_min_y = frame.height - 1, bed_max_y = 0;
        if (!pImpl->bed_region.empty()) {
            for (auto const& p : pImpl->bed_region) {
                int px = p.first;
                int py = p.second;
                
                // 3. Boundary check for bed region points
                if (px < 0 || px >= (int)frame.width || py < 0 || py >= (int)frame.height) {
                    std::cout << "[FallDetector::Detect] Warning: Bed region point (" << px << ", " << py 
                              << ") is out of image bounds (" << frame.width << "x" << frame.height << "). Clamping." << std::endl;
                    px = std::max(0, std::min((int)frame.width - 1, px));
                    py = std::max(0, std::min((int)frame.height - 1, py));
                }
                
                if (px < bed_min_x) bed_min_x = px;
                if (px > bed_max_x) bed_max_x = px;
                if (py < bed_min_y) bed_min_y = py;
                if (py > bed_max_y) bed_max_y = py;
            }
        } else {
            bed_min_x = 0; bed_max_x = frame.width - 1;
            bed_min_y = 0; bed_max_y = frame.height - 1;
        }

        // Lower half of bed region
        int mid_y = (bed_min_y + bed_max_y) / 2;
        int bw = bed_max_x - bed_min_x;
        int bh = bed_max_y - mid_y;

        // Make it a square
        int s = std::max(bw, bh);
        
        // 4. Boundary check for calculated crop size s
        int max_dim = std::max((int)frame.width, (int)frame.height);
        if (s > max_dim) {
            std::cout << "[FallDetector::Detect] Warning: Calculated crop size s = " << s 
                      << " is larger than image max dimension " << max_dim << ". Clamping." << std::endl;
            s = max_dim;
        }
        if (s <= 0) s = 128; // Fallback
        
        // --- VMM ALIGNMENT FIX ---
        // Hardware Image Resizer (TY_CV) requires width/stride to be 16-byte aligned.
        // If 's' is an odd number, the driver may calculate false strides,
        // read past the allocated mmz buffer, and cause Kernel NULL Pointer Dereference.
        if (s % 16 != 0) {
            s += (16 - (s % 16));
        }
        
        int cx = bed_min_x + bw / 2;
        int cy = mid_y + bh / 2;
        
        int crop_min_x = cx - s / 2;
        int crop_min_y = cy - s / 2;
/* 
        std::vector<unsigned char> crop_buf(s * s * frame.channels, 0); // zero padded outside
        int x_start_crop = std::max(0, -crop_min_x);
        int x_end_crop = std::min(s, (int)frame.width - crop_min_x);
        for (int y = 0; y < s; ++y) {
            int src_y = crop_min_y + y;
            if (src_y >= 0 && src_y < (int)frame.height) {
                unsigned char* dst_row = crop_buf.data() + y * s * frame.channels;
                const unsigned char* src_row = frame.data + src_y * frame.width * frame.channels;
                
                
                if (x_end_crop > x_start_crop) {
                    memcpy(dst_row + x_start_crop * frame.channels, 
                           src_row + (crop_min_x + x_start_crop) * frame.channels, 
                           (x_end_crop - x_start_crop) * frame.channels);
                }
            }
        }
*/
        Image cropInput;
        cropInput.width = frame.width;
        cropInput.height = frame.height;
        cropInput.channels = frame.channels;
        cropInput.data = frame.data;//crop_buf.data();
        cropInput.timestamp = frame.timestamp;

        int crop_x = std::max(0, crop_min_x);
        int crop_y = std::max(0, crop_min_y);
        
        // --- UPPER BOUND PROTECTION ---
        if (crop_x >= (int)frame.width) {
           // std::cout << "[FallDetector::Detect] Warning: crop_x (" << crop_x 
            //          << ") exceeds frame width (" << frame.width << "). Clamping to 0." << std::endl;
            crop_x = 0;
        }
        if (crop_y >= (int)frame.height) {
            //std::cout << "[FallDetector::Detect] Warning: crop_y (" << crop_y 
            //          << ") exceeds frame height (" << frame.height << "). Clamping to 0." << std::endl;
            crop_y = 0;
        }

        // --- 16-BYTE ALIGNMENT FOR HARDWARE ACCELERATOR ---
        crop_x = (crop_x / 16) * 16;
        crop_y = (crop_y / 16) * 16;

        int crop_w = s;
        int crop_h = s;
        if (crop_x + crop_w > (int)frame.width) {
            int old_w = crop_w;
            crop_w = (int)frame.width - crop_x;
            crop_w = (crop_w / 16) * 16;
            //std::cout << "[FallDetector::Detect] Warning: Crop width out of bounds! Adjusted from " << old_w 
            //          << " to aligned width " << crop_w << " (crop_x: " << crop_x << ", frame_w: " << frame.width << ")" << std::endl;
        }
        if (crop_y + crop_h > (int)frame.height) {
            int old_h = crop_h;
            crop_h = (int)frame.height - crop_y;
            crop_h = (crop_h / 16) * 16;
            //std::cout << "[FallDetector::Detect] Warning: Crop height out of bounds! Adjusted from " << old_h 
            //          << " to aligned height " << crop_h << " (crop_y: " << crop_y << ", frame_h: " << frame.height << ")" << std::endl;
        }

        // Fallback protection if calculation drops to zero
        if (crop_w <= 0 || crop_h <= 0) {
            //std::cout << "[FallDetector::Detect] Warning: Invalid aligned crop size (crop_w: " << crop_w 
            //          << ", crop_h: " << crop_h << "). Triggering fallback protect." << std::endl;
            crop_w = 128;
            crop_h = 128;
            crop_x = 0;
            crop_y = 0;
        }

        

        // Note: FaceDetector::Resize internally applies a vertical flip (vflip=true) as requested.
        //std::cout<<"[FallDetector::Detect] FaceDetector::Resize GO"<<std::endl;
        if (pImpl->faceDetector.Resize(cropInput, faceInput, crop_x, crop_y, crop_w, crop_h)) 
        {
#ifdef HERMES_ENABLE_NPU_PERSON
             face_prepared=true;prepared_x=crop_x;prepared_y=crop_y;prepared_w=crop_w;prepared_h=crop_h;
#else
             std::vector<FaceROI> faces;
             //std::cout<<"[FallDetector::Detect] FaceDetector::Detect GO"<<std::endl;
             int ret = pImpl->faceDetector.Detect(faceInput, faces);//disable for debug
             //int ret = -1;
             //std::cout<<"[FallDetector::Detect] FaceDetector::Detect End"<<std::endl;
             if (ret == 0 && !faces.empty()) {
                 has_face = true;
                 
                 // Map the detected ROI back to the original full frame coordinates.
                 // FaceDetector::Detect returns coordinates relative to cropInput scaled to 128x128.
                 FaceROI roi_128 = faces[0];
                 float scale_x = (float)crop_w / 128.0f;
                 float scale_y = (float)crop_h / 128.0f;
                 
                 face_roi.x1 = crop_x + roi_128.x1 * scale_x;
                 face_roi.y1 = crop_y + roi_128.y1 * scale_y;
                 face_roi.x2 = crop_x + roi_128.x2 * scale_x;
                 face_roi.y2 = crop_y + roi_128.y2 * scale_y;
                 face_roi.score = roi_128.score;
                 //std::cout<<"[FallDetector::Detect] FaceDetector::Detect Get Face"<<face_roi.x1<<", "<<face_roi.y1<<", "<<face_roi.x2<<", "<<face_roi.y2<<", "<<face_roi.score<<std::endl;
             }
#endif
            //std::cout<<" Resize success"<<std::endl;
        } 
        else 
        {
             //std::cout << "[FallDetector] Resize failed!" << std::endl;
        }
        
        pImpl->last_has_face = has_face;
        pImpl->last_face_roi = face_roi;
        
    }
    }

#ifdef HERMES_ENABLE_NPU_PERSON
    if(should_run_face_detect&&!face_prepared)pImpl->faceDetector.CancelDemand();
#endif
    timing.next(2);
    // End Face logic
    
    #if ENABLE_PERF_PROFILING
    long long t_face_end = pImpl->get_now_us();
    pImpl->prof.face_detect_time += (t_face_end - t_face_start);
    #endif



//0616開始刪除線



#if ENABLE_DEBUG_FRAME_SAVE
    auto save_debug_jpg = [&](const char* event_name, const MotionObject& obj) 
    {
        DEBUG_PRINT("[Debug] Start Saving event %s frame jpg %lld\n", event_name, (long long)pImpl->absolute_frame_count);
        int channels = frame.channels;
        if (channels != 3 && channels != 1) return; // Support RGB and Grayscale
        
        std::vector<uint8_t> out_img(W * H * channels);
        memcpy(out_img.data(), frame.data, W * H * channels);
        
        int min_x = W, min_y = H, max_x = 0, max_y = 0;
        for (int b : obj.blocks) {
            int bx = b % pImpl->config.grid_cols;
            int by = b / pImpl->config.grid_cols;
            int px = bx * bSize;
            int py = by * bSize;
            if (px < min_x) min_x = px;
            if (py < min_y) min_y = py;
            if (px + bSize > max_x) max_x = px + bSize;
            if (py + bSize > max_y) max_y = py + bSize;
        }
        
        // if (min_x <= max_x && min_y <= max_y) {
        //     // Draw Red Box [min_x, min_y, max_x, max_y] with thickness 3
        //     for (int y = min_y; y <= max_y; ++y) {
        //         for (int x = min_x; x <= max_x; ++x) {
        //             if (y < min_y+3 || y > max_y-3 || x < min_x+3 || x > max_x-3) {
        //                 if (x >= 0 && x < W && y >= 0 && y < H) {
        //                     int idx = (y * W + x) * 3;
        //                     out_img[idx] = 255;   // R
        //                     out_img[idx+1] = 0;   // G
        //                     out_img[idx+2] = 0;   // B
        //                 }
        //             }
        //         }
        //     }
        // }
        
        char filename[256];
        snprintf(filename, sizeof(filename), "nfs/test1/fall_debug_ID%d_F%lld_%s.jpg", obj.id, pImpl->absolute_frame_count, event_name);
        if(hermes_io::enabled()) stbi_write_jpg(filename, W, H, channels, out_img.data(), 70);
        DEBUG_PRINT("[Debug] Saved event JPG: %s\n", filename);
    };
#endif

    // Ensure safe grid dimensions
    if (pImpl->config.grid_cols <= 0) pImpl->config.grid_cols = (W + bSize - 1) / bSize;
    if (pImpl->config.grid_rows <= 0) pImpl->config.grid_rows = (H + bSize - 1) / bSize;
    

    
    // Resize mask check
    if (pImpl->hasBedMask && (pImpl->bedMask.width() != W || pImpl->bedMask.height() != H)) {
         pImpl->bedMask = createBedRegionMask(W, H, pImpl->bed_region);
    }
  
    TimerGuard t_total(g_perf_timer, "00_Total_Detect");

    // 1. Motion Estimation
    #if ENABLE_PERF_PROFILING
    long long t0 = pImpl->get_now_us();
    #endif

    // Needs Gray Image (1 channel) for correct stride/SAD in OptimizedBlockMotionEstimator.
    // perf(B2): reuse a member buffer instead of allocating a fresh W*H image each frame.
    // Re-created only if the frame geometry changes; filled completely below, so identical.
    if (pImpl->wrapper_buf.width() != W || pImpl->wrapper_buf.height() != H ||
        pImpl->wrapper_buf.getChannels() != 1) {
        pImpl->wrapper_buf = ::Image(W, H, 1);
    }
    ::Image& wrapper = pImpl->wrapper_buf;
    
    {
    TimerGuard t_img(g_perf_timer, "0_ImageConv");
    if (frame.channels == 3) {
        // Simple RGB -> Gray Conversion
        const uint8_t* src = frame.data;
        uint8_t* dst = wrapper.getData();
        int size = W * H;
        for (int i = 0; i < size; ++i) {
            // Y = 0.299R + 0.587G + 0.114B
            // Fast approximation: (R + 2G + B) / 4 or just G
            int r = src[i*3];
            int g = src[i*3+1];
            int b = src[i*3+2];
            dst[i] = (uint8_t)((r*77 + g*150 + b*29) >> 8); // integer approx for standard weights
        }
    } else if (frame.channels == 1) {
        memcpy(wrapper.getData(), frame.data, W * H);
        //static int debug_frame_count = 0;
        //char debug_filename[256];
        //snprintf(debug_filename, sizeof(debug_filename), "test%05d.bmp", debug_frame_count++);
        //save_debug_gray_bmp(debug_filename, frame.data,  800,450);
    }
    } // End ImageConv Timer

    // 4. Background Update Logic (MOVED TO END OF FUNCTION)
    // The selective update logic requires the detected objects, so we perform this
    // AFTER object detection and tracking.
    // See end of function.

    timing.next(3);
    // --- raw_frame_history Management ---
    //pImpl->raw_frame_history.push_back(wrapper.clone());
    //int max_history = pImpl->config.opt_flow_frame_distance + 1;
    //if ((int)pImpl->raw_frame_history.size() > max_history) {
    //    pImpl->raw_frame_history.pop_front();
    //}
    
#ifdef HERMES_ENABLE_PERSON
    if(pImpl->person_bg.enabled()) {
        if(pImpl->backgroundFrame.width()!=W || pImpl->backgroundFrame.height()!=H)
            pImpl->backgroundFrame=wrapper.clone();
        pImpl->person_bg.MaskUnknown(pImpl->backgroundFrame.getData(),wrapper.getData(),W,H);
    }
#endif
    timing.next(4);
    // Generate and Save BG Mask
    int global_fg_count = 0;
    if (pImpl->backgroundFrame.width() > 0) 
    {
        // TimerGuard t_mask(g_perf_timer, "1_1_BGMask_And_FindObj");
        // Create Binary Mask
        int w = wrapper.width();
        int h = wrapper.height();
        
        // perf(B1): reuse a member buffer instead of allocating w*h bytes each frame.
        // Every pixel is written by the BG-diff pass below, so no need to zero on reuse.
        std::vector<unsigned char>& maskData = pImpl->mask_buf;
        if (maskData.size() != (size_t)(w * h)) maskData.resize(w * h);
        const uint8_t* curr = wrapper.getData();
        const uint8_t* bg = pImpl->backgroundFrame.getData();
        int diff_thr = pImpl->config.bg_diff_threshold;
        
        const unsigned char* bed_data = (pImpl->hasBedMask) ? pImpl->bedMask.getData() : nullptr;
        int bed_w = (pImpl->hasBedMask) ? pImpl->bedMask.width() : 0;
        int bed_h = (pImpl->hasBedMask) ? pImpl->bedMask.height() : 0;

        const int total_pixels = w * h;
        const int excluded_pixels=pImpl->safety.exclude?w*(h/pImpl->config.grid_rows):0;
        if(excluded_pixels)std::fill_n(maskData.data(),excluded_pixels,0);
        uint8_t*       dst = maskData.data();
        const uint8_t* psrc = curr;
        const uint8_t* pbg  = bg;

        {
            TimerGuard t_mask_gen(g_perf_timer, "1_1a_BGMaskGen");
            hermes_timing::Scope stage_scope(timing,18);
            // NEON-accelerated BG diff → mask generation
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            const uint8x16_t vthr = vdupq_n_u8((uint8_t)diff_thr);
            uint32x4_t vacc = vdupq_n_u32(0); // Accumulate FG count
            int i = excluded_pixels;
            for (; i <= total_pixels - 16; i += 16) {
                uint8x16_t va   = vld1q_u8(psrc + i);
                uint8x16_t vb   = vld1q_u8(pbg  + i);
                uint8x16_t vdif = vabdq_u8(va, vb);          // |curr - bg| per pixel
                uint8x16_t vmsk = vcgtq_u8(vdif, vthr);      // 0xFF if diff > thr, else 0
                vst1q_u8(dst + i, vmsk);                      // store mask
                uint8x16_t vbits = vcntq_u8(vmsk);
                uint16x8_t vsum16 = vpaddlq_u8(vbits);
                uint32x4_t vsum32 = vpaddlq_u16(vsum16);
                vacc = vaddq_u32(vacc, vsum32);
            }
            uint64x2_t vacc64 = vpaddlq_u32(vacc);
            global_fg_count += (int)((vgetq_lane_u64(vacc64, 0) + vgetq_lane_u64(vacc64, 1)) / 8);
            for (; i < total_pixels; ++i) {
                int diff = std::abs((int)psrc[i] - (int)pbg[i]);
                dst[i] = (diff > diff_thr) ? 0xFF : 0;
                if (dst[i]) global_fg_count++;
            }
            // printf("USE NEON for 1_1_BGMask_And_FindObj\n");
#else
            for (int y = excluded_pixels/w; y < h; ++y) {
                int row_offset = y * w;
                for (int x = 0; x < w; ++x) {
                    int i = row_offset + x;
                    int diff = std::abs((int)psrc[i] - (int)pbg[i]);
                    if (diff > diff_thr) {
                        dst[i] = 0xFF;
                        global_fg_count++;
                    } else {
                        dst[i] = 0;
                    }
                }
            }
#endif
        }


        if(pImpl->safety.exclude)std::fill_n(maskData.data(),size_t(w)*(h/pImpl->config.grid_rows),0);
#ifdef HERMES_ENABLE_PERSON
        pImpl->fg_replay.Write(pImpl->frame_idx,frame.timestamp,bg,maskData.data(),w,h);
#endif
        {
            TimerGuard t_find_obj(g_perf_timer, "1_1b_FindObjects");
            hermes_timing::Scope stage_scope(timing,19);
            // Identify and store full-frame foreground objects
            pImpl->full_frame_objects = find_objects_optimized(maskData.data(), w, h, 20, pImpl->config.foreground_merge_radius); 
        }
        {
            TimerGuard t_sort_obj(g_perf_timer, "1_1b_SortObjects");
            hermes_timing::Scope stage_scope(timing,20);
            //先保留
            // if (pImpl->full_frame_objects.size() > 5) {
            //     std::sort(pImpl->full_frame_objects.begin(), pImpl->full_frame_objects.end(),
            //               [](const ::VisionSDK::ObjectFeatures& a, const ::VisionSDK::ObjectFeatures& b) {
            //                   return a.area > b.area;
            //               });
            //     pImpl->full_frame_objects.resize(5);
            // }
            // Sort by pixel count (points) and keep top 10
            if (pImpl->full_frame_objects.size() > 10) {
                std::sort(pImpl->full_frame_objects.begin(), pImpl->full_frame_objects.end(),
                          [](const ::VisionSDK::ObjectFeatures& a, const ::VisionSDK::ObjectFeatures& b) {
                              return a.pixels.size() > b.pixels.size();
                          });
                pImpl->full_frame_objects.resize(10);
            }
            
            // NEW DEBUG LOG: List all candidate objects
            for (size_t i = 0; i < pImpl->full_frame_objects.size(); ++i) {
                const auto& obj = pImpl->full_frame_objects[i];
                DEBUG_PRINT("[FG-Cand] F:%d #%zu ID:%d pixels:%zu Center:(%.1f,%.1f), Area:%zu\n", 
                       pImpl->frame_idx, i, obj.id, obj.pixels.size(), obj.cx, obj.cy, obj.area);
            }
        }

#if ENABLE_DEBUG_FRAME_SAVE
        if (pImpl->absolute_frame_count % ggap == 0) 
        {
            pImpl->lastMaskData.assign(w * h, 0); // Start with clean black mask
            pImpl->lastMaskW = w;
            pImpl->lastMaskH = h;
            // Only copy pixels from substantial objects (> 30 pixels)
            for (const auto& f_obj : pImpl->full_frame_objects) {
                if (f_obj.area > 30) {
                    for (int p_idx : f_obj.pixels) {
                        if (p_idx >= 0 && (size_t)p_idx < pImpl->lastMaskData.size()) {
                            pImpl->lastMaskData[p_idx] = 255;
                        }
                    }
                }
            }
        } else {
            pImpl->lastMaskData.clear();
        }
#endif
        
        if (pImpl->config.enable_save_bg_mask) {
             // (Logic for saving here if needed)
        }
    }
            
    #if ENABLE_PERF_PROFILING
    long long t1 = pImpl->get_now_us(); // Wrapper Init (Part of Motion Est prep)
    #endif

    
    

    
    #if ENABLE_PERF_PROFILING
    long long t_me_start = 0;
    long long t_logic_start = 0;
    #endif

    // v2.1.1: fall / bed-exit are switched separately. The shared pipeline runs if
    // either is on; a disabled one is only masked at the output (after safety.filter
    // and in the callback / IsObjectBedExit), so the enabled one sees exactly the same
    // internal state as when both are on. Both off == old master switch off.
    const bool fall_enabled = pImpl->config.enable_fall_and_bed_exit && pImpl->config.enable_fall_detection;
    const bool bed_exit_enabled = pImpl->config.enable_fall_and_bed_exit && pImpl->config.enable_bed_exit_detection;

    if (fall_enabled || bed_exit_enabled) {
    #if ENABLE_PERF_PROFILING
    t_me_start = pImpl->get_now_us();
    #endif

    // Run    // 2. Motion Estimation Execute
    // DEBUG_PRINT("[Debug] Estimator->blockBasedMotionEstimation Start\n");
    {
        timing.next(5);
    TimerGuard t_me(g_perf_timer, "2_MotionEstimation");
        pImpl->estimator->blockBasedMotionEstimation(wrapper, 
                                                   pImpl->motion_vectors, 
                                                   pImpl->positions, 
                                                   pImpl->changed_mask, 
                                                   pImpl->active_blocks, 
                                                   pImpl->active_indices,
                                                   pImpl->config.block_dilation_threshold);
    }
    
    // NEW: Bed Region Foreground Masking (User Request)
    // "找完前景點時, 在床的區域內的點, 直接當背景點"
    // if (pImpl->hasBedMask) 
    // {
    //     int cols = pImpl->config.grid_cols;
    //     int rows = pImpl->config.grid_rows;
    //     int bw = frame.width / cols;
    //     int bh = frame.height / rows;
    //     const unsigned char* bed_data = pImpl->bedMask.getData();
    //     int bed_w = pImpl->bedMask.width();
    //     int bed_h = pImpl->bedMask.height();

    //     for (size_t i = 0; i < pImpl->changed_mask.size(); ++i) {
    //         if (pImpl->changed_mask[i]) {
    //             int r = i / cols;
    //             int c = i % cols;
    //             int cx = c * bw + bw / 2;
    //             int cy = r * bh + bh / 2;
                
    //             // Check if center is in bed mask (0 = Inside)
    //             if (cx >= 0 && cx < bed_w && cy >= 0 && cy < bed_h) {
    //                 if (bed_data[cy * bed_w + cx] == 0) {
    //                     // Force to background
    //                     pImpl->changed_mask[i] = false;
                        
    //                     // Safety Check: active_blocks might not be same size
    //                     if (i < pImpl->active_blocks.size()) {
    //                         pImpl->active_blocks[i] = ::Image(); // Clear block image data
    //                     }
    //                 }
    //             }
    //         }
    //     }
    // }

    // Count total changed (motion) blocks
    int total_changed_blocks = 0;
    for (bool b : pImpl->changed_mask) if (b) total_changed_blocks++;

#if ENABLE_DEBUG_FRAME_SAVE
    if (pImpl->absolute_frame_count % ggap == 0) 
    {
        DEBUG_PRINT("[Debug] Start Saving frame jpg %lld\n", (long long)pImpl->absolute_frame_count);
        char filename[256];
        //mkdir("debug_frames", 0777);
        snprintf(filename, sizeof(filename), "nfs/test1/frame_%06lld.jpg", (long long)pImpl->absolute_frame_count);
        
        if (frame.channels == 3) {
            int size = W * H;
            std::vector<uint8_t> rgb_buffer(size * 3);
            const uint8_t* src = frame.data;
            uint8_t* dst = rgb_buffer.data();
            for (int i = 0; i < size; ++i) {
                dst[i*3] = src[i*3+2];     // R
                dst[i*3+1] = src[i*3+1];   // G
                dst[i*3+2] = src[i*3];     // B
            }
            
            // Draw motion blocks
            for (size_t i = 0; i < pImpl->changed_mask.size(); ++i) {
                if (pImpl->changed_mask[i] && i < pImpl->positions.size()) {
                    const auto& pos = pImpl->positions[i];
                    drawRectRGB(dst, W, H, pos.x_start, pos.y_start, pos.x_end - 1, pos.y_end - 1, 0, 255, 0); // Green
                }
            }
            
            if(hermes_io::enabled()) stbi_write_jpg(filename, W, H, 3, dst,90);
        } else if (frame.channels == 1) {
            // std::vector<uint8_t> gray_buffer(W * H);
            // memcpy(gray_buffer.data(), frame.data, W * H);
            
            // // Draw motion blocks (White)
            // for (size_t i = 0; i < pImpl->changed_mask.size(); ++i) {
            //     if (pImpl->changed_mask[i] && i < pImpl->positions.size()) {
            //         const auto& pos = pImpl->positions[i];
            //         drawRectGray(gray_buffer.data(), W, H, pos.x_start, pos.y_start, pos.x_end - 1, pos.y_end - 1, 255);
            //     }
            // }
            
            // stbi_write_jpg(filename, W, H, 1, gray_buffer.data(), 70);
        }
        DEBUG_PRINT("[Debug] End Saving frame jpg %lld\n", (long long)pImpl->absolute_frame_count);
    }
#endif

    #if ENABLE_PERF_PROFILING
    long long t_me_end = pImpl->get_now_us();
    pImpl->prof.motion_est_time += (t_me_end - t_me_start) + (t1 - t0); // Include conversion time
    #endif
    
    #if ENABLE_PERF_PROFILING
    long long t_logic_start = pImpl->get_now_us();
    #endif

    timing.next(6);
    { // Tracking sub-stages are included in the main tracking timer.
    hermes_timing::Frame track_timing(pImpl->tracking_timing,pImpl->absolute_frame_count-1,frame.timestamp);
    if(track_timing.active()) {
        hermes_timing::Scope measure(track_timing,13);
        track_timing.count(0,pImpl->identity_a.enabled());
        track_timing.count(1,pImpl->active_blocks.size());
        track_timing.count(2,pImpl->full_frame_objects.size());
        uint64_t pixels=0,largest=0;
        for(const auto& fg:pImpl->full_frame_objects){pixels+=fg.pixels.size();largest=std::max(largest,uint64_t(fg.pixels.size()));}
        track_timing.count(3,pixels);track_timing.count(4,largest);
    }

    // 2. Extract Objects
    // Only the legacy tracker reads this deep copy.
    if (!pImpl->identity_a.enabled()) pImpl->previous_objects = pImpl->current_objects;
    
    {
        TimerGuard t_track(g_perf_timer, "3_TrackingAndExtraction");
        track_timing.next(1);
        pImpl->current_objects = extractMotionObjects(pImpl->motion_vectors, 
                                                      pImpl->changed_mask,
                                                      pImpl->config.grid_rows, 
                                                      pImpl->config.grid_cols, 
                                                      pImpl->config.object_extraction_threshold, 
                                                      pImpl->config.object_merge_radius,
                                                      pImpl->config.momentum_calc_type);

        track_timing.count(5,pImpl->current_objects.size());
        track_timing.next(2);
        // 方案1: fuse same-frame overlapping detections before tracking (ini-gated).
        if (pImpl->config.merge_overlapping_enable) {
            size_t before = pImpl->current_objects.size();
            mergeOverlappingObjects(pImpl->current_objects, pImpl->config.grid_cols,
                                    pImpl->config.grid_rows, pImpl->config.merge_overlapping_iou,
                                    pImpl->config.momentum_calc_type);
            if (pImpl->current_objects.size() != before) {
                DEBUG_PRINT("[MergeOverlap] frame %d: %zu -> %zu detections (IoU>=%.2f)\n",
                       pImpl->frame_idx, before, pImpl->current_objects.size(),
                       pImpl->config.merge_overlapping_iou);
            }
        }

        std::vector<int> expired_ids;
        // TRACKING
        if (pImpl->identity_a.enabled()) {
            auto& a = pImpl->identity_a;
            track_timing.next(3);
            a.begin(frame.timestamp, W, H, pImpl->config.grid_cols, pImpl->config.grid_rows);
            if(track_timing.active()) {
                hermes_timing::Scope measure(track_timing,13);
                const uint64_t nt=a.tracks.size(),nd=pImpl->current_objects.size();
                track_timing.count(6,nd);track_timing.count(7,nt);
                uint64_t pixels=0,largest=0,mature=0;
                for(const auto& kv:a.tracks){pixels+=kv.second.footprint.size();largest=std::max(largest,uint64_t(kv.second.footprint.size()));mature+=kv.second.mature;}
                track_timing.count(8,mature);track_timing.count(9,pixels);track_timing.count(10,largest);
                track_timing.count(11,nt*nd);track_timing.count(12,nt*(nd+nt));
            }
            track_timing.next(4);
            a.associate(pImpl->current_objects, pImpl->full_frame_objects, pImpl->motion_vectors, pImpl->changed_mask, pImpl->global_id_counter, pImpl->absolute_frame_count-1);
            track_timing.next(5);
            a.reconstruct(pImpl->current_objects, pImpl->full_frame_objects, pImpl->absolute_frame_count-1);
            track_timing.next(6);
            pImpl->full_frame_objects = a.assisted;
            expired_ids = a.expired;
            if(track_timing.active()) {
                hermes_timing::Scope measure(track_timing,13);
                track_timing.count(13,a.tracks.size());track_timing.count(15,a.assisted.size());
                uint64_t pixels=0;for(const auto& fg:a.assisted)pixels+=fg.pixels.size();track_timing.count(16,pixels);
            }
            track_timing.next(7);
            for (const auto& obj : pImpl->current_objects) {
                pImpl->object_first_seen_frame.emplace(obj.id, pImpl->frame_idx);
                bool edge = false;
                for(int b : obj.blocks) edge |= b / pImpl->config.grid_cols == 0 || b / pImpl->config.grid_cols >= pImpl->config.grid_rows-1 || b % pImpl->config.grid_cols == 0 || b % pImpl->config.grid_cols == pImpl->config.grid_cols-1;
                pImpl->object_is_new_entry.emplace(obj.id, edge);
            }
        } else {
            track_timing.next(14);
            TrackObjects(pImpl->current_objects,
                     pImpl->previous_objects, 
                     pImpl->config, 
                     pImpl->kalmanFilters, 
                     pImpl->track_ttl, 
                     pImpl->global_id_counter,
                     pImpl->object_first_seen_frame, 
                     pImpl->object_is_new_entry, 
                     pImpl->persistent_object_blocks, 
                     (int)pImpl->frame_idx,
                     expired_ids,
                     pImpl->observation_states);
        }
        track_timing.count(17,expired_ids.size());
        track_timing.next(8);
                     
        // GARBAGE COLLECTION: Prevent Memory Leaks / Edge Device OOM
        for (int id : expired_ids) 
        {
            // NEW: Warn if object disappeared during Case 5 Observation/Wait
            if (pImpl->observation_states.count(id)) {
                auto& state = pImpl->observation_states[id];
                if (state.is_active || state.waiting_for_deceleration) {
                    DEBUG_PRINT("[Case5-WARN] ID:%d DISAPPEARED during %s phase (Wait:%d, Obs:%d). Tracker TTL expired.\n", 
                           id, (state.is_active ? "Observation" : "Wait"), state.frames_waiting, state.frames_observed);
                }
            }

            pImpl->object_first_seen_frame.erase(id);
            pImpl->object_is_new_entry.erase(id);
            // Local maps are effectively cleared every frame.
            // Only erase global struct maps here:
            pImpl->object_bed_exit_status.erase(id);
            pImpl->object_bed_stats_history.erase(id);
            pImpl->object_accumulated_descent.erase(id);
            pImpl->observation_states.erase(id);
            pImpl->persistent_object_blocks.erase(id); // NEW: Complete cleanup
            
            // Clean up any pending falls associated with this dead object
            auto pf_it = std::remove_if(pImpl->pending_falls.begin(), pImpl->pending_falls.end(), 
                                        [id](const auto& pf){ return pf.object_id == id; });
            pImpl->pending_falls.erase(pf_it, pImpl->pending_falls.end());
        }
    }

    // ---------------------------------------------------------------
    track_timing.next(9);
    // STALE OBJECT CLEANUP
    // Update last-active timestamp for objects with real motion this frame.
    // Then purge any ID that hasn't moved for > STALE_THRESHOLD frames.
    // This prevents persistent_object_blocks (and all per-ID maps) from
    // growing indefinitely over long runs.
    // ---------------------------------------------------------------
    {
        static constexpr long long STALE_THRESHOLD = 300LL;

        // Step A: record last active frame for motion objects
        for (const auto& obj : pImpl->current_objects) {
            if (obj.strength > 0.0f) {
                pImpl->object_last_active_frame[obj.id] = pImpl->absolute_frame_count;
            }
        }

        // Step B: collect stale IDs (initialise last_active if never set)
        std::vector<int> stale_ids;
        for (auto const& kv : pImpl->persistent_object_blocks) {
            int id = kv.first;
            auto it = pImpl->object_last_active_frame.find(id);
            long long last_active = (it != pImpl->object_last_active_frame.end())
                                        ? it->second
                                        : 0LL;
            if ((pImpl->absolute_frame_count - last_active) > STALE_THRESHOLD) {
                stale_ids.push_back(id);
            }
        }

        track_timing.count(18,stale_ids.size());
        // Step C: purge stale IDs from ALL per-ID maps
        for (int id : stale_ids) {
            // NEW: Warn if object was in Case 5 state when purged
            if (pImpl->observation_states.count(id)) {
                auto& state = pImpl->observation_states[id];
                if (state.is_active || state.waiting_for_deceleration) {
                     DEBUG_PRINT("[Case5-STALE] ID:%d Removed due to inactivity/staleness (Wait:%d, Obs:%d)\n", 
                            id, state.frames_waiting, state.frames_observed);
                }
            }

            DEBUG_PRINT("[STALE-GC] frame=%lld  Removing stale ID %d (last_active=%lld)\n",
                   pImpl->absolute_frame_count,
                   id,
                   pImpl->object_last_active_frame.count(id)
                       ? pImpl->object_last_active_frame[id] : 0LL);
            pImpl->persistent_object_blocks.erase(id);
            pImpl->kalmanFilters.erase(id);
            pImpl->track_ttl.erase(id);
            pImpl->object_last_active_frame.erase(id);
            pImpl->object_first_seen_frame.erase(id);
            pImpl->object_is_new_entry.erase(id);
            pImpl->object_bed_exit_status.erase(id);
            pImpl->object_bed_stats_history.erase(id);
            pImpl->object_accumulated_descent.erase(id);
            pImpl->observation_states.erase(id);
            
            // NEW: Clean up more state maps to prevent "ghost" IDs
            //if (pImpl->object_is_in_bed.count(id)) pImpl->object_is_in_bed.erase(id);
            //if (pImpl->object_bed_entry_frame.count(id)) pImpl->object_bed_entry_frame.erase(id);

            // Clean up any pending falls associated with this dead object
            auto pf_it = std::remove_if(pImpl->pending_falls.begin(), pImpl->pending_falls.end(), 
                                        [id](const auto& pf){ return pf.object_id == id; });
            pImpl->pending_falls.erase(pf_it, pImpl->pending_falls.end());

            // Remove from current_objects too (unlikely but safe)
            pImpl->current_objects.erase(
                std::remove_if(pImpl->current_objects.begin(), pImpl->current_objects.end(),
                               [id](const MotionObject& o){ return o.id == id; }),
                pImpl->current_objects.end());
        }
    }

    track_timing.next(10);
    // INJECT LOST TRACKS (Coasting)
    // Ensures trend analysis sees valid data even if motion stops (High -> Low)
    std::set<int> current_ids;
    for(const auto& o : pImpl->current_objects) current_ids.insert(o.id);
    
    for(const auto& kv : pImpl->kalmanFilters) 
    {
        int id = kv.first;
        if(current_ids.find(id) == current_ids.end()) {
             // Lost Track - Inject Predicted
             MotionObject predObj;
             predObj.id = id;
             float kx = 0, ky = 0;
             // Use const cast if GetState is non-const (it shouldn't be but safety first)
             // kv.second is a reference to value in map.
             auto& kf = kv.second; // copy or ref
             // kf.GetState(kx, ky); // GetState is void(float&, float&)
             kx = kf.x[0]; // Direct access as seen in TrackObjects
             ky = kf.x[1];
             float kvx = kf.x[2];
             float kvy = kf.x[3];
             
             predObj.centerX = kx;
             predObj.centerY = ky;
             predObj.avgDx = kvx;
             predObj.avgDy = kvy;
             predObj.strength = std::sqrt(kvx*kvx + kvy*kvy);
             
             // Restore Blocks
             if(pImpl->persistent_object_blocks.count(id)) {
                 predObj.blocks = pImpl->persistent_object_blocks[id];
             }

             // Anchor the coasting centroid to its actual (stable) blocks instead of the
             // Kalman prediction. With the predict step active, a lost track's predicted
             // centroid extrapolates its velocity every frame and runs off-grid (data15:
             // cy -> 24.6 on a 16-row grid), which then collapses the homography projection
             // to a near-zero area. The blocks stay put, so their centroid is the correct,
             // on-grid position. Paired with Enable_Kalman_Predict.
             if (pImpl->config.enable_kalman_predict && !predObj.blocks.empty()) {
                 float sc = 0.0f, sr = 0.0f;
                 int gcx = pImpl->config.grid_cols;
                 for (int b : predObj.blocks) { sc += b % gcx; sr += b / gcx; }
                 predObj.centerX = sc / predObj.blocks.size();
                 predObj.centerY = sr / predObj.blocks.size();
             }

             // Only inject if it has blocks (history)
             if (!predObj.blocks.empty()) {
                  // Filter by State (Only inject if Falling/Observing or recently fell)
                  bool should_inject = false;
                  if (pImpl->observation_states.count(id)) {
                      const auto& s = pImpl->observation_states[id];
                      // If state exists, it implies we are observing or handling post-fall.
                      // Check frames_observed to be safe? Or just assumed active.
                      should_inject = true;

                      // Propagate observation flag ONLY when the state is genuinely active
                      // (waiting-for-deceleration or in the observation window). A bare
                      // observation_states[id] entry is created just by operator[] access,
                      // so a coasted remnant (tiny 1-2 stale blocks, no motion) would
                      // otherwise render as "in observation" (magenta) despite never
                      // having triggered a real observation.
                      predObj.is_in_observation_mode = (s.is_active || s.waiting_for_deceleration);


                  }

                  if (should_inject) {
                      // [BBOX-FILTER] Skip coasting object if blocks span > 50% of frame
                      bool coast_bbox_ok = true;
                      if (!predObj.blocks.empty()) {
                          int coast_grid_cols = pImpl->config.grid_cols;
                          int coast_bw = W / coast_grid_cols;
                          int coast_bh = H / pImpl->config.grid_rows;
                          int coast_min_r = INT_MAX, coast_max_r = 0, coast_min_c = INT_MAX, coast_max_c = 0;
                          for (int blk : predObj.blocks) {
                              int r = blk / coast_grid_cols, c = blk % coast_grid_cols;
                              coast_min_r = std::min(coast_min_r, r); coast_max_r = std::max(coast_max_r, r);
                              coast_min_c = std::min(coast_min_c, c); coast_max_c = std::max(coast_max_c, c);
                          }
                          int bbox_area = (coast_max_c - coast_min_c + 1) * coast_bw *
                                          (coast_max_r - coast_min_r + 1) * coast_bh;
                          if (bbox_area > (W * H / 2)) {
                              DEBUG_PRINT("[BBOX-FILTER] Coasting ID %d bbox_area=%d > half frame (%d), skipping\n",
                                     id, bbox_area, W * H / 2);
                              coast_bbox_ok = false;
                          }
                      }
                      if (coast_bbox_ok) {
                          predObj.is_coasting = true;   // mark as coasting remnant (for viz/inspection)
                          pImpl->current_objects.push_back(predObj);
                          pImpl->LogTrace(id, pImpl->frame_idx, "COAST_INJECT", predObj.strength, "Predicted object");
                          DEBUG_PRINT("[FallDetector] Injected Coasting Object %d (Str: %.2f, Blocks: %zu)\n", id, predObj.strength, predObj.blocks.size());
                      }
                  }
             }
        }
    }
    
    track_timing.next(11);
    // 2.1 Update Safe Area Ratio
    if (pImpl->hasBedMask) {
        int cols = pImpl->config.grid_cols; 
        int rows = pImpl->config.grid_rows;
        float blockW = (float)W / cols;
        float blockH = (float)H / rows;

        for (auto& obj : pImpl->current_objects) {
            int safe_blocks = 0;
            for (int blkIdx : obj.blocks) {
                int r = blkIdx / cols;
                int c = blkIdx % cols;
                int px = (int)((c + 0.5f) * blockW);
                int py = (int)((r + 0.5f) * blockH);
                if (px >= 0 && px < W && py >= 0 && py < H) {
                     if (pImpl->bedMask.at(px, py) == 0) safe_blocks++;
                }
            }
            if(!obj.blocks.empty())
                obj.safe_area_ratio = (float)safe_blocks / obj.blocks.size();
        }
    }

    track_timing.next(12);
    // 2.5 Check Bed Exit (Temporal Analysis) - PER OBJECT
    if (pImpl->hasBedMask) {
        int cols = pImpl->config.grid_cols;
        int rows = pImpl->config.grid_rows;
        float blockW = (float)W / cols;
        float blockH = (float)H / rows;

        // Reset per-frame status? Or keep persistent? 
        // Logic says "Is Bed Exit detected NOW based on history"
        // So we re-evaluate per frame. 
        // Ideally we should CLEANUP history for objects that are gone. 
        // For simplicity, we iterate CURRENT objects.
        
        for (auto& obj : pImpl->current_objects) {
            int exit_blocks = 0;   // Blocks OUTSIDE bed
            int inside_blocks = 0; // Blocks INSIDE bed
            int total_motion_blocks = 0;

            // Only consider blocks belonging to THIS object
            for (int blkIdx : obj.blocks) {
                // Check if this block has significant motion (using motion vector)
                // We need to look up motion vector for this block index
                if (blkIdx < (int)pImpl->motion_vectors.size()) {
                    int dx = pImpl->motion_vectors[blkIdx].dx;
                    int dy = pImpl->motion_vectors[blkIdx].dy;
                    
                    if(dx*dx + dy*dy > 2*2) { 
                        total_motion_blocks++;
                        int r = blkIdx / cols;
                        int c = blkIdx % cols;
                        int px = (int)((c + 0.5f) * blockW);
                        int py = (int)((r + 0.5f) * blockH);
                        
                        if (px >= 0 && px < W && py >= 0 && py < H) {
                            if (pImpl->bedMask.at(px, py) == 255) {
                                exit_blocks++;
                            } else {
                                inside_blocks++;
                            }
                        }
                    }
                }
            }

            // Calculate Ratios
            float inside_ratio = 0.0f;
            float outside_ratio = 0.0f;
            
            if (total_motion_blocks > 2) { // Minimum 3 blocks of motion to be valid stats?
                inside_ratio = (float)inside_blocks / total_motion_blocks;
                outside_ratio = (float)exit_blocks / total_motion_blocks;
            }
            
            // Update History for this Object
            std::deque<std::pair<float, float>>& history = pImpl->object_bed_stats_history[obj.id];
            history.push_back({inside_ratio, outside_ratio});
            
            if ((int)history.size() > pImpl->config.bed_exit_history_len) {
                history.pop_front();
            }
            
            // Analyze Trend
            pImpl->object_bed_exit_status[obj.id] = false; // Default false for this frame
            
            int required_len = pImpl->config.bed_exit_history_len;
            if ((int)history.size() >= required_len * 0.8) {
                 int history_size = history.size();
                 int half_idx = history_size / 2;
                 
                 float avg_inside_old = 0.0f, avg_outside_old = 0.0f;
                 float avg_inside_new = 0.0f, avg_outside_new = 0.0f;
                 
                 int count_old = 0, count_new = 0;
                 for(int i=0; i<history_size; ++i) {
                     if (i < half_idx) {
                         avg_inside_old += history[i].first;
                         avg_outside_old += history[i].second;
                         count_old++;
                     } else {
                         avg_inside_new += history[i].first;
                         avg_outside_new += history[i].second;
                         count_new++;
                     }
                 }
                 if (count_old > 0) { avg_inside_old /= count_old; avg_outside_old /= count_old; }
                 if (count_new > 0) { avg_inside_new /= count_new; avg_outside_new /= count_new; }
                 
                 bool start_inside = (avg_inside_old > avg_outside_old);
                 bool end_outside = (avg_outside_new > avg_inside_new);
                 
                 if (start_inside && end_outside) {
                     pImpl->object_bed_exit_status[obj.id] = true;
                     // Set post-bed-exit counter if feature enabled
                     if (pImpl->config.enable_post_bed_exit_threshold) {
                         pImpl->observation_states[obj.id].post_bed_exit_counter = pImpl->config.post_bed_exit_window_frames;
                         DEBUG_PRINT("[Case5] ID:%d Post-BedExit counter set (%d frames, multiplier=%.2f)\n",
                                obj.id, pImpl->config.post_bed_exit_window_frames, pImpl->config.post_bed_exit_threshold_multiplier);
                     }
                 }
            }
        }
        
        // Cleanup old objects? 
        // We can check if object_bed_stats_history contains IDs not in current_objects.
        // For efficiency, maybe do it every N frames or just let it grow (IDs are unique). 
        // Since global_id_counter increases, this map WILL grow indefinitely. We MUST clean up.
        // Simple Cleanup:
        /*
        for (auto it = pImpl->object_bed_stats_history.begin(); it != pImpl->object_bed_stats_history.end(); ) {
             bool found = false;
             for(const auto& obj : pImpl->current_objects) if(obj.id == it->first) { found = true; break; }
             if(!found) {
                 pImpl->object_bed_exit_status.erase(it->first);
                 it = pImpl->object_bed_stats_history.erase(it);
             } else {
                 ++it;
             }
        }
        */
        // Actually, we should keep history for a bit? No, if object is gone, history is irrelevant.
        // But `Detect` might track objects across frames. If tracking is lost, ID changes.
    }

    if(track_timing.active()) {
        hermes_timing::Scope measure(track_timing,13);
        track_timing.count(14,pImpl->current_objects.size());
        track_timing.count(19,pImpl->persistent_object_blocks.size());track_timing.count(20,pImpl->observation_states.size());
        track_timing.count(21,pImpl->object_history.size());track_timing.count(22,pImpl->object_bed_stats_history.size());
        uint64_t samples=0;for(const auto& kv:pImpl->object_bed_stats_history)samples+=kv.second.size();track_timing.count(23,samples);
    }
    } // tracking sub-stages
    timing.next(7);
    // 3. Fall Logic
    std::string warning = "";
    float max_strength = 0.0f;
    
    // =========================================================
    // NEW: Compute Pixel Stats (Count & Brightness)
    // =========================================================
    {
    // [DIAG] PixelStats health snapshot - watch for unbounded growth
    // [DIAG] PixelStats health snapshot - silenced to reduce log flooding
    // printf("[DIAG-PixelStats] frame=%lld  persistent_blocks=%zu  cur_objs=%zu  kalman=%zu\n",
    //        pImpl->absolute_frame_count,
    //        pImpl->persistent_object_blocks.size(),
    //        pImpl->current_objects.size(),
    //        pImpl->kalmanFilters.size());
    TimerGuard t_pixel_stats(g_perf_timer, "4_1_PixelStats");
    const unsigned char* currData = frame.data;
    const unsigned char* bgData = pImpl->backgroundFrame.empty() ? nullptr : pImpl->backgroundFrame.getData();
    // Use existing W, H declarations
    // int W = frame.width;
    // int H = frame.height;
    int bg_thresh = pImpl->config.bg_diff_threshold;
    
    // DEBUG PRINT
    // DEBUG_PRINT("[Detect] Frame %lld. W=%d H=%d. BG=%p\n", pImpl->absolute_frame_count, W, H, bgData);

    if (bgData) 
    {
        int grid_cols = pImpl->config.grid_cols;
        int grid_rows = pImpl->config.grid_rows;
        int bw = W / grid_cols;
        int bh = H / grid_rows;

        // Efficient Block-Based FG Scoring (Stationary-Aware)
        std::vector<int> block_fg_scores(grid_rows * grid_cols, 0);
        std::vector<bool> blocks_to_scan(grid_rows * grid_cols, false);

        // A. Mark motion blocks
        for (size_t i = 0; i < pImpl->changed_mask.size(); ++i) {
            if (pImpl->changed_mask[i]) blocks_to_scan[i] = true;
        }

        // B. Mark persistent object blocks (even if stationary)
        for (auto const& kv : pImpl->persistent_object_blocks) {
            for (int blk : kv.second) {
                if (blk >= 0 && blk < (int)blocks_to_scan.size()) blocks_to_scan[blk] = true;
            }
        }

        // perf(P1): the per-block FG count below is |curr-bg| > bg_thresh per pixel --
        // which is EXACTLY the mask the BG-diff pass already produced this frame into
        // pImpl->mask_buf (same threshold, same '> ', and for a 1-channel background the
        // grayscale/luma diff matches: 1ch frame -> wrapper==frame.data; 3ch frame ->
        // wrapper is the same (r*77+g*150+b*29)>>8 luma used in the else-branch here).
        // So when the background is 1-channel (always, per SetBackground) we just count
        // mask bytes instead of re-reading curr+bg and recomputing abs-diff. If the
        // background is ever multi-channel we fall back to the exact original scan, so
        // the result is byte-identical either way.
        const bool use_mask_fast = (pImpl->backgroundFrame.getChannels() == 1) &&
                                   (pImpl->mask_buf.size() == (size_t)(W * H));
        const unsigned char* maskp = use_mask_fast ? pImpl->mask_buf.data() : nullptr;

        // C. Perform Pixel Scanning
        for (int i = 0; i < grid_rows * grid_cols; ++i) {
            if (!blocks_to_scan[i]) continue;

            int r = i / grid_cols;
            int c = i % grid_cols;
            int startX = c * bw;
            int startY = r * bh;
            int endX = std::min(W, startX + bw);
            int endY = std::min(H, startY + bh);

            int count = 0;
            if (use_mask_fast) {
                // Fast path: count foreground bytes already computed in mask_buf.
                for (int y = startY; y < endY; ++y) {
                    const unsigned char* mrow = maskp + y * W;
                    for (int x = startX; x < endX; ++x) {
                        if (mrow[x]) count++;
                    }
                }
            } else {
              for (int y = startY; y < endY; ++y) {
                for (int x = startX; x < endX; ++x) {

                    int diff = 0;
                    if (pImpl->backgroundFrame.getChannels() == 1 && frame.channels == 1) {
                        int idx = (y * W + x);
                        int bgVal = bgData[idx];
                        int grayVal = currData[idx];
                        diff = std::abs(grayVal - bgVal);
                    } else if (pImpl->backgroundFrame.getChannels() == 3 && frame.channels == 3) {
                        // BGR diff
                        int idx = (y * W + x) * 3;
                        diff = (std::abs((int)currData[idx] - (int)bgData[idx]) +
                                std::abs((int)currData[idx+1] - (int)bgData[idx+1]) +
                                std::abs((int)currData[idx+2] - (int)bgData[idx+2])) / 3;
                    } else {
                        // backgroundFrame is always stored as 1-channel (see SetBackground),
                        // so bgData must be indexed as grayscale regardless of frame.channels.
                        int bgIdx = (y * W + x);
                        int bgVal = bgData[bgIdx];
                        int grayVal;
                        if (frame.channels == 3) {
                            int idx = bgIdx * 3;
                            grayVal = (currData[idx] * 77 + currData[idx+1] * 150 + currData[idx+2] * 29) >> 8;
                        } else {
                            grayVal = currData[bgIdx];
                        }
                        diff = std::abs(grayVal - bgVal);
                    }

                    if (diff > bg_thresh) {
                        count++;
                    }
                }
              }
            }
            block_fg_scores[i] = count;
            
            // Still contribute to global count if it was a motion block
            if (pImpl->changed_mask[i]) global_fg_count += count;
        }

        // Mirror per-block FG scores for updateBackground's anti-ghost protection.
#ifdef HERMES_ENABLE_PERSON
        if (!pImpl->person_bg.enabled())
#endif
            pImpl->block_fg_scores_ = block_fg_scores;

        int diag_scanned = std::count(blocks_to_scan.begin(), blocks_to_scan.end(), true);
        // printf("[DIAG-PixelStats] blocks_to_scan=%d / %d\n", diag_scanned, grid_rows * grid_cols);

        // D. Ghost Object Injection (legacy tracking only).
        if (!pImpl->identity_a.enabled()) {
        std::set<int> current_ids;
        for (const auto& obj : pImpl->current_objects) current_ids.insert(obj.id);

        for (auto const& kv : pImpl->persistent_object_blocks)
        {
            int id = kv.first;
            if (current_ids.find(id) == current_ids.end()) {
                // [BBOX-FILTER] Skip ghost object if blocks span > 50% of frame
                bool ghost_bbox_ok = true;
                if (!kv.second.empty()) {
                    int ghost_min_r = INT_MAX, ghost_max_r = 0, ghost_min_c = INT_MAX, ghost_max_c = 0;
                    for (int blk : kv.second) {
                        int r = blk / grid_cols, c = blk % grid_cols;
                        ghost_min_r = std::min(ghost_min_r, r); ghost_max_r = std::max(ghost_max_r, r);
                        ghost_min_c = std::min(ghost_min_c, c); ghost_max_c = std::max(ghost_max_c, c);
                    }
                    int bbox_area = (ghost_max_c - ghost_min_c + 1) * bw *
                                    (ghost_max_r - ghost_min_r + 1) * bh;
                    if (bbox_area > (W * H / 2)) {
                        DEBUG_PRINT("[BBOX-FILTER] Ghost ID %d bbox_area=%d > half frame (%d), skipping\n",
                               id, bbox_area, W * H / 2);
                        ghost_bbox_ok = false;
                    }
                }
                if (!ghost_bbox_ok) continue;

                // This ID is tracked but has NO motion this frame. Inject as ghost.
                MotionObject ghost;
                ghost.id = id;
                ghost.blocks = kv.second;
                ghost.strength = 0.0f;
                ghost.acceleration = 0.0f;
                
                // Get position from Kalman or last seen?
                if (pImpl->kalmanFilters.count(id)) {
                    float kx, ky;
                    pImpl->kalmanFilters.at(id).GetState(kx, ky);
                    ghost.centerX = kx; ghost.centerY = ky;
                } else {
                    // Fallback to center of blocks
                    float sumX = 0, sumY = 0;
                    for (int blk : ghost.blocks) {
                        sumX += (blk % grid_cols) + 0.5f;
                        sumY += (blk / grid_cols) + 0.5f;
                    }
                    ghost.centerX = sumX / ghost.blocks.size();
                    ghost.centerY = sumY / ghost.blocks.size();
                }
                if(pImpl->safety.coast||pImpl->safety.confirm||pImpl->safety.trace)pImpl->safety.ghosts.insert(id);
                pImpl->current_objects.push_back(ghost);
                pImpl->LogTrace(id, pImpl->frame_idx, "GHOST_INJECT", ghost.strength, "No motion; forced zero momentum");
            }
        }
        } // legacy ghost injection

        for (auto& obj : pImpl->current_objects) 
        {
            obj.total_frame_pixel_count = global_fg_count; // Assign to object
            
            // Calculate local FG count for this object
            obj.pixel_count = 0;
            for (int blk : obj.blocks) {
                if (blk >= 0 && blk < (int)block_fg_scores.size()) {
                    obj.pixel_count += block_fg_scores[blk];
                }
            }

            // Check if this is a "Ghost" object (injected due to tracking persistence but has no current motion AND no foreground pixels)
            // If pixel_count > 0, it means the object is still visible (stationary person), so we must NOT skip the scan.
            bool is_ghost = (obj.strength <= 0.0f && obj.pixel_count == 0);
            
            // PERFORMANCE OPTIMIZATION: Skip expensive scanning for ghost/stationary objects
            if (is_ghost) {
                obj.avg_brightness = 0;
                continue; // Skip Convex Hull and Pixel-level Scan
            }

            // [BBOX-FILTER] Skip if blocks span > 50% of frame (noise/global illumination change)
            bool obj_bbox_ok = true;
            if (!obj.blocks.empty()) {
                int obj_min_r = INT_MAX, obj_max_r = 0, obj_min_c = INT_MAX, obj_max_c = 0;
                for (int blk : obj.blocks) {
                    int r = blk / grid_cols, c = blk % grid_cols;
                    obj_min_r = std::min(obj_min_r, r); obj_max_r = std::max(obj_max_r, r);
                    obj_min_c = std::min(obj_min_c, c); obj_max_c = std::max(obj_max_c, c);
                }
                int bbox_area = (obj_max_c - obj_min_c + 1) * bw *
                                (obj_max_r - obj_min_r + 1) * bh;
                if (bbox_area > (W * H / 2)) {
                    DEBUG_PRINT("[BBOX-FILTER] Object ID %d bbox_area=%d > half frame (%d), skipping pixel scan\n",
                           obj.id, bbox_area, W * H / 2);
                    obj_bbox_ok = false;
                }
            }
            if (!obj_bbox_ok) {
                obj.pixel_count = 0;
                obj.avg_brightness = 0;
                continue; // Skip Convex Hull and Pixel-level Scan
            }

            long long sum_brightness = 0;
            int count_pixels = 0;
            
            // PERFORMANCE OPTIMIZATION: Skip Convex Hull and Pixel-level Scan for Case 5
            // Case 5 only requires block-level pixel_count (already calculated above)
            if (false) { 
            // CONVEX HULL PIXEL COUNTING LOGIC
            // 1. Collect Block Coordinates
            // CONVEX HULL PIXEL COUNTING LOGIC
            // 1. Collect Block Coordinates
            struct Point { double x, y; }; // Changed to double
            std::vector<Point> blockPts;
            int grid_cols = pImpl->config.grid_cols;
            int grid_rows = pImpl->config.grid_rows;
            int bw = W / grid_cols;
            int bh = H / grid_rows;
            
            int min_r = grid_rows, max_r = 0;
            int min_c = grid_cols, max_c = 0;
            
            for (int blkIdx : obj.blocks) {
                int r = blkIdx / grid_cols;
                int c = blkIdx % grid_cols;
                if(r < min_r) min_r = r;
                if(r > max_r) max_r = r;
                if(c < min_c) min_c = c;
                if(c > max_c) max_c = c;
                
                // Push 4 Corners
                blockPts.push_back({(double)c, (double)r});
                blockPts.push_back({(double)c+1, (double)r});
                blockPts.push_back({(double)c, (double)r+1});
                blockPts.push_back({(double)c+1, (double)r+1});
            }
            
            // 2. Compute Convex Hull (Monotone Chain)
            // Sort by x then y
            if (blockPts.size() > 2) {
                 std::sort(blockPts.begin(), blockPts.end(), [](const Point& a, const Point& b){
                     return a.x < b.x || (a.x == b.x && a.y < b.y);
                 });
                 
                 std::vector<Point> hull;
                 // Lower chain
                 for(const auto& p : blockPts) {
                     while(hull.size() >= 2) {
                         const Point& o = hull[hull.size()-2];
                         const Point& a = hull.back();
                         // Cross product
                         double cp = (a.x - o.x) * (p.y - o.y) - (a.y - o.y) * (p.x - o.x);
                         if (cp <= 0) hull.pop_back(); else break;
                     }
                     hull.push_back(p);
                 }
                 // Upper chain
                 int lower_len = hull.size();
                 for(int i=(int)blockPts.size()-2; i>=0; --i) {
                     const Point& p = blockPts[i];
                     while(hull.size() > (size_t)lower_len && hull.size() >= 2) { // Fix: Cast lower_len to size_t for comparison, ensure hull has at least 2 points
                         const Point& o = hull[hull.size()-2];
                         const Point& a = hull.back();
                         double cp = (a.x - o.x) * (p.y - o.y) - (a.y - o.y) * (p.x - o.x);
                         if (cp <= 0) hull.pop_back(); else break;
                     }
                     hull.push_back(p);
                 }
                 hull.pop_back(); // Remove duplicate last
                 blockPts = hull; // Use hull as points
            }
            
            // 3. Scan Bounding Box in Image Space
            // Expand BB slightly
            int startX = std::max(0, (int)(min_c * bw));
            int startY = std::max(0, (int)(min_r * bh));
            int endX = std::min(W, (int)((max_c + 1) * bw));
            int endY = std::min(H, (int)((max_r + 1) * bh));
            
            // Optimization 1: Precompute "inside" for each grid cell
            int grid_h = max_r - min_r + 1;
            int grid_w = max_c - min_c + 1;
            std::vector<bool> cell_inside(grid_h * grid_w, false);
            
            size_t n = blockPts.size();
            for (int r = min_r; r <= max_r; ++r) {
                for (int c = min_c; c <= max_c; ++c) {
                    double testX = c + 0.5;
                    double testY = r + 0.5;
                    bool inside = false;
                    
                    if (n < 3) {
                        inside = true;
                    } else {
                        for (size_t i = 0, j = n - 1; i < n; j = i++) {
                            if (((blockPts[i].y > testY) != (blockPts[j].y > testY)) &&
                                (testX < (blockPts[j].x - blockPts[i].x) * (testY - blockPts[i].y) / (blockPts[j].y - blockPts[i].y) + blockPts[i].x)) {
                                inside = !inside;
                            }
                        }
                    }
                    cell_inside[(r - min_r) * grid_w + (c - min_c)] = inside;
                }
            }

            for(int y=startY; y<endY; ++y) {
                int gr = y / bh;
                int r_idx = gr - min_r;
                
                int x = startX;
                while (x < endX) {
                    int gc = x / bw;
                    int c_idx = gc - min_c;
                    
                    bool inside = false;
                    if (r_idx >= 0 && r_idx < grid_h && c_idx >= 0 && c_idx < grid_w) {
                        inside = cell_inside[r_idx * grid_w + c_idx];
                    }
                    
                    int next_block_x = std::min(endX, (gc + 1) * bw);
                    int pixels_in_block = next_block_x - x;
                    
                    if (inside) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
                        if (pImpl->backgroundFrame.getChannels() == 1) {
                            // BG is Gray, Input is RGB (3 channels)
                            uint8x16_t vthr = vdupq_n_u8((uint8_t)bg_thresh);
                            int vec_len = pixels_in_block;
                            
                            while (vec_len >= 16) {
                                int base_idx = y * W + x;
                                int idx = base_idx * 3;
                                
                                // Load 16 RGB pixels (48 bytes) -> Need deinterleave, but vld3q_u8 is perfect
                                uint8x16x3_t vrgb = vld3q_u8(currData + idx);
                                
                                // gray = (R + 2G + B) / 4
                                uint16x8_t r_lo = vmovl_u8(vget_low_u8(vrgb.val[0]));
                                uint16x8_t r_hi = vmovl_u8(vget_high_u8(vrgb.val[0]));
                                uint16x8_t g_lo = vmovl_u8(vget_low_u8(vrgb.val[1]));
                                uint16x8_t g_hi = vmovl_u8(vget_high_u8(vrgb.val[1]));
                                uint16x8_t b_lo = vmovl_u8(vget_low_u8(vrgb.val[2]));
                                uint16x8_t b_hi = vmovl_u8(vget_high_u8(vrgb.val[2]));
                                
                                // lo
                                uint16x8_t sum_lo = vaddq_u16(r_lo, b_lo);
                                sum_lo = vmlaq_u16(sum_lo, g_lo, vdupq_n_u16(2));
                                uint8x8_t gray_lo = vmovn_u16(vshrq_n_u16(sum_lo, 2));
                                
                                // hi
                                uint16x8_t sum_hi = vaddq_u16(r_hi, b_hi);
                                sum_hi = vmlaq_u16(sum_hi, g_hi, vdupq_n_u16(2));
                                uint8x8_t gray_hi = vmovn_u16(vshrq_n_u16(sum_hi, 2));
                                
                                uint8x16_t vgray = vcombine_u8(gray_lo, gray_hi);
                                
                                // Load BG (1 channel)
                                uint8x16_t vbg = vld1q_u8(bgData + base_idx);
                                
                                // Diff and threshold
                                uint8x16_t vdif = vabdq_u8(vgray, vbg);
                                uint8x16_t vmsk = vcgtq_u8(vdif, vthr);
                                
                                // Accumulate count
                                uint8x16_t vbits = vcntq_u8(vmsk);
                                uint16x8_t vsum16 = vpaddlq_u8(vbits);
                                uint32x4_t vsum32 = vpaddlq_u16(vsum16);
                                uint64x2_t vsum64 = vpaddlq_u32(vsum32);
                                count_pixels += (int)((vgetq_lane_u64(vsum64, 0) + vgetq_lane_u64(vsum64, 1)) / 8);
                                
                                // Accumulate brightness: Mask vgray, then sum
                                uint8x16_t vmasked_gray = vandq_u8(vgray, vmsk);
                                uint16x8_t vbri16 = vpaddlq_u8(vmasked_gray);
                                uint32x4_t vbri32 = vpaddlq_u16(vbri16);
                                uint64x2_t vbri64 = vpaddlq_u32(vbri32);
                                sum_brightness += (vgetq_lane_u64(vbri64, 0) + vgetq_lane_u64(vbri64, 1));
                                
                                x += 16;
                                vec_len -= 16;
                            }
                        } else {
                            // RGB BG
                            uint8x16_t vthr = vdupq_n_u8((uint8_t)bg_thresh);
                            int vec_len = pixels_in_block;
                            
                            while (vec_len >= 16) {
                                int base_idx = y * W + x;
                                int idx = base_idx * 3;
                                
                                uint8x16x3_t vrgb = vld3q_u8(currData + idx);
                                uint8x16x3_t vbg  = vld3q_u8(bgData + idx);
                                
                                uint8x16_t dR = vabdq_u8(vrgb.val[0], vbg.val[0]);
                                uint8x16_t dG = vabdq_u8(vrgb.val[1], vbg.val[1]);
                                uint8x16_t dB = vabdq_u8(vrgb.val[2], vbg.val[2]);
                                
                                // Sum diffs (need 16-bit to avoid overflow)
                                uint16x8_t dlo = vaddl_u8(vget_low_u8(dR), vget_low_u8(dG));
                                dlo = vaddw_u8(dlo, vget_low_u8(dB));
                                uint8x8_t diff_lo = vmovn_u16(vshrq_n_u16(vmlaq_u16(dlo, dlo, vdupq_n_u16(0)), 0)); // wait, div by 3 is hard in NEON.
                                // Approximation for / 3: multiply by 85 (0x55) and shift right 8.
                                dlo = vshrq_n_u16(vmulq_n_u16(dlo, 85), 8);
                                
                                uint16x8_t dhi = vaddl_u8(vget_high_u8(dR), vget_high_u8(dG));
                                dhi = vaddw_u8(dhi, vget_high_u8(dB));
                                dhi = vshrq_n_u16(vmulq_n_u16(dhi, 85), 8);
                                
                                uint8x16_t vdif = vcombine_u8(vmovn_u16(dlo), vmovn_u16(dhi));
                                uint8x16_t vmsk = vcgtq_u8(vdif, vthr);
                                
                                // Accumulate count
                                uint8x16_t vbits = vcntq_u8(vmsk);
                                uint16x8_t vsum16 = vpaddlq_u8(vbits);
                                uint32x4_t vsum32 = vpaddlq_u16(vsum16);
                                uint64x2_t vsum64 = vpaddlq_u32(vsum32);
                                count_pixels += (int)((vgetq_lane_u64(vsum64, 0) + vgetq_lane_u64(vsum64, 1)) / 8);
                                
                                // Accumulate brightness (gray)
                                uint16x8_t r_lo = vmovl_u8(vget_low_u8(vrgb.val[0]));
                                uint16x8_t r_hi = vmovl_u8(vget_high_u8(vrgb.val[0]));
                                uint16x8_t g_lo = vmovl_u8(vget_low_u8(vrgb.val[1]));
                                uint16x8_t g_hi = vmovl_u8(vget_high_u8(vrgb.val[1]));
                                uint16x8_t b_lo = vmovl_u8(vget_low_u8(vrgb.val[2]));
                                uint16x8_t b_hi = vmovl_u8(vget_high_u8(vrgb.val[2]));
                                
                                uint16x8_t sum_lo = vaddq_u16(r_lo, b_lo);
                                sum_lo = vmlaq_u16(sum_lo, g_lo, vdupq_n_u16(2));
                                uint8x8_t gray_lo = vmovn_u16(vshrq_n_u16(sum_lo, 2));
                                
                                uint16x8_t sum_hi = vaddq_u16(r_hi, b_hi);
                                sum_hi = vmlaq_u16(sum_hi, g_hi, vdupq_n_u16(2));
                                uint8x8_t gray_hi = vmovn_u16(vshrq_n_u16(sum_hi, 2));
                                
                                uint8x16_t vgray = vcombine_u8(gray_lo, gray_hi);
                                uint8x16_t vmasked_gray = vandq_u8(vgray, vmsk);
                                
                                uint16x8_t vbri16 = vpaddlq_u8(vmasked_gray);
                                uint32x4_t vbri32 = vpaddlq_u16(vbri16);
                                uint64x2_t vbri64 = vpaddlq_u32(vbri32);
                                sum_brightness += (vgetq_lane_u64(vbri64, 0) + vgetq_lane_u64(vbri64, 1));
                                
                                x += 16;
                                vec_len -= 16;
                            }
                        }
#endif
                        // Scalar tail
                        while (x < next_block_x) {
                            int idx = (y * W + x) * 3; 
                            int diff = 0;
                            
                            if (pImpl->backgroundFrame.getChannels() == 1) {
                                int bgVal = bgData[y * W + x];
                                int grayVal = (currData[idx] + currData[idx+1]*2 + currData[idx+2]) / 4;
                                diff = std::abs(grayVal - bgVal);
                            } else {
                                diff += std::abs((int)currData[idx] - (int)bgData[idx]);
                                diff += std::abs((int)currData[idx+1] - (int)bgData[idx+1]);
                                diff += std::abs((int)currData[idx+2] - (int)bgData[idx+2]);
                                diff /= 3;
                            }
                            
                            if (diff > bg_thresh) {
                                count_pixels++;
                                int bri = (currData[idx] + currData[idx+1]*2 + currData[idx+2])/4;
                                sum_brightness += bri;
                            }
                            x++;
                        }
                    } else {
                        // Skip entire block if not inside
                        x = next_block_x;
                    }
                }
            }
            
            obj.pixel_count = count_pixels;
            obj.avg_brightness = (count_pixels > 0) ? (float)sum_brightness / count_pixels : 0.0f;
            } // end if(false) bypass
        }

        // === 方案4: merge overlapping TRACKED objects (post-association/coasting) ===
        // Two tracked objects are fused (older ID survives) when they still share a
        // large fraction of the smaller one's blocks, OR both centroids fall inside
        // the same foreground blob (handles a person whose body split into 2 blobs).
        // The survivor takes the STRONGER momentum so a fragment that lost its blocks
        // to the other ID no longer reads a false "deceleration" and wrongly enters
        // Case5 observation. Block-persistence itself is untouched -- we only stop the
        // SAME person being represented by two competing IDs at once.
        if (!pImpl->identity_a.enabled() && pImpl->config.merge_tracked_enable && pImpl->current_objects.size() >= 2) {
            auto& cobjs = pImpl->current_objects;
            const float ov_th = pImpl->config.merge_tracked_overlap;
            const int gcm = pImpl->config.grid_cols;
            const float pxw = (float)W / gcm, pxh = (float)H / pImpl->config.grid_rows;

            auto fg_index = [&](float cx_g, float cy_g) -> int {
                int px = (int)(cx_g * pxw), py = (int)(cy_g * pxh);
                for (size_t k = 0; k < pImpl->full_frame_objects.size(); ++k) {
                    const auto& f = pImpl->full_frame_objects[k];   // bbox precomputed at blob detection
                    if (px >= f.min_x && px <= f.max_x && py >= f.min_y && py <= f.max_y) return (int)k;
                }
                return -1;
            };

            bool did = true;
            while (did) {
                did = false;
                for (size_t i = 0; i < cobjs.size() && !did; ++i) {
                    for (size_t j = i + 1; j < cobjs.size(); ++j) {
                        int shared = 0;
                        for (int b : cobjs[j].blocks)
                            if (std::find(cobjs[i].blocks.begin(), cobjs[i].blocks.end(), b) != cobjs[i].blocks.end()) ++shared;
                        int smaller = (int)std::min(cobjs[i].blocks.size(), cobjs[j].blocks.size());
                        bool merge_a = (smaller > 0 && (float)shared / smaller >= ov_th);
                        int fi = fg_index(cobjs[i].centerX, cobjs[i].centerY);
                        int fj = fg_index(cobjs[j].centerX, cobjs[j].centerY);
                        bool merge_b = (fi >= 0 && fi == fj);
                        // Distance guard: a big connected FG blob can span far-apart objects
                        // (bed-head caregiver + something across the frame). Require the two
                        // centroids to be within merge_tracked_max_dist before same-FG merging.
                        if (merge_b && pImpl->config.merge_tracked_max_dist > 0.0f) {
                            float ddx = cobjs[i].centerX - cobjs[j].centerX;
                            float ddy = cobjs[i].centerY - cobjs[j].centerY;
                            if (std::sqrt(ddx*ddx + ddy*ddy) > pImpl->config.merge_tracked_max_dist)
                                merge_b = false;
                        }
                        if (!merge_a && !merge_b) continue;

                        size_t a = (cobjs[i].id <= cobjs[j].id) ? i : j;  // older ID survives
                        size_t d = (a == i) ? j : i;
                        MotionObject& A = cobjs[a];
                        MotionObject& B = cobjs[d];
                        int deadId = B.id;
                        for (size_t k = 0; k < B.blocks.size(); ++k) {
                            if (std::find(A.blocks.begin(), A.blocks.end(), B.blocks[k]) == A.blocks.end()) {
                                A.blocks.push_back(B.blocks[k]);
                                if (k < B.block_motion_vectors.size()) A.block_motion_vectors.push_back(B.block_motion_vectors[k]);
                            }
                        }
                        if (B.strength > A.strength) { A.strength = B.strength; A.avgDx = B.avgDx; A.avgDy = B.avgDy; }
                        A.is_in_observation_mode = A.is_in_observation_mode || B.is_in_observation_mode;
                        A.is_fall_this_frame = A.is_fall_this_frame || B.is_fall_this_frame;
                        double sr = 0, sc = 0; A.pixel_count = 0;
                        for (int blk : A.blocks) {
                            sr += blk / gcm; sc += blk % gcm;
                            if (blk >= 0 && blk < (int)block_fg_scores.size()) A.pixel_count += block_fg_scores[blk];
                        }
                        if (!A.blocks.empty()) { A.centerX = (float)(sc / A.blocks.size()); A.centerY = (float)(sr / A.blocks.size()); }
                        pImpl->observation_states.erase(deadId);
                        pImpl->track_ttl.erase(deadId);
                        pImpl->kalmanFilters.erase(deadId);
                        pImpl->persistent_object_blocks.erase(deadId);
                        pImpl->persistent_object_blocks[A.id] = A.blocks;
                        DEBUG_PRINT("[MergeTracked] f%d fused ID %d into %d (sharedRatio=%.2f sameFG=%d)\n",
                               pImpl->frame_idx, deadId, A.id, smaller ? (float)shared/smaller : 0.0f, merge_b?1:0);
                        cobjs.erase(cobjs.begin() + d);
                        did = true;
                        break;
                    }
                }
            }
        }
        // === Populate fg_area: the pixel count of the foreground blob each object
        // belongs to (whole-object FG), vs pixel_count = block-local FG only. Assigns
        // the full_frame_object whose (precomputed) pixel bbox contains the centroid.
        // Only run when something actually consumes fg_area -- the detection gates
        // (use_fg_area / _trigger) or the same-FG merge -- so it costs nothing on the
        // board when those are off. (fg_area is then 0 in the analysis JSON, which is
        // just a debug/visualization field.)
        if (pImpl->config.use_fg_area || pImpl->config.use_fg_area_trigger ||
            pImpl->config.merge_tracked_enable) {
            const int fgc = pImpl->config.grid_cols;
            const float fpxw = (float)W / fgc, fpxh = (float)H / pImpl->config.grid_rows;
            for (auto& o : pImpl->current_objects) {
                int px = (int)(o.centerX * fpxw), py = (int)(o.centerY * fpxh);
                int best = -1;
                for (size_t k = 0; k < pImpl->full_frame_objects.size(); ++k) {
                    const auto& f = pImpl->full_frame_objects[k];   // bbox precomputed at blob detection
                    if (px >= f.min_x && px <= f.max_x && py >= f.min_y && py <= f.max_y) { best = (int)k; break; }
                }
                o.fg_area = (best >= 0) ? pImpl->full_frame_objects[best].area : o.pixel_count;
            }
        }
    }//if bgdata
    }
    // DEBUG_PRINT("[Detect] Pixel Stats Done.\n");

    timing.next(8);
    bool bg_detection_allowed=true;
    pImpl->background_status.has_processed_frame=1;
    pImpl->background_status.last_timestamp_ms=frame.timestamp;
#ifdef HERMES_BG_STABILITY
    bg_detection_allowed=pImpl->bg_stability.update(frame.timestamp,wrapper.getData(),pImpl->hasBedMask?pImpl->bedMask.getData():nullptr,W,H,!pImpl->backgroundFrame.empty(),pImpl->safety.exclude?H/pImpl->config.grid_rows:0);
    auto& status=pImpl->background_status;
    const auto& bg=pImpl->bg_stability;
    if(bg.enabled && bg.ready) {
        if(status.state!=BackgroundState::Stable || status.stable_timestamp_ms!=bg.activation) {
            status.stable_timestamp_ms=bg.activation;
            status.stable_frame_index=pImpl->absolute_frame_count-1;
        }
        status.state=BackgroundState::Stable;
    } else {
        status.state=!bg.enabled?BackgroundState::Disabled:bg.started?BackgroundState::Observing:BackgroundState::WaitingInitialBackground;
        status.stable_timestamp_ms=0;status.stable_frame_index=UINT64_MAX;
    }

    if(!bg_detection_allowed){pImpl->retained_triggers.clear();pImpl->observation_states.clear();pImpl->pending_falls.clear();pImpl->object_history.clear();pImpl->in_fall_state=false;}
#endif
    timing.next(9);
    pImpl->safety.prepare(frame.timestamp,wrapper.getData(),pImpl->mask_buf,W,H,pImpl->config.grid_cols,pImpl->config.grid_rows,pImpl->current_objects,pImpl->full_frame_objects);
    if(pImpl->identity_a.enabled()) {
        for(auto& obj : pImpl->current_objects) {
            int idx = pImpl->identity_a.matched(obj.id, pImpl->full_frame_objects);
            obj.matched_fg_obj_id = idx;
            if(idx < 0) continue;
            const auto& fg = pImpl->full_frame_objects[idx];
            pImpl->safety.associations[obj.id] = fg.id;
            auto& q = pImpl->safety.tracks[obj.id];
            q.fg_box = {float(fg.min_x),float(fg.min_y),float(fg.max_x+1),float(fg.max_y+1),0};
            q.fg_stamp = frame.timestamp;
        }
    }
    // Update object history
    pImpl->object_history.push_back(pImpl->current_objects);
    // Ensure we keep enough history for the new 10+10 logic (at least 30-40 frames)
    int min_history = 40; 
    int limit = std::max(pImpl->config.fall_window_size, min_history);
    
    // 5. Tracking for Slow Falls (Accumulated Descent)
    int triggered = 0; // 0=None, 1=Fast
    int slow_triggered = 0; // 0=None, 1=Slow
    int detected_id = -1;
    std::vector<int> slow_fall_ids; // NEW: Track slow falls
    
    std::string fall_type = "";
    int case_num = 0;


    // --- NEW LOGIC: Direction-Based Detection (User Request) ---
    {
    timing.next(10);
    TimerGuard t_logic(g_perf_timer, "4_FallLogic");
    // 1. Global Motion Safety Guard: Reject if > 1/4 screen is moving
    int total_grid_blocks = pImpl->config.grid_cols * pImpl->config.grid_rows;
    if (pImpl->active_blocks.size() > (size_t)(total_grid_blocks / 4)) {
        // Safe: Too much motion (Camera move / Light switch)
        // DEBUG_PRINT("[FallDetector] Global Safety: Too much motion (%zu blocks)\n", pImpl->active_blocks.size());
        triggered_objects.clear(); 
    } 
    else if (!pImpl->current_objects.empty()) 
    {
        // 2. Global FG History Update
        pImpl->fg_count_history_buffer.push_back((int)pImpl->active_blocks.size());
        if(pImpl->fg_count_history_buffer.size() > 100) pImpl->fg_count_history_buffer.pop_front();
    }

    // Create a set of living IDs for inheritance exclusion
    std::set<int> alive_ids;
    for (const auto& obj : pImpl->current_objects) alive_ids.insert(obj.id);

    // 3. Object Analysis (LIMIT TO TOP 4)
    // if (pImpl->current_objects.size() > 4) {
    //     std::sort(pImpl->current_objects.begin(), pImpl->current_objects.end(),
    //               [&](const MotionObject& a, const MotionObject& b) {
    //                   // Sort by last active frame (primary) and area (secondary)
    //                   long long t_a = pImpl->object_last_active_frame.count(a.id) ? pImpl->object_last_active_frame[a.id] : 0;
    //                   long long t_b = pImpl->object_last_active_frame.count(b.id) ? pImpl->object_last_active_frame[b.id] : 0;
    //                   if (t_a != t_b) return t_a > t_b;
    //                   return a.blocks.size() > b.blocks.size();
    //               });
    //     pImpl->current_objects.resize(4);
    // }

    // Evidence belongs to one continuously present ID and expires by capture timestamp.
    for(auto it=pImpl->retained_triggers.begin();it!=pImpl->retained_triggers.end();) {
        if(!alive_ids.count(it->first) || !it->second.valid(frame.timestamp)) {
            pImpl->LogTrace(it->first,pImpl->frame_idx,"TRIGGER_EXPIRE",0,"Absent ID or expired evidence");
            it=pImpl->retained_triggers.erase(it);
        } else ++it;
    }
    for (auto& curr : pImpl->current_objects) 
    {
        const bool identity_ready = !pImpl->identity_a.enabled() || pImpl->identity_a.eligible(curr.id);
        if(pImpl->eligibility_diagnostics.enabled() || (bg_detection_allowed && !identity_ready)) {
            const auto row=pImpl->EligibilitySnapshot(curr,frame.timestamp,bg_detection_allowed);
            pImpl->eligibility_diagnostics.record(row);
            if(bg_detection_allowed && !identity_ready && row.candidate_without_gates()) {
                pImpl->retained_triggers[curr.id] = {frame.timestamp,row.history.recent_momentum,row.pixels,row.area_metric};
                pImpl->LogTrace(curr.id,pImpl->frame_idx,"TRIGGER_RETAIN",row.history.recent_momentum,
                    "area="+std::to_string(row.area_metric)+" ttl_ms=4000");
            }
        }
        if(!bg_detection_allowed)continue;
        if(!identity_ready)continue;
        // Reconstruct History for this object
        // User requirement: "Recently n frames... m frames momentum trend"
        // Let's use n=20, m=10 for trends.
        int n_history = 20; 
        std::vector<float> hist_dy, hist_dx, hist_str;
        std::vector<int> hist_fg; // Local Object Pixel Count history
        
        // Collect history (Oldest -> Newest)
        // pImpl->object_history is [Old ... New] ? No, usually buffer is push_back.
        // Index 0 is oldest? Or newest? 
        // Standard implementation: push_back new frame. So back() is newest.
        // We iterate from back-n to back.
        
        if (pImpl->object_history.size() < 5) continue; 
        
        int collected = 0;
        int h_size = pImpl->object_history.size();
        int start_idx = std::max(0, h_size - n_history);

        for(int i=start_idx; i<h_size; ++i) {
            bool found = false;
            for(const auto& h_obj : pImpl->object_history[i]) {
                if(h_obj.id == curr.id) {
                    hist_dy.push_back(h_obj.avgDy);
                    hist_dx.push_back(h_obj.avgDx);
                    hist_str.push_back(h_obj.strength);
                    int offset = (h_size - 1) - i;
                    int target_idx = (int)pImpl->global_pixel_history.size() - 1 - offset;
                    if (target_idx >= 0 && target_idx < (int)pImpl->global_pixel_history.size()) {
                        hist_fg.push_back(pImpl->global_pixel_history[target_idx]);
                    } else {
                        hist_fg.push_back(0);
                    }
                    found = true;
                    break;
                }
            }
            if(found) {
                 collected++;
            }
        }
        
        if (collected < 10) continue; // Need enough history

            // --- Case Determination ---
            // "Calculate momentum direction of last n frames"
            // Let's take average or sum
            float sum_dy = 0, sum_dx = 0;
            for(float v : hist_dy) sum_dy += v;
            for(float v : hist_dx) sum_dx += v;
            
            bool y_dominant = (std::abs(sum_dy) > std::abs(sum_dx));
            bool is_upward = (sum_dy < 0);
            
            // --- Baseline Stats for Debugging Missed Falls ---
            float avg_h_str = 0, avg_l_str = 0;
            {
                int len = hist_str.size();
                int half = len / 2;
                float s_h = 0, s_l = 0;
                for(int k=0; k<half; ++k) s_h += hist_str[k];
                for(int k=half; k<len; ++k) s_l += hist_str[k];
                avg_h_str = s_h / std::max(1, half);
                avg_l_str = s_l / std::max(1, len-half);
            }
            float s_h_fg = 0, s_l_fg = 0;
            {
                int len = hist_fg.size();
                int half = len / 2;
                for(int k=0; k<half; ++k) s_h_fg += hist_fg[k];
                for(int k=half; k<len; ++k) s_l_fg += hist_fg[k];
            }
            int box_w = 0, box_h = 0, m1, m2, m3, m4;
            getObjectBoundingBoxPixels(curr, pImpl->config.grid_cols, pImpl->config.grid_rows, W, H, box_w, box_h, m1, m2, m3, m4);

                // if (sum_dy < -25) { // Threshold for significant upward (-Y) motion
                //     // DEBUG_PRINT("[UpwardCheck] F:%lld ID:%d Y_Dom:%d Up:%d SumDy:%.1f -> IGNORE\n", 
                //     //        pImpl->frame_idx, curr.id, (int)y_dominant, (int)is_upward, sum_dy);
                //     continue; // Skip processing this object for fall trigger
                // }
            DEBUG_PRINT("[DET_LOG] F:%d ID:%d Pos:(%.1f,%.1f) YDom:%d Up:%d Dy:%.1f StrH:%.2f StrL:%.2f (R:%.2f) FGH:%.0f FGL:%.0f (R:%.2f) Box:%dx%d\n",
                   pImpl->frame_idx, curr.id, curr.centerX, curr.centerY, (int)y_dominant, (int)is_upward, sum_dy, 
                   avg_h_str, avg_l_str, (avg_h_str > 0 ? avg_l_str/avg_h_str : 0.0f),
                   s_h_fg, s_l_fg, (s_h_fg > 0 ? s_l_fg/s_h_fg : 0.0f), box_w, box_h);

            bool potential_fall = false;

            
            // Helper: Trend Check (High -> Low)
            auto checkTrend = [](const std::vector<float>& data, float high_thresh, float drop_ratio) -> bool {
                int len = data.size();
                int half = len / 2;
                float sum_high = 0, sum_low = 0;
                for(int k=0; k<half; ++k) sum_high += data[k];
                for(int k=half; k<len; ++k) sum_low += data[k];
                
                float avg_high = sum_high / half;
                float avg_low = sum_low / (len - half);
                
                return (avg_high > high_thresh && avg_low < avg_high * drop_ratio);
            };

            // Helper: Global FG Trend Check (High -> Low)
            auto checkFGTrend = [](const std::vector<int>& data) -> bool {
                int len = data.size();
                int half = len / 2;
                float sum_high = 0, sum_low = 0;
                for(int k=0; k<half; ++k) sum_high += data[k];
                for(int k=half; k<len; ++k) sum_low += data[k];
                return (sum_low < sum_high * 0.8f); // Default 80% drop
            };

            // Lower mom_high_thresh to 4.0
            // Lower mom_high_thresh to 4.0
            // float mom_high_thresh = 4.0f; // Relaxed from 6.0
            // float mom_drop_ratio = 0.8f; // Relaxed from 0.5
            // float fg_drop_ratio = 0.8f; // Relaxed from 0.75
            
            
            /* ============================================================
             * CASE 1-4: COMMENTED OUT - Replaced by Case 5
             * ============================================================
            if (y_dominant && !is_upward) {
                // --- CASE 1: Upward Momentum ---
                // 1-a. Consistency Check (Reject if Consistent)
                // Using Direction Variance from Object if available, or calc from history
                float dir_var = curr.direction_variance; // Existing logic computes this
                if (dir_var < 0.2f) { // Consistent -> Walking Away
                    // DEBUG_PRINT("[NewLogic] ID %d Rejected: Upward Consistent (Var %.2f)\n", curr.id, dir_var);
                    continue; 
                }
                
                // 1-b. Momentum Trend (High -> Low)
                // 1-c. FG Trend (High -> Low)
                if (checkTrend(hist_str, mom_high_thresh, mom_drop_ratio) && checkFGTrend(hist_fg)) {
                     
                     
                     // Get bounding box size for this object
                     int bbox_w, bbox_h, min_x, min_y, max_x, max_y;
                     getObjectBoundingBoxPixels(curr, pImpl->config.grid_cols, pImpl->config.grid_rows, 
                                                W, H, bbox_w, bbox_h, min_x, min_y, max_x, max_y);
                     DEBUG_PRINT("[Case1 BBox] ID %d: %dx%d pixels (min=%d,%d max=%d,%d)\n", 
                            curr.id, bbox_w, bbox_h, min_x, min_y, max_x, max_y);

                    if (bbox_w < 240 && bbox_h < 240) {
                        potential_fall = true;
                        fall_type = "Upward_Collapse";
                        case_num = 1;
                    }
                }
            } 
            else if (y_dominant && is_upward) {
                // --- CASE 2: Downward Momentum ---
                // 2-a. Momentum Trend (High -> Low)
                // 2-b. FG Trend (High -> Low)
                if (checkTrend(hist_str, mom_high_thresh, mom_drop_ratio) && checkFGTrend(hist_fg)) {
                     potential_fall = true;
                     fall_type = "Downward_Fall";
                     case_num = 2;
                }
                
                // --- CASE 3: Pixel-Dominant Trigger (Low Momentum / Sit / Roll) ---
                // If momentum is weak (e.g. 1.0 < str < 4.0) but FG Drop is HUGE (e.g. > 45%), trigger it.
                // Guard: Must NOT be moving Up (Walking Away). avgDy should be >= 0 or very slightly negative.
                if (!potential_fall) {
                    float strict_fg_ratio = 0.55f; // Require 45% drop
                    bool is_huge_fg_drop = false;
                    {
                        int len = hist_fg.size();
                        int half = len / 2;
                        float sum_high = 0, sum_low = 0;
                        for(int k=0; k<half; ++k) sum_high += hist_fg[k];
                        for(int k=half; k<len; ++k) sum_low += hist_fg[k];
                        if (sum_high > 100 && sum_low < sum_high * strict_fg_ratio) is_huge_fg_drop = true;
                    }

                    // Check if "Not Walking Away" (Y-momentum not significantly negative)
                    bool not_walking_away = (sum_dy > -5.0f); // Allow slight noise, but generally neutral or down.

                    if (is_huge_fg_drop && not_walking_away) {
                        // Check if ANY motion exists (don't trigger on static light switch)
                        bool has_some_motion = false;
                        float max_str = 0.0f;
                        for(float s : hist_str) if(s > 1.5f) { has_some_motion = true; } // Low threshold
                        
                        if (has_some_motion) {
                            potential_fall = true;
                            fall_type = "Pixel_Collapse";
                            case_num = 3;
                             DEBUG_PRINT("[NewLogic] Pixel-Dominant Trigger! ID %d. FG Drop Confirmed. (SumDy: %.1f)\n", curr.id, sum_dy);
                        }
                    }
                }
                
                // --- CASE 4: Sustained FG Decline (Peak-to-Current, Any Direction) ---
                // Data3 pattern: FG gradually declines over extended period
                // Strategy: Within 20-frame window, check if current FG dropped significantly from peak
                if (!potential_fall) {
                    DEBUG_PRINT("[C4_ENTRY] ID:%d entering Case 4 check\n", curr.id);
                    int len = hist_fg.size();
                    DEBUG_PRINT("[C4_DEBUG] ID:%d hist_fg.size=%d (need>=10)\n", curr.id, len);
                    if (len >= 10) {  // Need sufficient history
                        // Find peak in first 60% of window and current minimum in last 40%
                        int peak_search_end = (int)(len * 0.6f);
                        int recent_search_start = (int)(len * 0.6f);
                        
                        float peak_fg = 0;
                        float recent_sum = 0;
                        int recent_count = 0;
                        
                        for(int k=0; k < peak_search_end; ++k) {
                            if (hist_fg[k] > peak_fg) peak_fg = hist_fg[k];
                        }
                        
                        // Use AVERAGE (not minimum) to avoid 0-value problem
                        // Only count non-zero values
                        for(int k=recent_search_start; k < len; ++k) {
                            if (hist_fg[k] > 0) {
                                recent_sum += hist_fg[k];
                                recent_count++;
                            }
                        }
                        
                        float recent_avg_fg = (recent_count > 0) ? (recent_sum / recent_count) : 0.0f;
                        float drop_ratio = (peak_fg > 100 && recent_avg_fg > 0) ? ((peak_fg - recent_avg_fg) / peak_fg) : 0.0f;
                        
                        // DEBUG: Check thresholds
                        bool drop_ok = (drop_ratio >= 0.45f);
                        bool peak_ok = (peak_fg > 3000);
                        bool avg_ok = (recent_avg_fg > 2000);
                        
                        if (peak_ok && !drop_ok) {
                            DEBUG_PRINT("[C4_FAIL] ID:%d peak:%.0f avg:%.0f drop:%.1f%% (need>=45%%) FAILED DROP\\n", 
                                   curr.id, peak_fg, recent_avg_fg, drop_ratio * 100);
                        } else if (peak_ok && drop_ok && !avg_ok) {
                            DEBUG_PRINT("[C4_FAIL] ID:%d peak:%.0f avg:%.0f drop:%.1f%% FAILED AVG (need>2000)\\n", 
                                   curr.id, peak_fg, recent_avg_fg, drop_ratio * 100);
                        }
                        
                        // Trigger if:
                        // 1. Significant drop (>= 45%) - relaxed to catch data3
                        // 2. Peak was meaningful (> 3000) - lowered from 5000
                        // 3. Recent avg is NOT near zero (> 2000) - prevents "leaving scene" false positives
                        if (drop_ratio >= 0.45f && peak_fg >3000 && recent_avg_fg > 2000) {
                            // Additional guard: some movement
                            float avg_str = 0;
                            for(float s : hist_str) avg_str += s;
                            avg_str /= hist_str.size();
                            
                            if (avg_str > 1.0f) {
                                potential_fall = true;
                                fall_type = "Sustained_Decline";
                                case_num = 4;
                                DEBUG_PRINT("[NewLogic] Peak-to-Current FG Decline! ID %d peak:%.0f avg:%.0f drop:%.1f%%\n", 
                                       curr.id, peak_fg, recent_avg_fg, drop_ratio * 100);
                            }
                        }
                    }
                }
            }
            * ============================================================ */
            
            // --- CASE 5: Momentum Transition Detection (Two-Phase) ---
            // Phase 1: Wait for deceleration (momentum drops below threshold)
            // Phase 2: Observe 60 frames of sustained low momentum
            
            // Step 1: Calculate recent 3-frame momentum average
            int recent_window = std::min(3, (int)hist_str.size());
            if (recent_window > 0) {
                float recent_mom_sum = 0.0f;
                for (int k = hist_str.size() - recent_window; k < (int)hist_str.size(); ++k) {
                    recent_mom_sum += hist_str[k];
                }
                float recent_mom_avg = recent_mom_sum / recent_window;

                const float threshold1_base = 20.0f;  // Reduced from 20.0 to capture slow-starting falls
                float threshold1 = threshold1_base;
                const float decel_threshold = 4.0f;  // Deceleration complete threshold
                const float threshold2 = 11.0f;  // Relaxed from 9.5 to improve recall for slow transitions
                const int observation_frames = pImpl->observation_frame_limit; // Default 45; experiment runner can normalize by sampling stride.
                const int max_waiting_frames = 15;  // Max frames to wait for deceleration
                // Minimum moving-region size (pixels) required for a momentum peak to open a
                // Case5 observation window at all. Without this, a tiny motion blip (e.g. a
                // hand/head movement, far smaller than a person's silhouette) can cross
                // threshold1 and, if the person then simply stands still afterward (normal,
                // non-fall behavior), the "peak then 45 frames of stillness" pattern alone gets
                // read as a fall. Root-caused 2026-07-22 against Bug_Video/Fall_17/data4.gray
                // (a no-fall video): ID 1083 lingered near the bed-head/camera end for 280+
                // frames; the specific false trigger at frame 1565 traced back to a peak_mom
                // 21.16 sourced from only Area:884 px (0.25% of an 800x450 frame), vs. 11000-
                // 22000 px for that same object's other, non-triggering-a-false-positive peaks.
                // 3000 chosen by sweeping 800-12000 against all 18 Bug_Video/Fall_17 videos:
                // it's the largest value that costs zero recall (removes exactly this class of
                // small-blip false trigger); above ~3500-4000, real fall triggers start getting
                // rejected too and recall drops much faster than FP count improves.
                const int min_trigger_pixel_area = 3000;
                
                if (pImpl->config.enable_post_bed_exit_threshold)
                {
                    DEBUG_PRINT("[Case5] ID:%d Post-BedExit threshold enabled\n", curr.id);
                }

                // Refined Case 5 State Inheritance (Only from DEAD IDs)
                if (!pImpl->identity_a.enabled() && (!pImpl->observation_states.count(curr.id) || 
                    (!pImpl->observation_states[curr.id].is_active && !pImpl->observation_states[curr.id].waiting_for_deceleration))) 
                {
                    for (auto it = pImpl->observation_states.begin(); it != pImpl->observation_states.end(); ++it) {
                        // Ancestor MUST NOT be in the current frame's object list
                        bool is_ancestor_dead = (alive_ids.find(it->first) == alive_ids.end());
                        
                        if (is_ancestor_dead && (it->second.is_active || it->second.waiting_for_deceleration)) {
                            if (it->second.last_fg_valid) {
                                float dx = it->second.last_fg_cx - (curr.centerX + 0.5f);
                                float dy = it->second.last_fg_cy - (curr.centerY + 0.5f);
                                float dist_sq = dx*dx + dy*dy;
                                if (dist_sq < 9.0f) { // Within 3.0 grid blocks
                                    pImpl->observation_states[curr.id] = it->second;
                                    pImpl->observation_states[curr.id].object_id = curr.id;
                                    DEBUG_PRINT("[Case5-INHERIT] ID:%d inherits state from LOST ID:%d (Wait:%d, Obs:%d) dist=%.2f\n", 
                                           curr.id, it->first, it->second.frames_waiting, it->second.frames_observed, sqrtf(dist_sq));
                                    pImpl->observation_states.erase(it);
                                    break;
                                }
                            }
                        }
                    }
                }

                auto& state = pImpl->observation_states[curr.id];
                if(pImpl->safety.coast){auto& q=pImpl->safety.tracks[curr.id];
                    if((state.is_active||state.waiting_for_deceleration)&&(!q.born))q.born=frame.timestamp;
                    if((q.departed&&(state.is_active||state.waiting_for_deceleration))||(q.born&&frame.timestamp-q.born>30000)){
                        state.is_active=state.waiting_for_deceleration=false;state.frames_observed=0;state.momentum_samples.clear();q.born=0;
                        pImpl->safety.event(curr.id,q.departed?"cancel_support_lost":"cancel_observation_timeout");
                    }
                }

                // Apply post-bed-exit multiplier if enabled and counter active
                if (pImpl->config.enable_post_bed_exit_threshold && state.post_bed_exit_counter > 0) {
                    threshold1 = threshold1_base * pImpl->config.post_bed_exit_threshold_multiplier;
                    state.post_bed_exit_counter--;
                    DEBUG_PRINT("[Case5] ID:%d Post-BedExit threshold=%.2f (counter=%d)\n",
                           curr.id, threshold1, state.post_bed_exit_counter);
                }


                // Consume once, only after identity confirmation. Keep current momentum for
                // deceleration/observation; retained evidence only opens a fresh trigger.
                hermes_fall_policy::Evidence evidence;
                bool replay_trigger=false;
                auto retained=pImpl->retained_triggers.find(curr.id);
                if(retained!=pImpl->retained_triggers.end()) {
                    evidence=retained->second;
                    replay_trigger=evidence.valid(frame.timestamp) && !state.is_active &&
                        !state.waiting_for_deceleration && state.post_fall_counter==0 && pImpl->safety.measured(curr.id);
                    pImpl->retained_triggers.erase(retained);
                }
                const float trigger_momentum=replay_trigger?evidence.momentum:recent_mom_avg;
                // Step 2: Trigger on high momentum peak (or previously qualified evidence).
                if ((replay_trigger || recent_mom_avg >= threshold1) && pImpl->safety.measured(curr.id)) {
                    bool start_new_trigger = false;
                    // Reject peaks sourced from a too-small moving region -- see
                    // min_trigger_pixel_area comment above. Applied only to a FRESH trigger
                    // (Scenario A/C below); an already-active wait/observation for this ID is
                    // untouched by a single small-area frame passing through here.
                    // Area gate: block-local pixel_count (default) or whole-blob fg_area.
                    // Uses its OWN toggle (use_fg_area_trigger), NOT the still-lying one, so
                    // the trigger keeps rejecting tiny motion blips / inflated-fg_area remnants.
                    int trig_area_metric = pImpl->config.use_fg_area_trigger ? curr.fg_area : curr.pixel_count;
                    int trig_area_thresh = pImpl->config.use_fg_area_trigger ? pImpl->config.min_trigger_fg_area : min_trigger_pixel_area;
                    bool suppress_trigger = !replay_trigger && (trig_area_metric < trig_area_thresh);
                    if (suppress_trigger) {
                        DEBUG_PRINT("[Case5-AREA-REJECT] ID:%d peak_mom=%.2f but %s:%d < min %d, ignoring peak\n",
                               curr.id, recent_mom_avg,
                               pImpl->config.use_fg_area ? "fg_area" : "pixel_count",
                               trig_area_metric, trig_area_thresh);
                    }

                    // NEW: Edge Object Filter (REMOVED early suppression per USER request)
                    // We now allow triggers at the edge but validate at the END of observation.

                    if (!suppress_trigger) {
                        // Scenario A: First Trigger (Respect Persistence to avoid double detections)
                        if (!state.is_active && !state.waiting_for_deceleration && state.post_fall_counter == 0) {
                            start_new_trigger = true;
                        } 
                        // Scenario B: Re-Trigger during Wait (Extend Wait or Reset)
                        else if (state.waiting_for_deceleration) {
                            // If momentum keeps rising, just reset the wait counter
                            if (recent_mom_avg > state.peak_momentum) { // Need to track peak?
                                 // Just reset wait count to ensure we don't timeout mid-fall
                                 state.frames_waiting = 0;
                            }
                        }
                        // Scenario C: Re-Trigger during Observation (The "Walk then Fall" case)
                        else if (state.is_active) {
                            bool suppress_retrigger = false;
                            
                            // Scenario C-1: Suppressed Re-Trigger (Bounce/Struggle)
                            // If object is already being observed and is large, ignore new momentum spikes.
                            if (curr.pixel_count > 1000 && recent_mom_avg < threshold1*1.1) {
                                suppress_retrigger = true;
                            }
                            
                            if (suppress_retrigger) {
                                DEBUG_PRINT("[Case5] ID:%d Re-Trigger IGNORED (Fall in Progress - Obs:%d Area:%d Mom:%.2f)\n", 
                                       curr.id, state.frames_observed, curr.pixel_count, recent_mom_avg);
                            } else {
                                DEBUG_PRINT("[Case5-RESET] ID:%d RE-TRIGGER detected during observation (new peak=%.2f, Observed %d frames) - restarting logic.\n", 
                                       curr.id, recent_mom_avg, state.frames_observed);
                                pImpl->LogTrace(curr.id, pImpl->frame_idx, "RE-TRIGGER", recent_mom_avg, "New Impact during Obs");
                                start_new_trigger = true;
                            }
                        }
                    }

                    if (start_new_trigger) {
                        if(replay_trigger) pImpl->LogTrace(curr.id,pImpl->frame_idx,"TRIGGER_REPLAY",trigger_momentum,
                            "age_ms="+std::to_string(frame.timestamp-evidence.stamp)+" area="+std::to_string(evidence.area));
                        if(pImpl->safety.coast||pImpl->safety.confirm){auto&q=pImpl->safety.tracks[curr.id];q.born=frame.timestamp;q.observation_since=0;q.quiet_count=q.valid_count=0;q.pending_since=0;q.accepted=q.rejected=false;q.confirmation="none";}
                        // Enter waiting phase - wait for momentum to drop
                        state.waiting_for_deceleration = true;
                        state.is_active = false; // Reset observation if active
                        state.object_id = curr.id;
                        state.trigger_frame = pImpl->frame_idx;
                        state.frames_waiting = 0;
                        state.frames_observed = 0;
                        state.momentum_samples.clear();
                        state.proj_widths.clear();
                        state.proj_heights.clear();
                        state.proj_areas.clear();
                        state.fg_bbox_areas.clear(); // NEW
                        state.accumulated_bed_ratio = 0.0f; 
                        state.accumulated_bed_ratio_wait = 0.0f;
                        state.frames_observed_wait = 0;
                        state.peak_bed_ratio_wait = 0.0f; // Reset wait-phase bed ratio
                        state.edge_touch_frames_obs = 0; // NEW: Reset Edge Drop tracking
                        state.center_ever_in_bed = false; // RESET HERE (Confirmed fix for Fn after re-trigger)
                        state.has_matched_fg = false;    // RESET: New trigger, need new FG match
                        state.last_fg_valid = false;     // NEW: Force fresh FG search
                        state.last_fg_cx = -1.0f;
                        state.last_fg_cy = -1.0f;
                        state.flat_posture_frames = 0;
                        state.peak_momentum = threshold1;//recent_mom_avg; // NEW: Init peak
                        state.trigger_pixel_count = replay_trigger ? evidence.pixels : curr.pixel_count; // Qualified trigger area
                        state.accumulated_pixel_count = 0;
                        
                        DEBUG_PRINT("[Case5] ID:%d PEAK detected at frame %d (peak_mom=%.2f >= %.2f Area:%d) - waiting for deceleration\n", 
                               curr.id, pImpl->frame_idx, recent_mom_avg, threshold1, curr.pixel_count);
                        pImpl->LogTrace(curr.id, pImpl->frame_idx, "WAIT_START", trigger_momentum, "Peak Detected");
                        pImpl->LogTrace(curr.id, pImpl->frame_idx, "TRIGGER", trigger_momentum, "Qualified momentum peak");
                        #if ENABLE_DEBUG_FRAME_SAVE
                        save_debug_jpg("WaitPhase", curr);
                        #endif
                    }
                } // End of Case 5 Trigger Check

                // Step 3: Waiting phase - check if deceleration is complete
                if (state.waiting_for_deceleration && state.object_id == curr.id) 
                {
                    curr.is_in_observation_mode = true; // NEW: Flag for visualization
                    state.frames_waiting++;

                    if (state.frames_waiting > max_waiting_frames) {
                        DEBUG_PRINT("[Case5-ABORT] ID:%d WAIT phase timed out (limit:%d frames)\n", curr.id, max_waiting_frames);
                        pImpl->LogTrace(curr.id, pImpl->frame_idx, "WAIT_TIMEOUT", (float)state.frames_waiting, "Momentum never dropped");
                        #if ENABLE_DEBUG_FRAME_SAVE
                        save_debug_jpg("WaitPhase_Abort", curr);
                        #endif
                        state.waiting_for_deceleration = false;
                    }

                    // NEW: Draw BBox on debug mask if enabled
#if ENABLE_DEBUG_FRAME_SAVE
                    if (!pImpl->lastMaskData.empty()) 
                    {
                         int box_w, box_h, m1, m2, m3, m4;
                         getObjectBoundingBoxPixels(curr, pImpl->config.grid_cols, pImpl->config.grid_rows, 
                                                    pImpl->lastMaskW, pImpl->lastMaskH, box_w, box_h, m1, m2, m3, m4);
                         drawRectangleGray(pImpl->lastMaskData.data(), pImpl->lastMaskW, pImpl->lastMaskH, m1, m2, m3, m4, 255);
                        DEBUG_PRINT("curr.centerX, curr.centerY: %.1f, %.1f, curr.pixel_count: %d, curr.id: %d, curr.frame_idx: %d, m1, m2, m3, m4: %d, %d, %d, %d\n", curr.centerX, curr.centerY, curr.pixel_count, curr.id, pImpl->frame_idx, m1, m2, m3, m4);
                    }
#endif
                    
                    /*
                    // Track Rotation during High Momentum Phase
                    float cur_angle = calculateBlockAngle(curr, pImpl->config.grid_cols, pImpl->config.grid_rows, frame.width, frame.height);
                    state.angle_history.push_back(cur_angle);
                    
                    // Analyze Rotation (Rapid Consistent Change)
                    if (state.angle_history.size() >= 3 && !state.rotation_detected) {
                         float total_delta = 0.0f;
                         int consistency_count = 0;
                         int total_steps = 0;
                         
                         for (size_t k = 1; k < state.angle_history.size(); ++k) {
                             float delta = state.angle_history[k] - state.angle_history[k-1];
                             if (delta > 90.0f) delta -= 180.0f;
                             else if (delta < -90.0f) delta += 180.0f;
                             
                             total_delta += delta;
                             total_steps++;
                         }
                         
                         // Check Consistency (Majority direction matches Total direction)
                         for (size_t k = 1; k < state.angle_history.size(); ++k) {
                             float delta = state.angle_history[k] - state.angle_history[k-1];
                             if (delta > 90.0f) delta -= 180.0f;
                             else if (delta < -90.0f) delta += 180.0f;
                             
                             if (total_delta > 0 && delta > 0) consistency_count++;
                             else if (total_delta < 0 && delta < 0) consistency_count++;
                         }
                         
                         float consistency = (total_steps > 0) ? (float)consistency_count / total_steps : 0.0f;
                         
                         // Threshold: > 45 degrees rotation AND > 70% consistency
                         if (std::abs(total_delta) > 45.0f && consistency > 0.70f) {
                             state.rotation_detected = true;
                             DEBUG_PRINT("[Case5] ID:%d ROTATION DETECTED! Delta=%.1f Consistency=%.2f. (Head-First Fall Candidate)\n", 
                                    curr.id, total_delta, consistency);
                             pImpl->LogTrace(curr.id, pImpl->frame_idx, "ROTATION_DETECT", total_delta, "Rapid Consistent Rotation");
                         }
                    }
                    */
                    
                    // Check if momentum has dropped below deceleration threshold
                    if (pImpl->safety.decelerated(curr.id,curr.strength)) 
                    {
                        // Deceleration complete - start observation phase
                        state.waiting_for_deceleration = false;
                        state.is_active = true;
                        if(pImpl->safety.coast||pImpl->safety.confirm)pImpl->safety.tracks[curr.id].observation_since=frame.timestamp;
                        state.frames_observed = 0;
                        state.momentum_samples.clear();
                        state.proj_widths.clear();
                        state.proj_heights.clear();
                        state.proj_areas.clear();
                        state.fg_bbox_areas.clear(); // NEW
                        DEBUG_PRINT("[Case5] ID:%d DECELERATION complete at frame %d (curr_mom=%.2f < %.2f) - starting observation\n",  
                               curr.id, pImpl->frame_idx, curr.strength, decel_threshold);
                        pImpl->LogTrace(curr.id, pImpl->frame_idx, "OBS_START", recent_mom_avg, "Deceleration Complete");
                        #if ENABLE_DEBUG_FRAME_SAVE
                        save_debug_jpg("ObsStart", curr);
                        #endif
                    }

                    // TRACK HERE DURING WAIT
                    if (pImpl->hasBedMask) {
                        const unsigned char* bed_data = pImpl->bedMask.getData();
                        int BW = pImpl->bedMask.width();
                        int BH = pImpl->bedMask.height();
                        int cols = pImpl->config.grid_cols;

                        // Center check & All Blocks check for ever_in_bed
                        int cx = (int)((curr.centerX + 0.5f) * (frame.width / cols)); 
                        int cy = (int)((curr.centerY + 0.5f) * (frame.height / pImpl->config.grid_rows));
                        if (cx >= 0 && cx < BW && cy >= 0 && cy < BH) {
                            if (bed_data[cy * BW + cx] == 0) {
                                state.center_ever_in_bed = true;
                            }
                        }

                        // Track peak bed_ratio during wait phase (separate from observation)
                        int bed_blocks_wait = 0;
                        for (int blk_idx : curr.blocks) {
                            int r = blk_idx / cols;
                            int c = blk_idx % cols;
                            int px = c * (frame.width / cols) + (frame.width / cols) / 2;
                            int py = r * (frame.height / pImpl->config.grid_rows) + (frame.height / pImpl->config.grid_rows) / 2;
                            if (px >= 0 && px < BW && py >= 0 && py < BH) {
                                if (bed_data[py * BW + px] == 0) {
                                    bed_blocks_wait++;
                                    state.center_ever_in_bed = true; // Broaden: any block in bed sets flag
                                }
                            }
                        }
                        if (!curr.blocks.empty()) {
                            float ratio_wait = (float)bed_blocks_wait / curr.blocks.size();
                            state.accumulated_bed_ratio_wait += ratio_wait;
                            state.frames_observed_wait++;
                            // Track max bed_ratio during wait to use as additional signal
                            if (ratio_wait > state.peak_bed_ratio_wait) {
                                state.peak_bed_ratio_wait = ratio_wait;
                            }
                        }
                    }
                }

                // Step 4: Observation phase - collect momentum samples
                if (state.is_active && !state.waiting_for_deceleration && state.object_id == curr.id && pImpl->safety.eligible(curr.id)) 
                {
#if ENABLE_DEBUG_FRAME_SAVE
                    if (!pImpl->lastMaskData.empty()) {
                         int box_w, box_h, m1, m2, m3, m4;
                         getObjectBoundingBoxPixels(curr, pImpl->config.grid_cols, pImpl->config.grid_rows, 
                                                    pImpl->lastMaskW, pImpl->lastMaskH, box_w, box_h, m1, m2, m3, m4);
                         drawRectangleGray(pImpl->lastMaskData.data(), pImpl->lastMaskW, pImpl->lastMaskH, m1, m2, m3, m4, 255);
                    }
#endif


                    curr.is_in_observation_mode = true; // NEW: Flag for visualization
                    pImpl->LogTrace(curr.id, pImpl->frame_idx, "OBS_SAMPLE", curr.strength, "blocks="+std::to_string(curr.blocks.size())+" coasting="+std::to_string(curr.is_coasting)+" cx="+std::to_string(curr.centerX)+" cy="+std::to_string(curr.centerY));
                    if(pImpl->safety.measured(curr.id))state.momentum_samples.push_back(curr.strength);
                    if(pImpl->safety.coast){auto&q=pImpl->safety.tracks[curr.id];if(q.measured)++q.valid_count;else ++q.quiet_count;}
                    state.frames_observed++;
                    state.accumulated_pixel_count += curr.pixel_count; // NEW: Accumulate Area
                    DEBUG_PRINT("[Case5] ID:%d Observation frame %d (curr_mom=%.2f). Total frames: %d\n",  
                           curr.id, pImpl->frame_idx, curr.strength, state.frames_observed);
                    // Step 4.0: Aspect Ratio Check (Flat Posture)
                    int box_w = 0, box_h = 0, m1, m2, m3, m4;
                    getObjectBoundingBoxPixels(curr, pImpl->config.grid_cols, pImpl->config.grid_rows, frame.width, frame.height, box_w, box_h, m1, m2, m3, m4);
                    if (box_h > 0) {
                        float aspect_ratio = (float)box_w / box_h;
                        if (aspect_ratio > 1.0f) {
                            state.flat_posture_frames++;
                        }
                    }

                    // NEW: Calculate Projection Points for Visualization (Every Frame in Observation)
                    {
                         float blk_w = (float)frame.width / pImpl->config.grid_cols;
                         
                         // Use Center X (converted to pixels) and Top/Bottom Y (pixels)
                         float top_u = (curr.centerX + 0.5f) * blk_w; 
                         float top_v = (float)m2; // Min Y
                         float bot_u = (curr.centerX + 0.5f) * blk_w;
                         float bot_v = (float)m4; // Max Y
                         
                         float tx, ty, bx, by;
                         projectPoint(top_u, top_v, pImpl->homography_matrix, tx, ty);
                         projectPoint(bot_u, bot_v, pImpl->homography_matrix, bx, by);
                         curr.proj_top_x = tx;
                         curr.proj_top_y = ty;
                         curr.proj_bot_x = bx;
                         curr.proj_bot_y = by;
                         curr.img_top_x = top_u;
                         curr.img_top_y = top_v;
                         curr.img_bot_x = bot_u;
                         curr.img_bot_y = bot_v;
                         curr.has_projection = true;
                         
                         // DEBUG: Verify Projection is set
                         // DEBUG_PRINT("[DEBUG-PROJ] F:%d ID:%d Set Proj: Top(%.1f, %.1f) Bot(%.1f, %.1f)\n", 
                         //        pImpl->frame_idx, curr.id, tx, ty, bx, by);
                    }

                    // Step 4.0b: Bed Ratio Accumulation
                    // Calculate ratio of blocks in bed
                    // Match to valid FG object using Centroid Distance
                    if (pImpl->hasBedMask) {
                        int bed_blocks = 0;
                        // int blk_w = pImpl->config.block_size; // Assuming square blocks approx for center
                        int cols = pImpl->config.grid_cols;
                        const unsigned char* bed_data = pImpl->bedMask.getData();
                        int W = pImpl->bedMask.width();
                        int H = pImpl->bedMask.height();
                        
                        for (int blk_idx : curr.blocks) {
                            int r = blk_idx / cols;
                            int c = blk_idx % cols;
                            int px = c * (frame.width / cols) + (frame.width / cols) / 2;
                            int py = r * (frame.height / pImpl->config.grid_rows) + (frame.height / pImpl->config.grid_rows) / 2;
                            
                            if (px >= 0 && px < W && py >= 0 && py < H) {
                                if (bed_data[py * W + px] == 0) { // 0 is Inside Bed
                                    bed_blocks++;
                                    state.center_ever_in_bed = true; // Broaden: any block in bed sets flag
                                }
                            }
                        }
                        if (!curr.blocks.empty()) {
                            float ratio = (float)bed_blocks / curr.blocks.size();
                            state.accumulated_bed_ratio += ratio;
                        }

                        // NEW: Per-frame Center Check for center_ever_in_bed
                        int cx = (int)((curr.centerX + 0.5f) * (frame.width / pImpl->config.grid_cols)); 
                        int cy = (int)((curr.centerY + 0.5f) * (frame.height / pImpl->config.grid_rows));
                        if (cx >= 0 && cx < W && cy >= 0 && cy < H) {
                            if (bed_data[cy * W + cx] == 0) {
                                state.center_ever_in_bed = true;
                            }
                        }
                    }

                    // Step 4.1: Continuous Perspective Check (Accumulate stats)
                    if (true) { // Run every frame to ensure matched_fg_obj_id is always fresh
                         // Every frame is fine, find_objects_optimized is already called.
                         
                         // --- Matching Strategy: Find closest FullFrameObject ---
                         int matched_full_frame_idx = pImpl->identity_a.enabled()
                             ? pImpl->identity_a.matched(curr.id, pImpl->full_frame_objects) : -1;

                         if (!pImpl->full_frame_objects.empty()) {
                            // Calculate scaling factors (Pixels per Block)
                            float blk_w = (float)frame.width / pImpl->config.grid_cols;
                            float blk_h = (float)frame.height / pImpl->config.grid_rows;
                            
                            if (!pImpl->identity_a.enabled()) {
                            // Find matching object in full_frame_objects
                            // Compare in BLOCK coordinates
                            float min_dist = 999999.0f;
                            int best_idx = -1;
                            
                            // (Inner loop logic continues...)
                             // large_enough_motion: used ONLY to guard updating last_fg position.
                             // Always run the search loop so FG matching works even when motion blocks drop to 0
                             // (e.g. person lying still after a fall).
                             bool large_enough_motion = (curr.blocks.size() >= 3);

                            // Relaxed distance threshold: 3.0 blocks (9.0)
                            float search_cx = curr.centerX + 0.5f;
                            float search_cy = curr.centerY + 0.5f;

                            // Simplified Search Center Selection (Removing Jump Protection)
                            if (!large_enough_motion && state.has_matched_fg) {
                                // Only use last_fg if motion is too low and we've matched at least once
                                search_cx = state.last_fg_cx;
                                search_cy = state.last_fg_cy;
                            } else {
                                // Default: Directly trust the current motion center
                                search_cx = curr.centerX + 0.5f;
                                search_cy = curr.centerY + 0.5f;
                            }

                            best_idx = -1;
                            min_dist = 999999.0f;
                            for (size_t i = 0; i < pImpl->full_frame_objects.size(); ++i) {
                                if (pImpl->full_frame_objects[i].pixels.size() < 100) continue;
                                float fg_blk_cx = pImpl->full_frame_objects[i].cx / blk_w;
                                float fg_blk_cy = pImpl->full_frame_objects[i].cy / blk_h;
                                float dx = fg_blk_cx - search_cx;
                                float dy = fg_blk_cy - search_cy;
                                float dist = dx*dx + dy*dy;
                                
                                // Detailed Diagnostic Log
                                DEBUG_PRINT("[Match-Loop] ID:%d FG:%zu Area:%zu Dist:%.2f (FG:%.2f,%.2f vs Search:%.2f,%.2f)\n", 
                                       curr.id, i, pImpl->full_frame_objects[i].pixels.size(), dist, fg_blk_cx, fg_blk_cy, search_cx, search_cy);

                                if (dist < min_dist) {
                                    min_dist = dist;
                                    best_idx = (int)i;
                                }
                            }

                            if (best_idx >= 0 && min_dist < 9.0f) 
                            {  // Reverted to 9.0f (3 blocks)
                                // Standard Match Success
                                auto& fg_obj = pImpl->full_frame_objects[best_idx];
                                matched_full_frame_idx = best_idx;
                                state.has_matched_fg = true; // MARK SUCCESS
                                DEBUG_PRINT("[Case5-Match] SUCCESS ID:%d matched FG Object %d (Dist: %.2f)\n", curr.id, fg_obj.id, min_dist);
                                
                                // Continuous FG Position Tracking
                                float new_cx = fg_obj.cx / blk_w;
                                float new_cy = fg_obj.cy / blk_h;
                                if (state.last_fg_valid) {
                                    float fg_jump = std::pow(new_cx - state.last_fg_cx, 2) + std::pow(new_cy - state.last_fg_cy, 2);
                                    if (fg_jump > 1.0f) {
                                        DEBUG_PRINT("[Case5-Match] FG Position Update (ID:%d Shift:%.1f). New Pos: (%.1f, %.1f)\n", curr.id, fg_jump, new_cx, new_cy);
                                    }
                                }
                                state.last_fg_cx = new_cx;
                                state.last_fg_cy = new_cy;
                                state.last_fg_valid = true;

                                curr.matched_fg_obj_id = fg_obj.id; 
                                curr.matched_fg_dist = min_dist;    
                            } else if (state.last_fg_valid) { // Standard Recovery
                                // Match Failed, but we have a last known position.
                                // Search near Last Known Position
                                float rec_min_dist = 999999.0f;
                                int rec_best_idx = -1;
                                
                                for (size_t i = 0; i < pImpl->full_frame_objects.size(); ++i) 
                                {
                                    if (pImpl->full_frame_objects[i].pixels.size() < 100) continue; 
                                    
                                    float fg_blk_cx = pImpl->full_frame_objects[i].cx / blk_w;
                                    float fg_blk_cy = pImpl->full_frame_objects[i].cy / blk_h;
                                    
                                    float dx = fg_blk_cx - state.last_fg_cx;
                                    float dy = fg_blk_cy - state.last_fg_cy;
                                    float dist = dx*dx + dy*dy;
                                    
                                    if (dist < rec_min_dist) {
                                        rec_min_dist = dist;
                                        rec_best_idx = (int)i;
                                    }
                                }
                                
                                if (rec_best_idx >= 0 && rec_min_dist < 9.0f) { // Reverted to 9.0f
                                    // Recovered!
                                    best_idx = rec_best_idx;
                                    auto& fg_obj = pImpl->full_frame_objects[best_idx];
                                    matched_full_frame_idx = best_idx;
                                    
                                    // Update Tracking State (Follow the FG object)
                                    float new_cx = fg_obj.cx / blk_w;
                                    float new_cy = fg_obj.cy / blk_h;
                                    if (state.last_fg_valid) {
                                        float fg_jump = std::pow(new_cx - state.last_fg_cx, 2) + std::pow(new_cy - state.last_fg_cy, 2);
                                        if (fg_jump > 1.0f) {
                                            DEBUG_PRINT("[Case5-Recovery] FG Jump Alert (ID:%d Dist:%.1f). Recovered at distance.\n", curr.id, fg_jump);
                                        }
                                    }
                                    state.last_fg_cx = new_cx;
                                    state.last_fg_cy = new_cy;
                                    
                                    curr.matched_fg_obj_id = fg_obj.id;
                                    curr.matched_fg_dist = rec_min_dist;
                                    
                                    DEBUG_PRINT("[Case5-Recover] SUCCESS ID:%d matched FG Object %d via LastPos (Dist: %.2f)\n", curr.id, fg_obj.id, rec_min_dist);
                                } else {
                                    DEBUG_PRINT("[Case5-Match] RECOVERY FAIL ID:%d. Nearest FG (>100 area) is Dist: %.2f (Threshold: 9.0)\n", curr.id, rec_min_dist);
                                }
                            } 
                            //else if (jump_detected) {
                            //    DEBUG_PRINT("[Case5-Match] JUMP FAIL ID:%d. Jump detected but no FG (>100 area) near LastPos (%.1f,%.1f)\n", curr.id, search_cx, search_cy);
                            //}

                            } // Legacy nearest-FG search; A uses the maintained ownership.
                            if (pImpl->identity_a.enabled() && matched_full_frame_idx >= 0) {
                                const auto& fg = pImpl->full_frame_objects[matched_full_frame_idx];
                                curr.matched_fg_obj_id = fg.id;
                                curr.matched_fg_dist = 0;
                                state.has_matched_fg = state.last_fg_valid = true;
                                state.last_fg_cx = fg.cx / blk_w;
                                state.last_fg_cy = fg.cy / blk_h;
                            }
                            if (matched_full_frame_idx != -1) {
                                auto& fg_obj = pImpl->full_frame_objects[matched_full_frame_idx];
                                
                                float p_width = 0.0f;
                                float p_height = 0.0f;
                                float p_area = 0.0f;
                                
                                // We use the max/min x/y of the raw pixel object
                                // perf(C1): bbox already computed at blob detection; the old
                                // per-pixel scan produced exactly these min/max values.
                                int fmin_x = fg_obj.min_x, fmax_x = fg_obj.max_x;
                                int fmin_y = fg_obj.min_y, fmax_y = fg_obj.max_y;
#if ENABLE_DEBUG_FRAME_SAVE
                                if (!pImpl->lastMaskData.empty()) 
                                {
                                    // 1. Draw Matching Pixels with gray 100
                                    for (int p_idx : fg_obj.pixels) {
                                        if (p_idx >= 0 && (size_t)p_idx < pImpl->lastMaskData.size()) {
                                            pImpl->lastMaskData[p_idx] = 100;
                                        }
                                    }
                                    // 2. Draw BBox with gray 100
                                    drawRectangleGray(pImpl->lastMaskData.data(), pImpl->lastMaskW, pImpl->lastMaskH, fmin_x, fmin_y, fmax_x, fmax_y, 100);
                                }
#endif
                                if (pImpl->has_homography) {
                                    
                                    if (!fg_obj.pixels.empty()) {
                                        // Project Top-Center and Bottom-Center
                                        float top_u = fg_obj.cx; float top_v = fmin_y;
                                        float bot_u = fg_obj.cx; float bot_v = fmax_y;
                                        float tx, ty, bx, by;
                                        projectPoint(top_u, top_v, pImpl->homography_matrix, tx, ty);
                                        projectPoint(bot_u, bot_v, pImpl->homography_matrix, bx, by);
                                        p_height = std::sqrt((tx-bx)*(tx-bx) + (ty-by)*(ty-by));
                                        
                                        if (pImpl->config.projection_use_foreground) {
                                            curr.proj_top_x = tx;
                                            curr.proj_top_y = ty;
                                            curr.proj_bot_x = bx;
                                            curr.proj_bot_y = by;
                                            curr.img_top_x = top_u;
                                            curr.img_top_y = top_v;
                                            curr.img_bot_x = bot_u;
                                            curr.img_bot_y = bot_v;
                                            curr.has_projection = true;
                                        }
                                        
                                        // Project Left-Center and Right-Center
                                        float left_u = fmin_x; float left_v = fg_obj.cy;
                                        float right_u = fmax_x; float right_v = fg_obj.cy;
                                        float lx, ly, rx, ry;
                                        projectPoint(left_u, left_v, pImpl->homography_matrix, lx, ly);
                                        projectPoint(right_u, right_v, pImpl->homography_matrix, rx, ry);
                                        p_width = std::sqrt((lx-rx)*(lx-rx) + (ly-ry)*(ly-ry));
                                        
                                        p_area = p_width * p_height;
                                    }
                                }

                                // NEW: Edge Drop Filter Check
                                // If the Foreground Bounding Box touches the frame edge (0 or w-1/h-1), count it.
                                const auto bottom=hermes_fall_policy::bottomOccupancy(fg_obj.pixels,
                                    frame.width,frame.height,edge_threshold);
                                const bool other_edge=fmin_x <= edge_threshold ||
                                    fmax_x >= frame.width-1-edge_threshold || fmin_y <= edge_threshold;
                                if(other_edge || bottom.majority()) ++state.edge_touch_frames_obs;
                                if(pImpl->diagnostic_trace.is_open())
                                    pImpl->LogTrace(curr.id,pImpl->frame_idx,"EDGE_BOTTOM_SAMPLE",bottom.ratio(),
                                        "bottom_pixels="+std::to_string(bottom.bottom)+" total_pixels="+std::to_string(bottom.total)+
                                        " other_edge="+std::to_string(other_edge)+" history="+std::to_string(state.edge_touch_frames_obs));

                                // Store in Observation State for average/median calculation at the end
                                state.proj_heights.push_back(p_height);
                                state.proj_widths.push_back(p_width);
                                state.proj_areas.push_back(p_area);
                                if(pImpl->diagnostic_trace.is_open())
                                    pImpl->LogTrace(curr.id, pImpl->frame_idx, "PROJ_SAMPLE", p_area,
                                        "fg_id="+std::to_string(fg_obj.id)+" width="+std::to_string(p_width)+" height="+std::to_string(p_height)+
                                        "observed="+std::to_string(state.frames_observed)+" samples="+std::to_string(state.proj_areas.size()));

                                // NEW: True BBox Area of fg_obj
                                float fg_bbox_area = (fmax_x - fmin_x + 1) * (fmax_y - fmin_y + 1);
                                state.fg_bbox_areas.push_back(fg_bbox_area);

                                // DEBUG PRINT
                                if (state.frames_observed % 10 == 0) {
                                     DEBUG_PRINT("[Case5-Size] ID:%d Proj_W:%.1f Proj_H:%.1f Area:%.1f (Pixels:%zu)\n", 
                                            curr.id, p_width, p_height, p_area, fg_obj.pixels.size());
                                }
                            }
                        }

                        if (matched_full_frame_idx >= 0) {
                            const auto& diagnostic_fg=pImpl->full_frame_objects[matched_full_frame_idx];
                            if(pImpl->safety.trace)pImpl->safety.associations[curr.id]=diagnostic_fg.id;
                            if(pImpl->safety.confirm){
                                hermes_safety::Box b{float(W),float(H),0,0,0};
                                for(int p:diagnostic_fg.pixels){b.x1=std::min(b.x1,float(p%W));b.y1=std::min(b.y1,float(p/W));b.x2=std::max(b.x2,float(p%W+1));b.y2=std::max(b.y2,float(p/W+1));}
                                auto&q=pImpl->safety.tracks[curr.id];q.fg_box=b;q.fg_stamp=frame.timestamp;
                            }
                            pImpl->LogTrace(curr.id,pImpl->frame_idx,"FG_ASSOC",diagnostic_fg.id,"cx="+std::to_string(diagnostic_fg.cx)+" cy="+std::to_string(diagnostic_fg.cy)+" pixels="+std::to_string(diagnostic_fg.pixels.size()));
                        }
                        // NEW: Unmatched FG Abort Logic (Only in Observation Phase)
                        if (state.is_active) {
                            if (matched_full_frame_idx == -1) {
                                state.unmatched_fg_frames++;
                                // Threshold for aborting: e.g. 15 frames continuous failure in matching FG
                                if (state.unmatched_fg_frames > 15) {
                                    DEBUG_PRINT("[Case5-ABORT] ID:%d Aborted due to missing FG object (%d frames)\n", curr.id, state.unmatched_fg_frames);
                                    pImpl->LogTrace(curr.id, pImpl->frame_idx, "FG_ABORT", (float)state.unmatched_fg_frames, "Lost FG during Observation");
                                    state.waiting_for_deceleration = false;
                                    state.is_active = false;
                                    state.unmatched_fg_frames = 0;
                                    // Reset state properly to bypass the end of Case 5 evaluations
                                    state.frames_observed = 0;
                                    state.momentum_samples.clear();
                                }
                            } else {
                                state.unmatched_fg_frames = 0; // Reset upon successful match
                            }
                        }
                    }

                    // Step 4.2: After observation_frames, evaluate
                    if (state.frames_observed >= observation_frames) 
                    {
                        
                        float obs_mom_sum = 0.0f;
                        float obs_min_mom = 999.0f;
                        float obs_max_mom = -1.0f;
                        
                        for (float m : state.momentum_samples) {
                            obs_mom_sum += m;
                            if(m < obs_min_mom) obs_min_mom = m;
                            if(m > obs_max_mom) obs_max_mom = m;
                        }
                        float obs_mom_avg = state.momentum_samples.empty() ? std::numeric_limits<float>::quiet_NaN() : obs_mom_sum / state.momentum_samples.size(); // No measured mean for image-only quiet evidence.
                        DEBUG_PRINT("[Case5] ID:%d Observation complete at frame %d (frames_observed=%d), obs_mom_avg=%.1f, obs_min_mom=%.1f, obs_max_mom=%.1f. Evaluating...",  
                               curr.id, pImpl->frame_idx, state.frames_observed, obs_mom_avg, obs_min_mom, obs_max_mom);
                        // Adaptive Threshold based on Posture
                        float current_threshold2 = threshold2;
                        bool is_flat_posture = (state.flat_posture_frames > (state.frames_observed * 0.5f));
                        
                        if (is_flat_posture) {
                            current_threshold2 = 11.0f; // Relaxed threshold for struggling/seizure (high momentum but lying down)
                            DEBUG_PRINT("[Case5-DEBUG] ID:%d ADAPTIVE THRESHOLD: Flat Ratio=%.2f (>0.5) (Flat: %d/%d) -> Threshold=11.0\n",
                                   curr.id, (float)state.flat_posture_frames/state.frames_observed, state.flat_posture_frames, state.frames_observed);
                        }
                        
                        if ((!state.momentum_samples.empty() && obs_mom_avg < current_threshold2) || (pImpl->safety.coast && state.momentum_samples.empty() && pImpl->safety.tracks[curr.id].quiet_count >= observation_frames)) {
                            
                            // Bed Filter Check
                            bool is_bed_event = false;
                            float avg_bed_ratio = 0.0f;
                            int center_in_bed_flag = 0;

                            if (pImpl->hasBedMask) {
                                float avg_obs = state.frames_observed > 0 ? state.accumulated_bed_ratio / state.frames_observed : 0.0f;
                                float avg_wait = state.frames_observed_wait > 0 ? state.accumulated_bed_ratio_wait / state.frames_observed_wait : 0.0f;
                                
                                DEBUG_PRINT("[Case5-BED-DEBUG] ID:%d F:%d EverInBed:%d AvgObs:%.3f AvgWait:%.3f PeakWait:%.3f\n", 
                                       curr.id, pImpl->frame_idx, state.center_ever_in_bed, avg_obs, avg_wait, state.peak_bed_ratio_wait);
                                
                                // Check Center
                                int cx = -1;
                                int cy = -1;
                                if (curr.matched_fg_obj_id != -1) 
                                {
                                    for (const auto& f_obj : pImpl->full_frame_objects) 
                                    {
                                        if (f_obj.id == curr.matched_fg_obj_id) 
                                        {
                                            cx = (int)f_obj.cx; cy = (int)f_obj.cy; break; 
                                        } 
                                    }
                                }
                                if (cx == -1) {
                                    // Float division: integer W/cols drifts when cols doesn't divide W
                                    cx = (int)(curr.centerX * ((float)frame.width / pImpl->config.grid_cols));
                                    cy = (int)(curr.centerY * ((float)frame.height / pImpl->config.grid_rows));
                                }
                                if (cx >= 0 && cx < pImpl->bedMask.width() && cy >= 0 && cy < pImpl->bedMask.height()) {
                                    if (pImpl->bedMask.getData()[cy * pImpl->bedMask.width() + cx] == 0) {
                                        center_in_bed_flag = 1;
                                        state.center_ever_in_bed = true;
                                    }
                                }
                                
                                bool reject_bed = (center_in_bed_flag);// || state.center_ever_in_bed || avg_obs > pImpl->config.bed_pixel_ratio_threshold);
                                DEBUG_PRINT("[Case5-DEBUG] ID:%d reject_bed=%d, center_in_bed_flag=%d, state.center_ever_in_bed=%d, avg_obs=%.2f, pImpl->config.bed_pixel_ratio_threshold=%.2f\n", 
                                       curr.id, reject_bed, center_in_bed_flag, state.center_ever_in_bed, avg_obs, pImpl->config.bed_pixel_ratio_threshold);
                                if (reject_bed) {
                                    bool confirm_bed = true;
                                    float min_confirm = std::min(0.05f, pImpl->config.bed_pixel_ratio_threshold);

                                    // REFINED Evaluation: 
                                    // A true bed activity usually stays on bed across both wait and observation phases.
                                    // We require BOTH phases to have significant occupancy to reject as a bed event.
                                    // effective_ratio = min of the two averages.
                                    float effective_ratio = std::min(avg_obs, avg_wait > 0 ? avg_wait : avg_obs);

                                    if ((center_in_bed_flag || state.center_ever_in_bed) && effective_ratio < min_confirm) {
                                        confirm_bed = false; // Person fell OFF or was just adjacent
                                    }
                                    
                                    if (confirm_bed) {
                                        is_bed_event = true;
                                        DEBUG_PRINT("[Case5] ID:%d Rejected: Bed Event (Center:%d, Ever:%d, AvgObs:%.2f, AvgWait:%.2f, PeakWait:%.2f, Thresh:%.2f)\n", 
                                                curr.id, center_in_bed_flag, state.center_ever_in_bed, avg_obs, avg_wait, state.peak_bed_ratio_wait, pImpl->config.bed_pixel_ratio_threshold);
                                        pImpl->LogTrace(curr.id, pImpl->frame_idx, "FILTER_BED", avg_obs, "Bed Region Reject");
                                    }
                                }
                            }

                            // NEW: Projected Size & Object Verification
                            bool is_fall_case5 = false;
                            
                            if (!is_bed_event && pImpl->has_homography) 
                            {
                                // Calculate median values over observation period for stability
                                auto get_median = [](std::vector<float>& vec) {
                                    if (vec.empty()) return 0.0f;
                                    std::vector<float> sorted = vec;
                                    std::sort(sorted.begin(), sorted.end());
                                    return sorted[sorted.size()/2];
                                };
                                
                                float med_w = get_median(state.proj_widths);
                                float med_h = get_median(state.proj_heights);
                                float med_area = get_median(state.proj_areas);
                                float med_ratio = (med_h > 0.001f) ? (med_w / med_h) : 0.0f;
                                if(pImpl->diagnostic_trace.is_open()) {
                                    double area_sum = 0.0;
                                    float area_max = 0.0f;
                                    for(float area : state.proj_areas) { area_sum += area; area_max = std::max(area_max, area); }
                                    double area_mean = state.proj_areas.empty() ? 0.0 : area_sum / state.proj_areas.size();
                                    pImpl->LogTrace(curr.id, pImpl->frame_idx, "PROJ_FINAL",
                                        state.proj_areas.empty() ? 0.0f : state.proj_areas.back(),
                                        "mean_area="+std::to_string(area_mean)+"|median_area="+std::to_string(med_area)+"|max_area="+std::to_string(area_max)+
                                        "|median_width="+std::to_string(med_w)+"|median_height="+std::to_string(med_h)+
                                        "|samples="+std::to_string(state.proj_areas.size())+"|observed="+std::to_string(state.frames_observed));
                                }
                                
                                DEBUG_PRINT("[Case5-EVAL] ID:%d Median W:%.1f H:%.1f Ratio:%.2f Area:%.1f\n", curr.id, med_w, med_h, med_ratio, med_area);
                                
                                // Physical Dimensions Check
                                // Thresholds:
                                // Fall typically has large area ( lying flat covers floor space )
                                // Height will be smaller when lying compared to standing.
                                // Width might be larger if falling parallel to camera.
                                
                                // === SIMPLIFIED AREA-BASED FALL DETECTION ===
                                // Key insight: When fallen and lying on floor, area is 3K-26K cm².
                                // Walking/standing projects large phantom area (19K-37K) due to head projection.
                                // Extreme falls towards camera produce 36K-56K.
                                //
                                // Thresholds:
                                float MIN_FALL_AREA = 2000.0f;     // Min area to be a person (not noise)
                                float MAX_FALL_AREA = 26000.0f;    // Increased from 26K to avoid rejections of slightly larger projections
                                float MAX_FALL_AREA_FINAL = 30000.0f;
                                float EXTREME_FALL_AREA = 40000.0f; // > 40K: extreme fall towards camera

                                if (med_area >= MIN_FALL_AREA && med_area <= MAX_FALL_AREA) 
                                {
                                    float cur_area = state.proj_areas.empty() ? 0.0f : state.proj_areas.back();
                                    
                                    if (cur_area > MAX_FALL_AREA_FINAL) {
                                        // Guard: Even if median area is OK, the current frame's area is too large (likely walking upright)
                                        is_fall_case5 = false;
                                        DEBUG_PRINT("[Case5_Fall_Final] ID:%d REJECTED FALL (MedArea OK:%.1f but CurArea:%.1f > %.0f)\n", 
                                                curr.id, med_area, cur_area, MAX_FALL_AREA);
                                        pImpl->LogTrace(curr.id, pImpl->frame_idx, "PROJ_REJECT_CUR", cur_area, "Current Area too large");
                                    } else {
                                        // Area in "lying down" range -> Fall
                                        is_fall_case5 = true;
                                        DEBUG_PRINT("[Case5_Fall_Final] ID:%d DETECTED FALL (MedArea:%.1f in [%.0f, %.0f], CurArea:%.1f)\n",
                                               curr.id, med_area, MIN_FALL_AREA, MAX_FALL_AREA, cur_area);
                                        pImpl->LogTrace(curr.id, pImpl->frame_idx, "PROJ_FALL", med_area, "Area in Fall Range");
                                    }
                                } 
                                // else if (med_area > EXTREME_FALL_AREA && med_ratio > 0.45f) 
                                // {
                                //     // Extreme fall towards camera (wide shape, very large area)
                                //     is_fall = true;
                                //     case_num = 6; // User requested Case 6 for extreme area
                                //     state.last_case_num = 6;
                                //     float cur_area = state.proj_areas.empty() ? 0.0f : state.proj_areas.back();
                                //     DEBUG_PRINT("[Case5] ID:%d DETECTED FALL (Case 6 Extreme Area:%.1f Ratio:%.2f, CurArea:%.1f)\n",
                                //            curr.id, med_area, med_ratio, cur_area);
                                //     pImpl->LogTrace(curr.id, pImpl->frame_idx, "PROJ_FALL_AREA", med_area, "Extreme Fall Towards Camera");
                                // } 
                                else 
                                {
                                    // Area too large (walking projection) or too small (noise)
                                    is_fall = false;
                                    float cur_area = state.proj_areas.empty() ? 0.0f : state.proj_areas.back();
                                    DEBUG_PRINT("[Case5] ID:%d REJECTED FALL (MedArea:%.1f outside range, Ratio:%.2f H:%.1f, CurArea:%.1f)\n",
                                           curr.id, med_area, med_ratio, med_h, cur_area);
                                    pImpl->LogTrace(curr.id, pImpl->frame_idx, "PROJ_REJECT", med_area, "Area Out of Range");
                                }

                                // --- High-and-narrow upright-person filter -----------------------
                                // A candidate whose centroid sits high in the frame (the far / bed-
                                // foot end, where perspective compresses a standing or bending person
                                // into a fall-range projected area) AND whose projected shape is tall-
                                // and-narrow (aspect W/H below ~0.55) is an upright person, not a flat
                                // fallen body. Tuned 2026-07-27 against Bug_Video/Fall_17 data4~17:
                                // both data4 false triggers evaluated to (centroid_row 3.9 / 4.2,
                                // ratio 0.48); the only two REAL falls in that same high band --
                                // data17 f409 (ratio 1.64) and data16 f565 (ratio 0.69) -- are wide/
                                // flat and pass, and every other real fall in the set has centroid_row
                                // >= 4.8 so the row gate never touches it. Net effect on that set:
                                // removes data4's 2 FP at zero recall cost.
                                if (is_fall_case5) {
                                    const float kHighRowThresh = 4.5f;  // rows above this = upper/far region
                                    const float kMinFlatRatio  = 0.55f; // require wide/flat shape up there
                                    float obs_cy_grid = curr.centerY;   // grid-row centroid (0..grid_rows)
                                    if (curr.matched_fg_obj_id != -1) {
                                        for (const auto& f_obj : pImpl->full_frame_objects) {
                                            if (f_obj.id == curr.matched_fg_obj_id) {
                                                obs_cy_grid = f_obj.cy / ((float)frame.height / pImpl->config.grid_rows);
                                                break;
                                            }
                                        }
                                    } else if (state.last_fg_cx > 0) {
                                        obs_cy_grid = state.last_fg_cy / ((float)frame.height / pImpl->config.grid_rows);
                                    }
                                    if (obs_cy_grid < kHighRowThresh && med_ratio > 0.001f && med_ratio < kMinFlatRatio) {
                                        is_fall_case5 = false;
                                        DEBUG_PRINT("[Case5_HighNarrow_REJECT] ID:%d Suppressed: upright person high in frame (cy_row:%.2f < %.2f, ratio:%.2f < %.2f)\n",
                                               curr.id, obs_cy_grid, kHighRowThresh, med_ratio, kMinFlatRatio);
                                        pImpl->LogTrace(curr.id, pImpl->frame_idx, "FILTER_HIGH_NARROW", med_ratio, "Tall-narrow high in frame");
                                    }
                                }
                            }

                            // For fallback if no homography, or just bridging old logic slightly
                            if (!pImpl->has_homography && !is_bed_event) {
                                is_fall_case5 = true; // Fallback to pure momentum if no projection mapping
                            }
                            
                            // Fall detected only if PERPENDICULAR to perspective line (lying down) AND NOT Bed Event
                            
                            // NEW: Refined Edge Drop Filter Validation (Check Current Position)
                            if (is_fall_case5 && pImpl->config.enable_edge_drop_filter) {
                                bool history_edge = (state.edge_touch_frames_obs > state.frames_observed * 0.5f);
                                
                                int g_cols = pImpl->config.grid_cols;
                                int g_rows = pImpl->config.grid_rows;
                                
                                // NEW: Find Observation Object (FG) Position
                                float obs_cx_grid = curr.centerX;
                                float obs_cy_grid = curr.centerY;
                                
                                if (curr.matched_fg_obj_id != -1) {
                                    for (const auto& f_obj : pImpl->full_frame_objects) {
                                        if (f_obj.id == curr.matched_fg_obj_id) {
                                            obs_cx_grid = f_obj.cx / ((float)frame.width / g_cols);
                                            obs_cy_grid = f_obj.cy / ((float)frame.height / g_rows);
                                            break;
                                        }
                                    }
                                } else if (state.last_fg_cx > 0) {
                                    // Fallback to last known FG position from state
                                    obs_cx_grid = state.last_fg_cx / ((float)frame.width / g_cols);
                                    obs_cy_grid = state.last_fg_cy / ((float)frame.height / g_rows);
                                }
                                
                                bool current_edge = (obs_cx_grid < 1.0f || obs_cx_grid >= (g_cols - 1.0f) || 
                                                     obs_cy_grid < 1.0f); // Bottom is decided by FG occupancy history.
                                DEBUG_PRINT("[Case5 EDGE_TEST] ID:%d Suppressed: Edge Filter (Hist:%s Curr:%s Area:%d Pos:%.1f,%.1f)\n", 
                                            curr.id, (history_edge?"YES":"NO"), (current_edge?"YES":"NO"), curr.pixel_count, obs_cx_grid, obs_cy_grid);
                                if (history_edge || current_edge) {
                                    is_fall_case5 = false;
                                    DEBUG_PRINT("[Case5 EDGE_REJECT] ID:%d Suppressed: Edge Filter (Hist:%s Curr:%s Area:%d Pos:%.1f,%.1f)\n", 
                                            curr.id, (history_edge?"YES":"NO"), (current_edge?"YES":"NO"), curr.pixel_count, obs_cx_grid, obs_cy_grid);
                                    pImpl->LogTrace(curr.id, pImpl->frame_idx, "FILTER_EDGE", (float)state.edge_touch_frames_obs, "Final position or history at edge");
                                }
                            }
                            
                            // NEW: Screen Corner Constraint
                            if (is_fall_case5) 
                            {
                                int bw, bh, mx, my, mxx, mxy;
                                getObjectBoundingBoxPixels(curr, pImpl->config.grid_cols, pImpl->config.grid_rows, W, H, bw, bh, mx, my, mxx, mxy);
                                
                                // NEW: Try to override with robust FG BBox
                                if (curr.matched_fg_obj_id != -1) 
                                {
                                    for (const auto& f_obj : pImpl->full_frame_objects) 
                                    {
                                        if (f_obj.id == curr.matched_fg_obj_id) 
                                        {
                                            mx = f_obj.cx; mxx = f_obj.cx; // Initial values
                                            my = f_obj.cy; mxy = f_obj.cy;
                                            // perf(C1): use the bbox precomputed at blob
                                            // detection (identical to the old per-pixel scan).
                                            // Guard on emptiness to preserve the old f_mxx!=-1
                                            // "had at least one pixel" condition.
                                            if (!f_obj.pixels.empty())
                                            {
                                                mx = f_obj.min_x; mxx = f_obj.max_x;
                                                my = f_obj.min_y; mxy = f_obj.max_y;
                                            }
                                            break;
                                        }
                                    }
                                }
                                
                                float dist_bl = std::sqrt(std::pow((float)mx - 0.0f, 2) + std::pow((float)mxy - (float)H, 2));
                                float dist_br = std::sqrt(std::pow((float)mxx - (float)W, 2) + std::pow((float)mxy - (float)H, 2));
                                
                                // 定義「太近」的閾值，例如畫面寬度的 15% 或最少 100 pixel
                                float threshold = std::max(70.0f, W * 0.08f);
                                DEBUG_PRINT("[Case5_Fall_Final_BL_BR_Check] ID:%d Suppressed: BBox bottom corners too close to screen corners (BL_dist:%.1f, BR_dist:%.1f, Thr:%.1f, mx:%.1f, my:%.1f, mxx:%.1f, mxy:%.1f)\n", 
                                                curr.id, dist_bl, dist_br, threshold, (float)mx, (float)my, (float)mxx, (float)mxy);
                                if (dist_bl < threshold || dist_br < threshold) {
                                    is_fall_case5 = false;
                                    DEBUG_PRINT("[Case5_Fall_Final_REJECTED] ID:%d Suppressed: BBox bottom corners too close to screen corners (BL_dist:%.1f, BR_dist:%.1f, Thr:%.1f, mx:%.1f, my:%.1f, mxx:%.1f, mxy:%.1f)\n", 
                                                curr.id, dist_bl, dist_br, threshold, (float)mx, (float)my, (float)mxx, (float)mxy);
                                    pImpl->LogTrace(curr.id, pImpl->frame_idx, "FILTER_CORNER", std::min(dist_bl, dist_br), "Bottom corners near screen boundary");
                                }
                            }

                            // NEW: FG Bounding Box Area Filter (Thresholds a=900, b=90000)
                            if (is_fall_case5 && !state.fg_bbox_areas.empty()) {
                                float sum_area = 0.0f;
                                for (float a : state.fg_bbox_areas) sum_area += a;
                                float avg_area = sum_area / state.fg_bbox_areas.size();
                                
                                float min_area_thresh_a = 900.0f;
                                float max_area_thresh_b = 90000.0f;
                                
                                if (avg_area < min_area_thresh_a || avg_area > max_area_thresh_b) {
                                    is_fall_case5 = false;
                                    DEBUG_PRINT("[Case5_Fall_Final_REJECTED] ID:%d Suppressed: Average FG BBox Area (%.1f) out of range [%.0f, %.0f]\n", 
                                                curr.id, avg_area, min_area_thresh_a, max_area_thresh_b);
                                    pImpl->LogTrace(curr.id, pImpl->frame_idx, "FILTER_AREA", avg_area, "FG BBox Area out of bounds");
                                }
                            }

                            if (is_fall_case5) {
                                potential_fall = true;
                                fall_type = "Momentum_Transition";
                                case_num = 5;
                                state.last_case_num = 5;
                                DEBUG_PRINT("[Case5] FALL DETECTED ID:%d obs_avg=%.2f (min=%.2f, max=%.2f) < %.2f (Adaptive: %s, Flat: %d/%d) (triggered at F:%d, observed %d frames)\n", 
                                       curr.id, obs_mom_avg, obs_min_mom, obs_max_mom, current_threshold2, (is_flat_posture?"YES":"NO"), state.flat_posture_frames, state.frames_observed, state.trigger_frame, state.frames_observed);
                                
                                pImpl->LogTrace(curr.id, pImpl->frame_idx, "DETECTED", obs_mom_avg, (is_flat_posture ? "Adaptive Threshold Passed" : "Normal Threshold Passed"));
#if ENABLE_DEBUG_FRAME_SAVE
                                save_debug_jpg("FallTriggered", curr);
#endif

                                // Activate Persistence (Suppress struggles for 30 frames = 1 second at 30fps)
                                state.post_fall_counter = 30; 
                                state.fall_snapshot_dx = curr.avgDx;
                                state.fall_snapshot_dy = curr.avgDy;
                                state.fall_snapshot_mom = std::sqrt(curr.avgDx*curr.avgDx + curr.avgDy*curr.avgDy);

                            } else {
                                DEBUG_PRINT("[Case5] ID:%d observation ENDED - PERSPECTIVE ALIGNED (obs_avg=%.2f, min=%.2f, max=%.2f) < %.2f but NOT a fall (Flat: %d/%d)\n", 
                                       curr.id, obs_mom_avg, obs_min_mom, obs_max_mom, current_threshold2, state.flat_posture_frames, state.frames_observed);
#if ENABLE_DEBUG_FRAME_SAVE
                                save_debug_jpg("ObsEnd_NoFall", curr);
#endif
                            }
                        } else {
                            DEBUG_PRINT("[Case5] ID:%d observation ENDED - NO FALL (obs_avg=%.2f, min=%.2f, max=%.2f) >= %.2f (Adaptive: %s, Flat: %d/%d)\n", 
                                   curr.id, obs_mom_avg, obs_min_mom, obs_max_mom, current_threshold2, (is_flat_posture?"YES":"NO"), state.flat_posture_frames, state.frames_observed);
                            pImpl->LogTrace(curr.id, pImpl->frame_idx, "FILTER_MOMENTUM", obs_mom_avg, "Observation Avg > Threshold");
                            #if ENABLE_DEBUG_FRAME_SAVE
                            save_debug_jpg("ObsEnd_NoFall", curr);
                            #endif
                        }
                        
                        // Case 5 State
                        // Reset state
                        state.is_active = false;
                        state.momentum_samples.clear();
                        state.frames_observed = 0;
                        state.aligned_frames = 0;
                        state.valid_angle_frames = 0;
                        state.flat_posture_frames = 0;
                        state.accumulated_bed_ratio = 0.0f;
                        state.center_ever_in_bed = false; // Extra safety reset
                    }
                }

                    if (state.post_fall_counter > 0) {
                         // Force Fall Result for visualization
                         // REFINEMENT: Only persist if the object is still substantially visible on the ground (Head/Body projection)
                         // And avoid persisting if the object has likely stood up (Area shrink or Y move)
                         bool still_lying = pImpl->config.use_fg_area
                                            ? (curr.fg_area > pImpl->config.still_lying_fg_area)
                                            : (curr.pixel_count > 1000);
                         
                         if (still_lying) {
                             potential_fall = true;
                             fall_type = "Persistent_Fall_Viz";
                             
                             // Override MotionObject momentum to ensure Red Arrow is drawn
                             if (state.fall_snapshot_mom > 0) {
                                 curr.avgDx = state.fall_snapshot_dx;
                                 curr.avgDy = state.fall_snapshot_dy;
                             }
                         } 
                        //  else 
                        //  {
                        //      state.post_fall_counter = 0; // Terminate persistence if object is too small/gone
                        //  }
                    }

                if (potential_fall) {
                    // Common Checks: Bed Region & Leaving Scene & Static

                    // 1-d / 2-c: Check Last Position in Bed?
                    // User: "Check last possible position not in bed".
                    // We use Current Center/Bottom.
                    bool in_bed = false;
                    if (pImpl->hasBedMask) {
                        // Grid -> pixel must use W/cols (the grid spans the
                        // whole frame); block_size is the ME block in its own
                        // downscaled space and lands in the top-left corner.
                        float blockW_px = (float)W / pImpl->config.grid_cols;
                        float blockH_px = (float)H / pImpl->config.grid_rows;

                        int cx, Cy;
                        if (state.last_fg_valid) {
                            // Prefer the live background-subtraction foreground
                            // centroid over the motion-block position: motion blocks
                            // (curr.blocks/curr.centerX) can decay to just 1-2 blocks
                            // -- or fewer -- once the object stops moving, leaving
                            // curr.centerX stale/inconsistent with curr.blocks (root-
                            // caused 2026-07-22 against Bug_Video/Fall_17/data11.gray:
                            // curr.centerX stayed frozen for 25+ frames while
                            // curr.blocks kept shrinking, so the "bottom point"
                            // computed from them no longer matched the object's real
                            // on-screen position). last_fg_cx/cy (see the "Always run
                            // the search loop..." FG-match block above) is instead
                            // re-matched every frame against a freshly recomputed
                            // background-diff mask, so it keeps tracking correctly
                            // even while the object is motionless.
                            cx = (int)(state.last_fg_cx * blockW_px);
                            Cy = (int)(state.last_fg_cy * blockH_px);
                        } else {
                            // Fallback: no FG match yet (e.g. very first frames of a
                            // trigger, before the search loop above has run) -- use
                            // the motion-block bottom point as before.
                            cx = (int)(curr.centerX * blockW_px);
                            int max_r = 0;
                            for(int b : curr.blocks) { int r = b / pImpl->config.grid_cols; if(r>max_r) max_r=r; }
                            Cy = (int)((max_r + 1) * blockH_px) - 1; // bottom edge, kept inside frame
                        }

                        if (cx>=0 && cx<W && Cy>=0 && Cy<H) {
                             // Mask: 0 = Inside Bed
                             if (pImpl->bedMask.getData()[Cy*W + cx] == 0) in_bed = true;
                        }
                    }

                    if (in_bed) {
                        DEBUG_PRINT("[NewLogic] ID %d Rejected: In Bed Region\n", curr.id);
                        continue;
                    }
                    
                    // 1-f / 2-e: Leaving Scene Guard
                    // "Evaluate if person is leaving frame"
                    // Check if near border AND velocity points out
                    bool near_border = (curr.centerX < 2.0f || curr.centerX > (pImpl->config.grid_cols - 2.0f) ||
                                        curr.centerY < 2.0f || curr.centerY > (pImpl->config.grid_rows - 2.0f));
                    if (near_border) {
                         // Check Velocity Direction relative to border
                         // E.g. x < 2 and dx < 0 -> Leaving Left
                         bool leaving = false;
                         float vx = curr.avgDx;
                         float vy = curr.avgDy;
                         float cx = curr.centerX;
                         float cy = curr.centerY;
                         float w_g = pImpl->config.grid_cols;
                         float h_g = pImpl->config.grid_rows;
                         
                         if (cx < 2.0f && vx < -0.1f) leaving = true;
                         if (cx > w_g - 2.0f && vx > 0.1f) leaving = true;
                         if (cy < 2.0f && vy < -0.1f) leaving = true;
                         if (cy > h_g - 2.0f && vy > 0.1f) leaving = true; // Bottom border usually floor
                         
                         if (leaving) 
                         {
                             DEBUG_PRINT("[NewLogic] ID %d Rejected: Leaving Scene\n", curr.id);
                             // continue;
                         } 
                         else
                         {
                             // Trigger
                             DEBUG_PRINT("[NewLogic] FALL DETECTED ID %d Type: %s. StrTrend: High->Low. FGTrend: High->Low.\n", curr.id, fall_type.c_str());
                             detected_id = curr.id;
                             triggered_objects.push_back(curr.id);
                             warningMsg = fall_type;
                             curr.is_fall_this_frame = true; // NEW: mark for event-recording analysis
                         }
                    }
                    else
                    {
                        // Trigger
                        DEBUG_PRINT("[NewLogic] FALL DETECTED ID %d Type: %s. StrTrend: High->Low. FGTrend: High->Low.\n", curr.id, fall_type.c_str());
                        detected_id = curr.id;
                        triggered_objects.push_back(curr.id);
                        warningMsg = fall_type;
                        curr.is_fall_this_frame = true; // NEW: mark for event-recording analysis
                    }
                } // END IF POTENTIAL FALL
            } // END IF RECENT_WINDOW > 0

        // ---- [DEBUG LOG] Write per-object row ----
            if (pImpl->debug_log_enabled && pImpl->debug_log_file.is_open()) {
                hermes_timing::Scope debug_csv_scope(timing,21);
                auto& state = pImpl->observation_states[curr.id];

                // 1. Detection phase string
                std::string detection_phase;
                if (state.waiting_for_deceleration) {
                    detection_phase = "buffering";
                } else if (state.is_active) {
                    detection_phase = "observing";
                } else {
                    detection_phase = "detecting";
                }

                // 2. Projection medians (from state vectors)
                auto get_median_vec = [](std::vector<float> vec) -> float {
                    if (vec.empty()) return -1.0f;
                    std::sort(vec.begin(), vec.end());
                    return vec[vec.size() / 2];
                };
                float med_w    = get_median_vec(state.proj_widths);
                float med_h    = get_median_vec(state.proj_heights);
                float med_area = get_median_vec(state.proj_areas);

                // 3. Bed exit history averages (mirror Detect's logic)
                float bed_in_old = -1.f, bed_in_new = -1.f;
                float bed_out_old = -1.f, bed_out_new = -1.f;
                {
                    auto it = pImpl->object_bed_stats_history.find(curr.id);
                    if (it != pImpl->object_bed_stats_history.end()) {
                        const auto& hist = it->second;
                        int hsize = (int)hist.size();
                        if (hsize > 0) {
                            int half = hsize / 2;
                            float si = 0, so = 0, ni = 0, no_ = 0;
                            int cnt_old = 0, cnt_new = 0;
                            for (int ki = 0; ki < hsize; ++ki) {
                                if (ki < half) {
                                    si += hist[ki].first;
                                    so += hist[ki].second;
                                    cnt_old++;
                                } else {
                                    ni += hist[ki].first;
                                    no_ += hist[ki].second;
                                    cnt_new++;
                                }
                            }
                            if (cnt_old > 0) { bed_in_old = si / cnt_old; bed_out_old = so / cnt_old; }
                            if (cnt_new > 0) { bed_in_new = ni / cnt_new; bed_out_new = no_ / cnt_new; }
                        }
                    }
                }

                // 4. Face data (frame-scope, same for all objects this frame)
                float fx1 = has_face ? face_roi.x1 : -1.f;
                float fy1 = has_face ? face_roi.y1 : -1.f;
                float fx2 = has_face ? face_roi.x2 : -1.f;
                float fy2 = has_face ? face_roi.y2 : -1.f;
                float fscore = has_face ? face_roi.score : 0.f;

                // 5. acc_bed_ratio per-frame average
                float acc_bed_ratio_avg = (state.frames_observed > 0)
                    ? state.accumulated_bed_ratio / state.frames_observed
                    : 0.f;

                //std::cout<<"set log"<<std::endl;
                pImpl->debug_log_file
                    << pImpl->frame_idx << ","
                    << curr.id << ","
                    << pImpl->current_objects.size() << ","
                    << global_fg_count << ","
                    << curr.centerX << "," << curr.centerY << ","
                    << curr.avgDx << "," << curr.avgDy << ","
                    << curr.strength << "," << curr.acceleration << ","
                    << curr.pixel_count << "," << curr.safe_area_ratio << ","
                    << curr.blocks.size() << ","
                    << curr.matched_fg_obj_id << "," << curr.matched_fg_dist << ","
                    << (pImpl->get_now_us() - detect_start_time) << "," << total_changed_blocks << ","
                    << detection_phase << ","
                    << state.frames_observed << "," << state.frames_waiting << ","
                    << state.peak_momentum << ","
                    << state.momentum_samples.size() << ","
                    << state.flat_posture_frames << ","
                    << (int)state.center_ever_in_bed << ","
                    << acc_bed_ratio_avg << ","
                    << med_w << "," << med_h << "," << med_area << ","
                    << (int)pImpl->object_bed_exit_status[curr.id] << ","
                    << bed_in_old << "," << bed_in_new << ","
                    << bed_out_old << "," << bed_out_new << ","
                    << state.post_fall_counter << ","
                    << (int)potential_fall << ","
                    << fall_type << ","
                    << (int)has_face << ","
                    << fscore << ","
                    << (int)should_run_face_detect
                    << std::endl;
                
                if (pImpl->debug_log_file.fail()) 
                {
                    //std::cout << "[SDK-LOG] ERROR: Stream failure during object write!" << std::endl;
                    pImpl->debug_log_file.clear();
                }
            }
            // ---- [DEBUG LOG] end ----

            } // END OF OBJECT LOOP
            
            // ---- [DEBUG LOG] Per-Frame Summary & Reliable Flush ----
            if (pImpl->debug_log_enabled && pImpl->debug_log_file.is_open()) {
                hermes_timing::Scope debug_csv_scope(timing,21);
                long long detect_duration_us = pImpl->get_now_us() - detect_start_time;
                
                if (pImpl->current_objects.empty()) {
                    // Log a summary row if no objects found, using -1 for object-specific fields
                    pImpl->debug_log_file
                        << pImpl->frame_idx << ",-1,0," << global_fg_count << ","
                        << "-1.0,-1.0,0.0,0.0,0.0,0.0,0,0.0,0,-1,-1.0,"
                        << detect_duration_us << "," << total_changed_blocks << ","
                        << "no_objects,0,0,0.0,0,0,0,0.0,0.0,0.0,0.0,0,0.0,0.0,0.0,0.0,-1,0,,0,-1.0,-1.0,-1.0,-1.0,0.0,0" << std::endl;
                }
                
                if (pImpl->debug_log_file.fail()) 
                {
                    //std::cout << "[SDK-LOG] ERROR: Stream failure during summary/flush!" << std::endl;
                    pImpl->debug_log_file.clear();
                }

                pImpl->debug_log_file.flush();
                //std::cout<<"flush frame " << pImpl->frame_idx << std::endl;
            }

                // --- GLOBAL PERSISTENCE (Bridge Tracking Gaps) ---
                // If any tracked object was recently a "Confirmed Fall", continue to report it 
                // even if it disappears for a few frames (up to post_fall_counter frames).
                bool global_persistence_active = false;
                int persistent_case = 0;
                std::string persistent_type = "";

                for (auto& pair : pImpl->observation_states) {
                    auto& st = pair.second;
                    if (st.post_fall_counter > 0) {
                        st.post_fall_counter--;
                        global_persistence_active = true;
                        persistent_case = st.last_case_num;
                        persistent_type = "Persistent_Fall_ID_" + std::to_string(pair.first);

                        // Mark the (still-present) object as reported-fall this frame so
                        // event-recording analysis (FrameAnalysisObject.is_fall) covers the
                        // whole post-fall persistence window, not just the confirm frame.
                        for (auto& mo : pImpl->current_objects) {
                            if (mo.id == pair.first) { mo.is_fall_this_frame = true; break; }
                        }

                        // Per-frame LogTrace for verification report consistency
                        pImpl->LogTrace(pair.first, pImpl->frame_idx, "DETECTED", st.fall_snapshot_mom, "Persistent Fall State");
                    }
                }
                if (global_persistence_active) {
                    is_fall = true;
                    case_num = persistent_case;
                    if (fall_type.empty()) fall_type = persistent_type;
                }
    } // END OF TimerGuard LOGIC BLOCK

    timing.next(11);
    TimerGuard t_post(g_perf_timer, "6_PostLogic_Callback");

    
    if (slow_triggered > 0 && detected_id != -1) {
         bool exists = false;
         for(int tid : triggered_objects) if(tid == detected_id) exists = true;
         if(!exists) {
             // DEBUG_PRINT("[DEBUG] PUSH BACK SLOW for ID %d\n", detected_id);
             triggered_objects.push_back(detected_id);
         }
    }
    
    if (!triggered_objects.empty()) triggered = 1;

    if ((int)pImpl->object_history.size() > limit) {
        pImpl->object_history.erase(pImpl->object_history.begin());
    }


    // Update Global Pixel History
    pImpl->global_pixel_history.push_back(global_fg_count);
    if(pImpl->global_pixel_history.size() > 100) pImpl->global_pixel_history.pop_front();

    // === NEW: FG Count History Buffer for Trend Verification ===
    pImpl->fg_count_history_buffer.push_back(global_fg_count);
    if (pImpl->fg_count_history_buffer.size() > 120) pImpl->fg_count_history_buffer.pop_front();

    for(int sid : slow_fall_ids) {
        bool exists = false;
        for(int pid : triggered_objects) if(pid == sid) { exists = true; break; }
        if(!exists) triggered_objects.push_back(sid);
    }

    // V18 DIRECT CONFIRMATION (Bypass V17 Gates)
    if (!triggered_objects.empty()) {
        is_fall = true;
        // warning = "V18_Fall"; // Optional: pass reason
        for(int pid : triggered_objects) {
            DEBUG_PRINT("[V18] *** FALL CONFIRMED *** ID %d (Direct V18 Trigger)\n", pid);
        }
    }

    // Maintain Pending Falls Cleanup (empty loop if commented out above)
    if (!pImpl->candidates.empty()) 
    {
        std::vector<FallCandidate> kept_candidates;
        for(auto& c : pImpl->candidates) {
            bool found = false;
            float cx = 0, cy = 0;
            float vx = 0, vy = 0;
            for(const auto& o : pImpl->current_objects) {
                if (o.id == c.id) { 
                    cx = o.centerX; 
                    cy = o.centerY; 
                    vx = o.avgDx;
                    vy = o.avgDy;
                    found = true; 
                    break; 
                }
            }
            
            if (found) 
            {
                 float dist = std::sqrt(pow(cx - c.startX, 2) + pow(cy - c.startY, 2));
                 
                 // Debug: Track Candidate Movement
                 float motion_speed = std::sqrt(pow(vx, 2) + pow(vy, 2));
                 
                 DEBUG_PRINT("DEBUG: Cand %d (Frame %d/%d) Start(%.1f,%.1f) Curr(%.1f,%.1f) Dist: %.2f (Thresh: %.1f) Speed: %.2f\n", 
                        c.id, c.frames_monitored + 1, pImpl->config.post_fall_check_frames, 
                        c.startX, c.startY, cx, cy, dist, pImpl->config.post_fall_distance_threshold, motion_speed);

                 // REJECTION LOGIC
                 bool rejected = false;
                 // 1. Distance from Start (Legacy)
                 if (dist > pImpl->config.post_fall_distance_threshold) {
                     DEBUG_PRINT("[FallDetector] Fall Candidate %d REJECTED (Dist: %.2f > %.2f)\n", c.id, dist, pImpl->config.post_fall_distance_threshold);
                     rejected = true;
                 }
                 // 2. Instant Motion Speed (New fix for "observing center movement")
                 // If object is still moving significantly (e.g. walking), reject.
                 // Threshold 2.5?
                 else if (motion_speed > 2.5f) 
                 {
                      DEBUG_PRINT("[FallDetector] Fall Candidate %d REJECTED (Speed: %.2f > 2.5)\n", c.id, motion_speed);
                      rejected = true;
                 }

                 if (rejected) continue; 

                 
                 c.frames_monitored++;
                 if (c.frames_monitored >= pImpl->config.post_fall_check_frames) 
                 {
                     // Confirmed
                     // is_fall = true; // DISABLED LEGACY CONFIRMATION
                     warning = "FALL DETECTED (Confirmed)! Obj " + std::to_string(c.id);
                     DEBUG_PRINT("[FallDetector] Fall Candidate %d CONFIRMED.\n", c.id);
                     kept_candidates.push_back(c); 
                 } else {
                     kept_candidates.push_back(c);
                 }
            } else {
                 DEBUG_PRINT("[FallDetector] Fall Candidate %d LOST.\n", c.id);
            }
        }
        pImpl->candidates = kept_candidates;
    }
    
    // Fallback: If immediate warning exists but no candidates yet (processing delay?), pass it?
    // No, logic is strictly: Trigger -> Monitor -> Confirm.
    // warning = warningMsg; // Don't use raw warningMsg anymore, only confirmed warning. 
    // Is this correct? Yes. But I should probably log warningMsg.
    if (!warningMsg.empty()) {
        // DEBUG_PRINT("[FallDetector] Instant Trigger: %s\n", warningMsg.c_str());
    }

    // Find max strength for callback, even if not a fall
    // Find max strength for callback, even if not a fall
    for(const auto& obj : pImpl->current_objects) {
        if(obj.strength > max_strength) max_strength = obj.strength;
    }
    
    // Temporal Consistency (Debounce)
    // static int fall_consecutive_frames = 0; // Removed static
    if (is_fall) {
        pImpl->fall_consecutive_frames++;
    } else {
        pImpl->fall_consecutive_frames = 0;
    }
    if (pImpl->fall_consecutive_frames >= pImpl->config.fall_duration) {
         // Keep is_fall = true
    } else {
         //is_fall = false;
         //DEBUG_PRINT("!!!!!!!!!!!!!!??????\n");
    }

    // 3. Visualization and Saving
    /*
    if (pImpl->config.enable_save_images) {
        ...
        saveBMP_RGB(out_name, rgbData.data(), W, H);
    }
    */

    if(is_fall) 
    {
        DEBUG_PRINT("[FallDetector] frame %d detect True Fall!!, Case %d, type=%s\n", pImpl->frame_idx, case_num, fall_type.c_str());
        
        // Print bounding box info for all detected objects
        for(const auto& obj : pImpl->current_objects) {
            int bbox_w, bbox_h, min_x, min_y, max_x, max_y;
            getObjectBoundingBoxPixels(obj, pImpl->config.grid_cols, pImpl->config.grid_rows,
                                       W, H, bbox_w, bbox_h, min_x, min_y, max_x, max_y);
            DEBUG_PRINT("[FallConfirm BBox] ID %d: %dx%d pixels (min=%d,%d max=%d,%d)\n",
                   obj.id, bbox_w, bbox_h, min_x, min_y, max_x, max_y);
        }
        
        //if (ENABLE_DEBUG_PRINT) std::cout << "[FallDetector] " << warning << std::endl;
    }
    
    if(!bg_detection_allowed){is_fall=false;for(auto& obj:pImpl->current_objects)obj.is_fall_this_frame=false;}
    timing.next(12);
    // 8. Background Update (Selective)
    // Runs here to use the latest pImpl->current_objects found in this frame
#ifdef HERMES_ENABLE_PERSON
    if(pImpl->person_bg.enabled()) {
        // A YOLO/NPU failure must not take down the caller: disable YOLO BG control
        // (and person confirmation, which depends on it) and continue with the
        // standard background update from the next frame on.
        try {
            pImpl->person_bg.Step(frame.timestamp,wrapper.getData(),pImpl->backgroundFrame.getData(),W,H,
                pImpl->config.grid_cols,pImpl->config.grid_rows,pImpl->current_objects);
        } catch(const std::exception& e) {
            pImpl->person_bg.Disable(e.what());
            pImpl->safety.confirm=false;
        }
    } else
#endif
    if (pImpl->config.bg_update_interval_frames > 0) {
        
        // isInitPhase: Only applies when background is NOT externally set.
        // If background_initialized_externally=true (e.g. edge board loads a BG image),
        // there is no accumulation init phase, so always use Periodic Update counting.
        bool isInitPhase = (!pImpl->background_initialized_externally) &&
                           (pImpl->frame_idx >= pImpl->config.bg_init_start_frame &&
                            pImpl->frame_idx <= pImpl->config.bg_init_end_frame);
        
        // Logic:
        // 1. If Init Phase -> Always Run (Accumulation)
        // 2. If Periodic Phase -> Run every N frames
        
        pImpl->bg_update_counter++;

        if (isInitPhase || (pImpl->bg_update_counter >= pImpl->config.bg_update_interval_frames)) 
        {
             TimerGuard t_bg(g_perf_timer, "5_BackgroundUpdate");
             // DEBUG_PRINT("[Debug] Calling updateBackground (end-of-frame)...\n");
             
             // Pass CURRENT objects for selective update
             pImpl->updateBackground(wrapper, pImpl->config, pImpl->frame_idx, pImpl->current_objects);
             
             if (!isInitPhase) pImpl->bg_update_counter = 0;
        }
    }
    }

#ifdef HERMES_ENABLE_PERSON
    timing.next(13);
    if(pImpl->safety.confirm){
        if(!pImpl->person_bg.enabled())throw std::runtime_error("Person confirmation requires YOLO BG backend");
        pImpl->safety.filter(frame.timestamp,pImpl->current_objects,is_fall,pImpl->person_bg.History());
        for(auto&[id,q]:pImpl->safety.tracks)if(q.rejected){auto it=pImpl->observation_states.find(id);if(it!=pImpl->observation_states.end()){auto&v=it->second;v.is_active=v.waiting_for_deceleration=false;v.post_fall_counter=0;v.frames_observed=0;v.momentum_samples.clear();}}
    }
#endif
    // Fall output disabled (v2.1.1): mask the result last, after every path that can set it.
    if(!fall_enabled){is_fall=false;for(auto& obj:pImpl->current_objects)obj.is_fall_this_frame=false;}
    timing.next(14);
    pImpl->safety.write(pImpl->frame_idx,pImpl->current_objects,pImpl->full_frame_objects,pImpl->observation_states,pImpl->config.grid_cols,pImpl->config.grid_rows,pImpl->observation_frame_limit);
    if(pImpl->identity_a.enabled())pImpl->identity_a.write(pImpl->frame_idx);
#ifdef HERMES_ENABLE_NPU_PERSON
    // Person Step has now announced its deadline. Oldest due client wins;
    // both submits occur after the CPU detection work, never wait for NPU here.
    timing.next(15);
    if(face_prepared && pImpl->faceDetector.TrySubmit(faceInput,frame.timestamp)) {
        pImpl->face_crop_x=prepared_x;pImpl->face_crop_y=prepared_y;
        pImpl->face_crop_w=prepared_w;pImpl->face_crop_h=prepared_h;
    }
#endif
    timing.next(16);
    // 7. Invoke Callback
    if (pImpl->callback) 
    {
        VisionSDKEvent event;
        // event.timestamp = frame.timestamp; // NOT IN STRUCT
        event.frame_index = pImpl->frame_idx; // Use frame_idx
        event.is_fall_detected = is_fall;
        
        // Aggregate Bed Exit Status over objects PRESENT in this frame only.
        // The status map keeps entries until GC/TTL removes the ID; iterating
        // the whole map kept reporting is_bed_exit=true for objects that had
        // already left the scene (ghost alarms for up to tracking_ttl frames).
        bool any_bed_exit = false;
        if (bed_exit_enabled) for (const auto& obj : pImpl->current_objects) {
            auto it = pImpl->object_bed_exit_status.find(obj.id);
            if (it != pImpl->object_bed_exit_status.end() && it->second) {
                any_bed_exit = true;
                break;
            }
        }
        event.is_bed_exit = any_bed_exit;
        // event.is_weak_movement = false; // NOT IN STRUCT
        event.is_strong = fall_enabled && (pImpl->fall_consecutive_frames >= pImpl->config.fall_strong_threshold); // Heuristic
        event.confidence = fall_enabled ? (float)pImpl->fall_consecutive_frames / 10.0f : 0.0f; // Simplified
        if(event.confidence > 1.0f) event.confidence = 1.0f;
        
        // Face Info
        event.is_face = has_face;
        event.face_x = face_roi.x1;
        event.face_y = face_roi.y1;
        event.face_w = face_roi.x2 - face_roi.x1;
        event.face_h = face_roi.y2 - face_roi.y1;
        // event.face_score = face_roi.score; // NOT IN STRUCT

        pImpl->callback(event);
    }
    
    timing.next(17);
    #if ENABLE_PERF_PROFILING
    long long t_logic_end = pImpl->get_now_us();
    pImpl->prof.fall_logic_time += (t_logic_end - t_logic_start);
    long long t_total_end = pImpl->get_now_us();
    pImpl->prof.total_time += (t_total_end - t0);
    
    pImpl->prof.frame_count++;
    if (pImpl->prof.frame_count >= 100) {
        double avg_total = (double)pImpl->prof.total_time / pImpl->prof.frame_count / 1000.0;
        double avg_me = (double)pImpl->prof.motion_est_time / pImpl->prof.frame_count / 1000.0;
        double avg_face = (double)pImpl->prof.face_detect_time / pImpl->prof.frame_count / 1000.0;
        double avg_logic = (double)pImpl->prof.fall_logic_time / pImpl->prof.frame_count / 1000.0;


        
        DEBUG_PRINT("[FallDetector Profiling] Avg Time (ms) - Total: %.2f, ME: %.2f, Face: %.2f, Logic: %.2f\n", 
               avg_total, avg_me, avg_face, avg_logic);
        
        pImpl->prof.Reset();
    }
    #endif

    // DEBUG_PRINT("[Debug] FallDetector::Detect End Frame %lld\n", pImpl->absolute_frame_count);




    // End of Frame
    // DEBUG_PRINT("[Debug] FallDetector::Detect End Frame %d\n", pImpl->frame_idx);
    
    #if ENABLE_PERF_PROFILING
    if (pImpl->absolute_frame_count % 100 == 0) {
        DEBUG_PRINT("\n=== PERFORMANCE PROFILE (Avg over last 100 frames) ===\n");
        for (auto const& kv : g_perf_timer.total_ms) {
             const string& name = kv.first;
             double total_ms = kv.second;
             uint64_t count = g_perf_timer.calls[name];
             double avg = total_ms / (double)count;
             DEBUG_PRINT("  Step [%s]: %.3f ms (Calls: %llu)\n", name.c_str(), avg, (unsigned long long)count);
        }
        DEBUG_PRINT("======================================================\n\n");
        // Optional: Reset? No, let's keep running average or reset. 
        // Resetting helps see spikes.
        g_perf_timer.total_ms.clear();
        g_perf_timer.calls.clear();
    }
    #endif

#if ENABLE_DEBUG_FRAME_SAVE
    // Selective saving: only if there is a detected object with area > 30
    bool has_substantial_fg = false;
    for (const auto& obj : pImpl->full_frame_objects) {
        if (obj.area > 30) {
            has_substantial_fg = true;
            break;
        }
    }
    
    // Synchronize mask saving with periodic frame saving (every ggap frames)
    if (has_substantial_fg && !pImpl->lastMaskData.empty() && (pImpl->absolute_frame_count % ggap == 0)) 
    {
        // NEW: Draw a 4x4 white block for each object in observation or wait phase
        for (auto const& kv : pImpl->observation_states) {
            const auto& state = kv.second;
            if (state.is_active || state.waiting_for_deceleration) {
                int cx = -1, cy = -1;
                // Try to find matching object in this frame
                for (const auto& obj : pImpl->current_objects) {
                    if (obj.id == state.object_id) {
                        if (obj.matched_fg_obj_id != -1) {
                            for (const auto& f_obj : pImpl->full_frame_objects) {
                                if (f_obj.id == obj.matched_fg_obj_id) {
                                    cx = (int)f_obj.cx; cy = (int)f_obj.cy; break;
                                }
                            }
                        }
                        if (cx == -1) {
                            cx = (int)((obj.centerX + 0.5f) * ((float)W / pImpl->config.grid_cols));
                            cy = (int)((obj.centerY + 0.5f) * ((float)H / pImpl->config.grid_rows));
                        }
                        break;
                    }
                }

                if (cx != -1 && cy != -1) {
                    // Draw 4x4 white block
                    for (int dy = -2; dy <= 1; ++dy) {
                        for (int dx = -2; dx <= 1; ++dx) {
                            int py = cy + dy;
                            int px = cx + dx;
                            if (px >= 0 && px < W && py >= 0 && py < H) {
                                pImpl->lastMaskData[py * W + px] = 180;
                            }
                        }
                    }
                }
            }
        }

        DEBUG_PRINT("[Debug] Start Saving mask for frame %lld (Objects > 30pt detected)\n", (long long)pImpl->absolute_frame_count);
        char mask_filename[256];
        snprintf(mask_filename, sizeof(mask_filename), "nfs/test1_mask/mask_%06lld.jpg", (long long)pImpl->absolute_frame_count);
        if(hermes_io::enabled()) stbi_write_jpg(mask_filename, pImpl->lastMaskW, pImpl->lastMaskH, 1, pImpl->lastMaskData.data(), 80);
        DEBUG_PRINT("[Debug] End Saving mask for frame %lld\n", (long long)pImpl->absolute_frame_count);
    }
#endif
    
    // Check for objects in Case 5 state that are missing from current_objects
    for (auto const& kv : pImpl->observation_states) {
        int id = kv.first;
        const auto& state = kv.second;
        if (state.is_active || state.waiting_for_deceleration) {
            bool found = false;
            for (const auto& obj : pImpl->current_objects) {
                if (obj.id == id) { found = true; break; }
            }
            if (!found) {
                int ttl = pImpl->track_ttl.count(id) ? pImpl->track_ttl[id] : 0;
                DEBUG_PRINT("[Case5-MISSING] ID:%d in %s phase, but not in current detections (TTL:%d)\n", 
                       id, (state.is_active ? "Observation" : "Wait"), ttl);
            }
        }
    }

    // Increment frame index for the next frame
    pImpl->frame_idx++;
    
    long long detect_end_time = pImpl->get_now_us();
    DEBUG_PRINT("[SDK] Detect() Execution Time: %lld us\n", (detect_end_time - detect_start_time));
    
    return StatusCode::OK;
}

const std::vector<MotionObject>& FallDetector::GetMotionObjects() const {

    return pImpl->current_objects;
}

bool FallDetector::IsObjectBedExit(int id) const {
    if (!pImpl->config.enable_fall_and_bed_exit || !pImpl->config.enable_bed_exit_detection) return false;
    auto it = pImpl->object_bed_exit_status.find(id);
    return (it != pImpl->object_bed_exit_status.end()) && it->second;
}

std::vector<::VisionSDK::ObjectFeatures> FallDetector::GetFullFrameObjects() const {
    return pImpl->full_frame_objects;
}

std::vector<std::pair<int, int>> FallDetector::GetBedRegion() const {
    return pImpl->bed_region;
}
void FallDetector::SetBackground(const Image& frame) {
#ifdef HERMES_BG_STABILITY
    pImpl->bg_stability.reset();
    pImpl->background_status=BackgroundStatus_v1{};
    if(pImpl->bg_stability.enabled)pImpl->background_status.state=BackgroundState::WaitingInitialBackground;
#endif
    if (!pImpl) return;
    const uint8_t* p_frame_data = frame.data; 
    if (!p_frame_data) return;
    
    // Ensure background is Grayscale (1 channel) as expected by Detect()
    int f_w = frame.width;
    int f_h = frame.height;
    int f_c = frame.channels;

    ::Image wrapper(f_w, f_h, 1);
    
    if (f_c == 3) {
        // Convert RGB to Gray
        const uint8_t* p_src = p_frame_data;
        uint8_t* p_dst = wrapper.getData();
        int size = f_w * f_h;
        for (int i = 0; i < size; ++i) {
            int r = p_src[i * 3];
            int g = p_src[i * 3 + 1];
            int b = p_src[i * 3 + 2];
            p_dst[i] = (uint8_t)((r * 77 + g * 150 + b * 29) >> 8);
        }
        DEBUG_PRINT("[FallDetector] Converted RGB Background to Grayscale (%dx%d)\n", f_w, f_h);
    } else if (f_c == 1) {
        wrapper.setData(const_cast<unsigned char*>(p_frame_data), f_w * f_h);
    } else {
        DEBUG_PRINT("[FallDetector] Unsupported background channels: %d\n", f_c);
        return;
    }

    pImpl->backgroundFrame = wrapper;
    pImpl->background_initialized_externally = true; 
    DEBUG_PRINT("[FallDetector] Background Explicitly Set.\n");
}

void FallDetector::GetBackgroundImage(std::vector<uint8_t>& out_bg) const {
    if (!pImpl || pImpl->backgroundFrame.empty()) {
        out_bg.clear();
        return;
    }
    
    int size = pImpl->backgroundFrame.width() * pImpl->backgroundFrame.height();
    if (size <= 0) {
        out_bg.clear();
        return;
    }
    
    out_bg.resize(size);
    // Assuming backgroundFrame is 1-channel Grayscale as set in SetBackground and updateBackground
    std::memcpy(out_bg.data(), pImpl->backgroundFrame.getData(), size);
}

std::vector<uint8_t> FallDetector::GetChangedBlocks() const {
    std::vector<uint8_t> ret;
    if(!pImpl) return ret;
    ret.reserve(pImpl->changed_mask.size());
    for(bool b : pImpl->changed_mask) ret.push_back(b ? 1 : 0);
    return ret;
}

std::vector<::VisionSDK::MotionVector> FallDetector::GetMotionVectors() const {
    if(!pImpl) return {};
    return pImpl->motion_vectors;
}

} // VisionSDK

namespace VisionSDK {
StatusCode FallDetector::ConfigureBackground(const BackgroundControl_v1* config) {
    try {
#ifndef HERMES_BG_STABILITY
        if(config && config->enable_bg_stability) return StatusCode::ERROR_INIT_FAILED;
#else
        auto& bg=pImpl->bg_stability;
        bg.reset();
        if(config){bg.enabled=config->enable_bg_stability!=0;bg.window=config->bg_stability_window_ms;bg.delta=12;}
        else bg.configure_environment();
#endif
#ifndef HERMES_ENABLE_PERSON
        if(config && config->enable_yolo) return StatusCode::ERROR_INIT_FAILED;
#else
        pImpl->safety.reset();pImpl->identity_a.reset();
        if(config) {
            pImpl->safety.confirm=pImpl->safety.history_two=pImpl->safety.exclude=config->enable_yolo!=0;
            pImpl->safety.coast=false;
            pImpl->identity_a.selected=config->enable_yolo?hermes_identity_a::Mode::long_track:hermes_identity_a::Mode::off;
            pImpl->identity_a.params=hermes_identity_a::Params{};
        } else pImpl->identity_a.configure_environment();
        pImpl->person_bg.Configure(config);
#endif
        pImpl->background_status=BackgroundStatus_v1{};
#ifdef HERMES_BG_STABILITY
        if(pImpl->bg_stability.enabled)pImpl->background_status.state=BackgroundState::WaitingInitialBackground;
#endif
        return StatusCode::OK;
    } catch(const std::exception& error) {
        std::cerr << "Background initialization failed: " << error.what() << std::endl;
        return StatusCode::ERROR_INIT_FAILED;
    }
}
void FallDetector::GetBackgroundStatus(BackgroundStatus_v1& status) const {
    status=pImpl->background_status;
}

} // namespace VisionSDK
