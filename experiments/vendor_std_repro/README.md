# 廠商 NPU 靜態庫夾帶 libstdc++ 隱藏符號：獨立重現

這個測試不需要 mediad，也不使用 HermesII SDK，更不會初始化 NPU。整個測試只有兩個程式：

- 一顆很小的 `.so`（`probe.cpp`）：它只會用 `std::ostringstream` 印數字，以及操作 `std::string`。
- 一隻很小的執行檔（`main.cpp`）。

`probe.cpp` 是同一份程式碼，只用三種不同方式 link。比較這三顆 `.so` 的結果，就能看出差異完全來自 link 方式：

| .so | link 方式 | 預期 |
|---|---|---|
| `libprobe_plain.so` | 不含廠商任何東西 | 全部 PASS（對照組） |
| `libprobe_static_vendor.so` | 把廠商 `$(MPP)/linux/va12c/lib/npu/*.a` 和 `libmpi.a` 直接 link 進來。v2.1.0 以前的 SDK 就是這樣 link | 重現問題 |
| `libprobe_isolated_vendor.so` | 改為 link 隔離後的 `libHermesII_npu_vendor.so`，也就是目前 SDK 的做法 | 全部 PASS |

廠商程式碼只有被 link 進來，**從頭到尾都沒有被呼叫**。

## 編譯與執行

在 PC 上：

```
make -C experiments/vendor_std_repro
```

產出放在 `experiments/vendor_std_repro/build/`。編譯時也會順便印出 `symbols.txt`，這是用 readelf 檢查三顆 `.so` 裡相關符號的靜態證據。

在板子上：把整個 `build/` 目錄複製到板子，然後執行：

```
sh build/run_repro.sh
```

執行結果會寫到 `build/repro_result.txt`。

## 測試項目

每一項測試都在 fork 出來的子行程裡執行，所以就算某一項當機，也只會顯示 `CRASH (signal N)`，後面的測試會繼續跑。

| 測試 | 內容 |
|---|---|
| T0 | 執行檔自己印數字。這是基準，三顆 `.so` 都應該 PASS |
| T1 | `.so` 在 classic locale 裡看不看得到 `num_put` facet |
| T2 | `.so` 呼叫 `use_facet<num_put>` 時會不會丟出 `std::bad_cast` |
| T3 | `.so` 用 `ostringstream` 印數字，輸出是否正確、stream 是否變成 fail |
| T4 | `std::string` 只在 `.so` 內部建立和使用（對照） |
| T5 | 執行檔建立空字串，交給 `.so` 重新賦值 |
| T6 | `.so` 建立空字串，交給執行檔 delete |

## 原理

1. 廠商的 `.a` 裡夾帶了 `std::num_put<char>::id` 和 `std::string::_Rep::_S_empty_rep_storage`，而且被標成 WEAK、HIDDEN。
2. 直接 link 進 `.so` 時，這兩個符號會變成這顆 `.so` 私有的一份副本，於是整個行程裡同時存在兩份：
   - **`num_put::id` 有兩份**：系統 `libstdc++.so` 建立 locale 時，用的是自己那份 id。`.so` 用自己的 id 去查，查不到 facet，於是 `has_facet` 回傳 false、`use_facet` 丟 `bad_cast`，`ostream` 印數字失敗（stream 被設成 badbit，數字沒有被印出來）。
   - **空字串儲存區有兩份**：COW `std::string` 在釋放時，會先判斷「這是不是共用的空字串」。如果空字串是在一邊建立、在另一邊釋放，判斷就會出錯，結果去 free 一塊靜態記憶體，或把參考計數算錯，最後造成 heap 損毀或當機。
