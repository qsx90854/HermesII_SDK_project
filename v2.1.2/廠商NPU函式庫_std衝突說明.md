# 廠商 NPU 函式庫與 C++ 標準函式庫衝突：原因、驗證與 SDK 的避開方式

對象：系統 team（mediad 整合）
日期：2026/12/14

---

## 一句話結論

Fullhan 提供的 NPU 靜態函式庫（`.a`）裡，**夾帶了一份 C++ 標準函式庫內部資料的私有副本**。只要把這些 `.a` 直接 link 進我們的程式，同一個程式裡就會有兩份本來應該只有一份的資料。結果是印數字的時候數字不見，或是 `std::string` 在處理時當機。

SDK 從 v2.1.1 起，把廠商的 `.a` 獨立包成 `libHermesII_npu_vendor.so` 並封住這些副本，已經避開這個問題。我們也用一個獨立的小程式，在板子上實際重現並驗證過了（見第三節）。

> 這和前一陣子 mediad 執行時 `Aborted` 是**兩個不同的問題**。`Aborted` 的原因是 timestamp 單位錯誤加上呼叫的執行緒切換，已在 v2.1.2 修正，詳見 [v2.1.2_修改說明.md](v2.1.2_修改說明.md)。

---

## 一、發生什麼事（白話版）

C++ 標準函式庫（`libstdc++.so`）內部有一些「全程式只能有一份」的共用資料。以下兩個和這次的問題有關：

| 共用資料 | 用途 | 比喻 |
|---|---|---|
| `std::num_put<char>::id` | iostream 印數字時，靠這個編號去 locale 裡找「數字格式化工具」 | 圖書館的索書號 |
| `std::string` 的「共用空字串」 | 所有空字串都指向同一塊共用的空白位置，釋放字串時會先檢查「這是不是那塊共用位置」，是的話就不釋放 | 大家共用的一個空箱子 |

Fullhan 在編譯 NPU 函式庫時，把這兩份資料**各複製了一份編進 `.a` 裡，而且標成「隱藏」（HIDDEN）**。

把這些 `.a` 直接 link 進我們的 `.so` 之後：

- **系統的 `libstdc++.so` 用的是正版**，我們 `.so` 裡的程式碼卻被綁到**廠商的私有副本**。
- **印數字時**：我們拿私有的索書號去查系統建立的目錄，查不到，就丟出 `std::bad_cast`。`ostream` 會自己把這個錯誤吃掉，**數字就默默地不見了**，也不會有任何錯誤訊息。
- **處理字串時**：系統建立的空字串指向正版的空箱子，我們的程式拿私有的空箱子比對，認為「這不是共用空箱子」，於是去釋放它。**釋放一塊不能釋放的靜態記憶體，程式就當機**（SIGSEGV）。如果方向反過來，可能不會馬上當機，而是悄悄弄壞 heap，之後才在不相干的地方出事。

**為什麼平常不容易發現**：只有在「字串跨過 `.so` 邊界傳遞」或「用 iostream 印數字」的時候才會出事。字串只在 `.so` 內部使用時，一切看起來都正常。

---

## 二、怎麼確認一個檔案有沒有這個問題

用 readelf 檢查這兩個符號：

```
arm-fhva12c-linux-uclibcgnueabihf-readelf -Ws <檔案> | grep -E '_ZNSt7num_putIcSt19ostreambuf_iteratorIcSt11char_traitsIcEEE2idE|_S_empty_rep_storage'
```

| 結果 | 意思 |
|---|---|
| `LOCAL` | **有問題**：這個檔案帶著私有副本 |
| `WEAK DEFAULT`、`GLOBAL DEFAULT`，或找不到這兩個符號 | 正常：執行時會和系統的 `libstdc++.so` 共用同一份 |

廠商 `.a` 本身的檢查結果，以這次 link 時使用的 `$(MPP)/linux/va12c/lib/npu/*.a` 和 `libmpi.a` 為準。

---

## 三、獨立驗證（不需要 mediad，也不需要 SDK）

### 驗證方法

- 寫了一顆很小的 `.so` 和一隻很小的執行檔，只做兩件事：用 `ostringstream` 印數字、在執行檔和 `.so` 之間傳遞 `std::string`。
- **同一份程式碼用三種方式 link**，比較三者的結果：

| 版本 | link 方式 |
|---|---|
| plain | 完全不含廠商程式碼（對照組） |
| static_vendor | 把廠商的 `npu/*.a` 和 `libmpi.a` 直接 link 進來（舊版 SDK 的做法） |
| isolated_vendor | 改為 link `libHermesII_npu_vendor.so`（v2.1.1 起 SDK 的做法） |

- 廠商程式碼只有 link 進來，**從頭到尾沒有被呼叫**，也沒有初始化 NPU。

### 符號檢查（readelf）

| 版本 | `num_put::id` / 空字串儲存區 |
|---|---|
| plain | `WEAK DEFAULT`（正常） |
| static_vendor | **`LOCAL`（私有副本）** |
| isolated_vendor | `WEAK DEFAULT`（正常） |

### 板子上的實測結果（2026/12/14）

| 測試 | plain | static_vendor | isolated_vendor |
|---|---|---|---|
| T0 執行檔自己印數字 | PASS | PASS | PASS |
| T1 `.so` 找得到數字格式化工具 | PASS | **FAIL** | PASS |
| T2 `.so` 取用格式化工具時不出錯 | PASS | **FAIL（丟出 bad_cast）** | PASS |
| T3 `.so` 印 `int=12345 double=0.25` | PASS | **FAIL（只印出 `int=`）** | PASS |
| T4 字串只在 `.so` 內部使用 | PASS | PASS | PASS |
| T5 執行檔的空字串交給 `.so` 賦值 | PASS | **CRASH（SIGSEGV）** | PASS |
| T6 `.so` 的空字串交給執行檔刪除 | PASS | PASS（沒有立刻當機，但記憶體可能已被弄壞） | PASS |
| **總結** | **PASS** | **重現問題，4 項失敗** | **PASS** |

**結論**：

- 只要把廠商的 `.a` 直接 link 進來，問題就會出現，即使完全沒呼叫廠商的任何函式。
- 改成透過 `libHermesII_npu_vendor.so` 之後，結果和完全不含廠商程式碼的版本一樣。

### 自己重現的方法

程式在 `experiments/vendor_std_repro/`。

```
# PC
make -C experiments/vendor_std_repro
# 板子（透過 NFS）
sh /nfs/HermesII_SDK/experiments/vendor_std_repro/build/run_repro.sh
```

結果會存在 `build/repro_result.txt`。這個測試不碰 NPU，mediad 正在執行也沒關係。

---

## 四、SDK 這邊怎麼避開

### 做法：把廠商的 `.a` 關進一顆獨立的 `.so`，只開放需要的 C 函式

![做法 A：vendor 隔離架構圖](做法A_vendor隔離架構圖.png)

```
  mediad
    │  只 link 這一顆
    ▼
  libHermesII_sdk.so          ← SDK 本體，C++ 程式碼只使用系統的 libstdc++.so
    │  自動載入（同一個目錄）
    ▼
  libHermesII_npu_vendor.so   ← 廠商的 .a 全部在這裡
                                 對外只開放 TY_* 和 FH_* 這兩組 C 函式
                                 夾帶的 std 私有副本全部關在裡面，外面看不到
```

### 具體步驟（`experiments/yolo_bg/Makefile.npu`）

**1. 把廠商的 `.a` 單獨 link 成 `libHermesII_npu_vendor.so`**

```makefile
VENDOR_ARCHIVES := $(MPP)/linux/va12c/lib/npu/*.a $(MPP)/linux/va12c/lib/libmpi.a
# SDK 實際用到的 14 個廠商 C 函式，強制從 .a 裡拉進來
VENDOR_ROOTS := -Wl,--undefined=TY_NPU_SysInit -Wl,--undefined=TY_NPU_ForwardAsync ...（共 14 個）

g++ -shared -Wl,-z,defs -Wl,-soname,libHermesII_npu_vendor.so \
    -Wl,--version-script=npu_vendor.exports \
    -o libHermesII_npu_vendor.so \
    $(VENDOR_ROOTS) -Wl,--start-group $(VENDOR_ARCHIVES) -Wl,--end-group -lpthread -lm -ldl
```

**2. 用 version script（`npu_vendor.exports`）只開放 C 函式，其他全部關起來**

```
{
    global:
        TY_*;
        FH_*;
    local:
        *;
};
```

`local: *;` 會把廠商夾帶的 `num_put::id`、空字串儲存區等 C++ 內部符號全部變成這顆 `.so` 的內部符號，外面的程式看不到，也不會綁到它們。

**3. `libHermesII_sdk.so` 只 link 這顆 vendor.so，不直接 link 任何廠商 `.a`**

```makefile
g++ -shared -Wl,-z,defs -o libHermesII_sdk.so $(SDK 的 .o) \
    -L. -lHermesII_npu_vendor -Wl,-rpath,'$ORIGIN' -lpthread -lm -ldl
```

- SDK 的 C++ 程式碼因此只會用到系統 `libstdc++.so` 的正版資料。
- SDK 和廠商之間只透過 C 函式（`TY_NPU_*`、`FH_SYS_*`）溝通。C 函式的參數裡沒有 `std::string` 或 iostream，所以兩邊的私有副本不會互相碰到。
- `-rpath,'$ORIGIN'` 讓 SDK 執行時自動在**自己所在的目錄**找 vendor.so，mediad 不需要任何額外設定。

### 仍然會看到、但不影響的現象

廠商自己的程式碼在載入模型時也會用 iostream，所以在廠商程式碼內部，同樣的 `bad_cast` 仍然會發生，只是被廠商的 ostream 自己接住了。

- 用 gdb 的 `catch throw` 會看到每次載入模型時都有一次 `__cxa_throw` / `bad_cast`。
- 這是廠商內部的事，**不會造成當機**，也不會影響 SDK。

---

## 五、對系統 team 的要求與建議

| # | 項目 | 原因 |
|---|---|---|
| 1 | mediad **只 link `libHermesII_sdk.so`**，不要 link `libHermesII_npu_vendor.so` | vendor.so 由 SDK 自動載入。mediad 直接 link 的話，vendor.so 開放的 `FH_*` 可能會蓋掉 mediad 自己 MPP 的同名函式 |
| 2 | `libHermesII_sdk.so` 和 `libHermesII_npu_vendor.so` 放在**同一個目錄**（例如 `/usr/lib`），更新時兩個一起換 | SDK 靠 `$ORIGIN` 在同一個目錄找 vendor.so |
| 3 | **建議檢查 mediad 本身**：如果 mediad 或系統端其他 C++ 的 `.so`，也把 Fullhan 的 `.a`（例如 `libmpi.a`、`npu/*.a`）直接 link 進去，就可能有一樣的問題。用第二節的 readelf 指令檢查 `/usr/bin/mediad`，出現 `LOCAL` 就表示有私有副本 | mediad 自己的程式碼裡，`std::string` 跨模組傳遞或 iostream 印數字時，也可能出現同樣的數字消失或當機 |
| 4 | 如果系統端也需要直接呼叫廠商的 NPU 或 MPP 函式，可以參考第四節的做法，把廠商的 `.a` 關進獨立的 `.so`，只開放 C 函式 | 從架構上避開 |

---

## 六、根本解法（需要廠商配合）

我們的做法只是把問題隔離起來，根本的解法要請 Fullhan 修改編譯方式：

- 重新編譯 NPU 和 MPP 函式庫時，**不要把 libstdc++ 的內部實作編進 `.a` 裡**。例如改成和系統一樣 link 共用的 `libstdc++.so`，或不要把這些符號設成 HIDDEN。
- 可以直接把 `experiments/vendor_std_repro/` 附給廠商。他們用同樣的指令就能重現，修改後也能用它來驗證。
