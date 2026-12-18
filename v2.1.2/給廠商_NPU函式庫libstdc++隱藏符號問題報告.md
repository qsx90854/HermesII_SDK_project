# 问题报告：NPU / MPP 库内含 HIDDEN 的 libstdc++ 内部符号，导致链接方程序 iostream 失效与 std::string 崩溃

**报告日期**：2026-12-14
**平台**：FH VA12C（Cortex-A7）
**附件**：`vendor_std_repro/`（独立复现程序，含源码、Makefile 和已编译的板端执行文件）

---

## 1. 问题摘要

MPP SDK 提供的 NPU 库（`lib/npu/*.a`、`*.so`）在编译时，把 libstdc++ 的部分内部模板静态数据实例化进了库里，并且标成 **WEAK + HIDDEN**。以下符号已确认：

| 符号（mangled） | 含义 |
|---|---|
| `_ZNSt7num_putIcSt19ostreambuf_iteratorIcSt11char_traitsIcEEE2idE` | `std::num_put<char>::id` |
| `_ZNSt7num_getIcSt19istreambuf_iteratorIcSt11char_traitsIcEEE2idE` | `std::num_get<char>::id` |
| `_ZNSt8numpunctIcE2idE` | `std::numpunct<char>::id` |
| `_ZNSs4_Rep20_S_empty_rep_storageE` | `std::string` 共享空字符串存储（COW ABI） |

这些符号按 C++ 语义，整个进程**只能有一份**，由 `libstdc++.so.6` 提供。

- 客户的共享库或程序只要**直接链接这些 `.a`**，就会得到一份私有副本。
- 结果是 iostream 数字输出失败（`std::bad_cast`），`std::string` 跨模块传递时崩溃（SIGSEGV）。
- **不需要调用任何 NPU / MPP 函数**，只要链接进来就会发生。

---

## 2. 环境

| 项目 | 内容 |
|---|---|
| Toolchain | `arm-fhva12c-linux-uclibcgnueabihf-b5`（`.comment`：`GCC: (arm-uclibc-ng_20241125) 10.5.0`） |
| libstdc++ 配置（`bits/c++config.h`） | `_GLIBCXX_HAVE_ATTRIBUTE_VISIBILITY 0`、`_GLIBCXX_EXTERN_TEMPLATE 0`、`_GLIBCXX_USE_CXX11_ABI 0` |
| MPI 版本（板端 log） | `v1.0.0 (IPC_V2.0.0.P6_20251201-1-gd3974b5-dev)` |
| 相关库 | `linux/va12c/lib/npu/*.a`、`*.so`、`linux/va12c/lib/libmpi.a` |

---

## 3. 受影响的库

用 `readelf -Ws` 检查，下列静态库都定义了上述 `WEAK HIDDEN` 符号（括号内为符号条目数）：

```
npu/libdcl_runtime.a (176)   npu/libdrv_dp2000.a (128)   npu/libdcl_utils.a (64)
npu/libdcl_ioctl.a (36)      npu/libstream_sched.a (30)  npu/libdcl_memory.a (20)
npu/libhcp_model.a (10)      npu/libmdl_parse.a (10)     npu/libty_aiisp.a (10)
npu/libhcp_ive.a (2)         npu/libhcp_npu.a (2)
```

示例（`libhcp_npu.a`）：

```
96: 00000000    16 OBJECT  WEAK   HIDDEN    32 _ZNSs4_Rep20_S_empty_rep_storageE
```

动态库也有同样的情况。这些符号在 `.so` 内部变成 `LOCAL`，也就是库内的私有副本：

```
== npu/libdcl_runtime.so
  2793: 00073664    16 OBJECT  LOCAL  DEFAULT   25 _ZNSs4_Rep20_S_empty_rep_storageE
  2811: 000736dc     4 OBJECT  LOCAL  DEFAULT   25 _ZNSt7num_putIcSt19ostreambuf_iteratorIcSt11char_traitsIcEEE2idE
== npu/libhcp_npu.so
   167: 000091f4    16 OBJECT  LOCAL  DEFAULT   22 _ZNSs4_Rep20_S_empty_rep_storageE
```

---

## 4. 推测的成因

以下三点同时成立时，就会出现这个问题：

1. **Toolchain 的 libstdc++ 配置为 `_GLIBCXX_EXTERN_TEMPLATE 0`**：`std::num_put<char>`、`std::basic_string<char>` 等模板没有 `extern template` 声明，每个使用它们的编译单元都会自行实例化，包括其中的静态数据成员 `id` 和 `_S_empty_rep_storage`。
2. **Toolchain 的 libstdc++ 配置为 `_GLIBCXX_HAVE_ATTRIBUTE_VISIBILITY 0`**：`namespace std` 没有带 `visibility("default")` 属性，因此 std 模板的实例化会跟随编译选项的默认可见性。
3. **NPU / MPP 库编译时使用了 `-fvisibility=hidden`**（或类似的可见性控制）：于是条件 1 产生的 std 模板实例都被标成 HIDDEN。

在正常的 GCC / glibc toolchain 上，条件 1 和 2 都是开启的，std 的模板会从 `libstdc++.so` 取得，即使使用 `-fvisibility=hidden` 也不会产生私有副本。

作为对照，我们自己使用同一个 toolchain、但不加 `-fvisibility=hidden` 编译的代码，这些符号是 `WEAK DEFAULT`，运行时会与 `libstdc++.so` 合并成同一份，没有问题。

---

## 5. 失效机制

### 5.1 iostream 数字输出失败

1. `libstdc++.so` 建立 classic locale 时，用的是它自己的 `num_put<char>::id` 编号来登记 facet。
2. 链接了私有副本的模块，拿另一个从未登记过的 id 去查 facet：`has_facet` 返回 false，`use_facet` 抛出 `std::bad_cast`。
3. `ostream::operator<<(int)` 在内部捕获这个异常并设置 badbit：数字没有输出，也没有任何错误提示。

### 5.2 std::string 崩溃（COW ABI）

- 空字符串都指向共享的 `_S_empty_rep_storage`。释放时，`_M_dispose()` 会先比较「这是不是共享空字符串」，是的话就不释放。
- 两个模块各有一份存储时：模块 A 产生的空字符串，交给模块 B 赋值或析构，B 拿自己那份存储比较，判断为「不是共享空字符串」，于是对静态存储做引用计数递减并 `free()`。
- 结果是 SIGSEGV 或 heap 损坏。

### 5.3 对 NPU 库自身的影响

NPU 库内部使用 iostream 输出数字时，也会遇到同样的 `bad_cast`。我们在 gdb 中观察到：每次加载模型时，库内部都会抛出一次 `std::bad_cast`，由库自己的 ostream 捕获。目前没有造成崩溃，但库内部这类日志的数字输出应该是失效的。

---

## 6. 复现方法

附件 `vendor_std_repro/` 的内容：

- `probe.cpp`：一个很小的 `.so`。它只用 `ostringstream` 输出数字，以及与主程序之间传递 `std::string`；**不调用任何 NPU / MPP 函数**。
- `main.cpp`：用 `dlopen` 加载指定的 `.so`，执行 7 项测试。每项都在 fork 出来的子进程里执行，崩溃也能记录下来。
- **同一份 `probe.cpp` 用三种方式链接**：

| 版本 | 链接方式 |
|---|---|
| `libprobe_plain.so` | 不链接 NPU 库（对照组） |
| `libprobe_static_vendor.so` | 直接链接 `npu/*.a` 和 `libmpi.a` |
| `libprobe_isolated_vendor.so` | 只经由我们的隔离库间接使用 NPU 库（见第 8 节） |

### 编译与执行

```
make -C vendor_std_repro CROSS=<toolchain 前缀> MPP=<MPP SDK 路径>
# 板端
sh vendor_std_repro/build/run_repro.sh
```

附件的 `build/` 目录里已经有编译好的板端文件，可以直接在板上执行。

### 板端实测结果（2026-12-14）

| 测试 | plain | static_vendor | isolated_vendor |
|---|---|---|---|
| T0 主程序输出 `int=12345 double=0.25` | PASS | PASS | PASS |
| T1 `.so` 中 `has_facet<num_put>(classic)` | PASS | **FAIL（= 0）** | PASS |
| T2 `.so` 中 `use_facet<num_put>` | PASS | **FAIL（抛 bad_cast）** | PASS |
| T3 `.so` 中 `ostringstream << 12345 << 0.25` | PASS | **FAIL（输出只有 `int=`，badbit）** | PASS |
| T4 `std::string` 只在 `.so` 内使用 | PASS | PASS | PASS |
| T5 主程序的空 `std::string` 在 `.so` 内赋值 | PASS | **CRASH（SIGSEGV）** | PASS |
| T6 `.so` 产生的空 `std::string` 由主程序 delete | PASS | PASS（没有立即崩溃，但会对静态存储执行 free） | PASS |

readelf 检查结果：`static_vendor` 中两个关键符号是 `LOCAL`，`plain` 和 `isolated_vendor` 中都是 `WEAK DEFAULT`。

---

## 7. 修复建议（请 Fullhan 评估）

以下任一种做法都可以修复。

1. **（建议）不要对含 C++ STL 的代码使用 `-fvisibility=hidden`。**
   - 导出控制改为在链接 `.so` 时使用 version script（只导出 `TY_*` / `FH_*`）。
   - 或者只在公开的 C API 上加 `__attribute__((visibility("default")))`，同时不让 std 模板实例跟着变成 hidden。
2. **修正 toolchain 的 libstdc++ 配置**：让 `_GLIBCXX_HAVE_ATTRIBUTE_VISIBILITY` 为 1，`namespace std` 就会强制 default visibility；同时启用 extern template，让 std 模板改由 `libstdc++.so` 提供。然后重新编译 NPU / MPP 库。
3. 如果暂时无法修改编译方式，至少在发布的 `.a` 中，把这些 std 模板实例的可见性改回 default。例如在 `#include` 标准库头文件前后加上 `#pragma GCC visibility push(default)` / `pop`。

### 修复后的验证方式

- `readelf -Ws` 检查新发布的 `.a` / `.so`：上述符号不应再出现 `HIDDEN` 或 `LOCAL`，应该是 `WEAK DEFAULT` 或 `UND`。
- 用附件重新编译 `libprobe_static_vendor.so`，板端执行 T0～T6 应该全部 PASS。

---

## 8. 我们目前的临时规避方式（供参考）

在供应商修复之前，我们是这样隔离的：

1. 把 `npu/*.a` 和 `libmpi.a` 单独链接成一个共享库。
2. 用 version script 只导出 C 接口：

   ```
   { global: TY_*; FH_*; local: *; };
   ```

3. 我们自己的 C++ 代码只链接这个隔离库，与 NPU 库之间只经由 C 函数交互。参数里没有任何 STL 类型。

这样 NPU 库的私有副本就被限制在隔离库内部，不再影响链接方的代码，复现结果中的 `isolated_vendor` 就是这种做法。不过这只是绕开问题：NPU 库内部的 iostream 数字输出仍然会失效（见 5.3），而且每个使用 NPU 库的客户都需要自行做同样的隔离。因此仍然希望能从库的编译方式上修复。

---

## 9. 需要 Fullhan 回复的事项

1. 确认 NPU / MPP 库的编译是否使用了 `-fvisibility=hidden`，或其他可见性控制选项。
2. 是否能提供修复后的库，以及预计时间。
3. 修复期间，是否有官方建议的链接方式。
