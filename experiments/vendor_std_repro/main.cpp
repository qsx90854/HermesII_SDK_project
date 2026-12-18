// Standalone runner for the vendor-libstdc++ isolation repro.
// Usage: std_repro /path/to/libprobe_xxx.so
// Each test runs in a forked child so a crash (SIGSEGV/SIGABRT) is reported, not fatal.
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>

namespace {
int (*has_num_put)();
int (*use_facet_throws)();
int (*format_numbers)(char*, int);
void (*assign)(std::string*);
std::string* (*new_empty)();
int (*local_strings)();

// Child exit code: 0 = PASS, 1 = FAIL (wrong result). A signal = CRASH.
int t_exe_baseline() {
    std::ostringstream os;
    os << "int=" << 12345 << " double=" << 0.25;
    std::printf("    executable formats: [%s]\n", os.str().c_str());
    return os.str() == "int=12345 double=0.25" ? 0 : 1;
}
int t_has_num_put() {
    int v = has_num_put();
    std::printf("    has_facet<num_put> in .so = %d (expect 1)\n", v);
    return v == 1 ? 0 : 1;
}
int t_use_facet() {
    int v = use_facet_throws();
    std::printf("    use_facet<num_put> threw bad_cast = %d (expect 0)\n", v);
    return v == 0 ? 0 : 1;
}
int t_format() {
    char buf[128] = {};
    int failed = format_numbers(buf, sizeof(buf));
    std::printf("    .so formats: [%s] stream_fail=%d (expect [int=12345 double=0.25], 0)\n", buf, failed);
    return (!failed && std::strcmp(buf, "int=12345 double=0.25") == 0) ? 0 : 1;
}
int t_assign() {
    std::string s;  // empty string from the executable / system libstdc++
    assign(&s);
    std::printf("    after assign: [%s]\n", s.c_str());
    // Exercise the heap after a possibly bad free of static storage.
    for (int i = 0; i < 1000; ++i) { std::string t(100, 'a'); t += "b"; }
    return 0;
}
int t_new_empty() {
    std::string* p = new_empty();  // empty string made inside the .so
    delete p;                      // destroyed by the executable
    for (int i = 0; i < 1000; ++i) { std::string t(100, 'a'); t += "b"; }
    std::printf("    delete of .so-created empty string returned\n");
    return 0;
}
int t_local() { return local_strings(); }

int run(const char* name, int (*fn)()) {
    std::printf("[TEST] %s\n", name);
    std::fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) { int rc = fn(); std::fflush(stdout); _exit(rc); }
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        std::printf("  => CRASH (signal %d: %s)\n", WTERMSIG(status), strsignal(WTERMSIG(status)));
        return 1;
    }
    int rc = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    std::printf("  => %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc ? 1 : 0;
}

template <class F> bool load(void* h, const char* sym, F& out) {
    out = reinterpret_cast<F>(dlsym(h, sym));
    if (!out) std::fprintf(stderr, "missing symbol %s: %s\n", sym, dlerror());
    return out != nullptr;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "Usage: %s /path/to/libprobe_xxx.so\n", argv[0]); return 2; }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== %s ====\n", argv[1]);
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 2; }
    if (!load(h, "probe_has_num_put", has_num_put) || !load(h, "probe_use_facet_throws", use_facet_throws) ||
        !load(h, "probe_format_numbers", format_numbers) || !load(h, "probe_assign", assign) ||
        !load(h, "probe_new_empty", new_empty) || !load(h, "probe_local_strings", local_strings))
        return 2;

    int bad = 0;
    bad += run("T0 executable formats numbers (baseline)", t_exe_baseline);
    bad += run("T1 .so sees num_put facet in classic locale", t_has_num_put);
    bad += run("T2 .so use_facet<num_put> does not throw bad_cast", t_use_facet);
    bad += run("T3 .so formats numbers with ostringstream", t_format);
    bad += run("T4 .so strings used only inside .so", t_local);
    bad += run("T5 executable empty string assigned inside .so", t_assign);
    bad += run("T6 .so empty string deleted by executable", t_new_empty);
    std::printf("RESULT %s: %s (%d failing tests)\n", argv[1], bad ? "REPRODUCED / FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
