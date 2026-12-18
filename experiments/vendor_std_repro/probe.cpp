// Minimal shared object for the vendor-libstdc++ isolation repro.
// The SAME source is linked three ways (see Makefile); only the link differs:
//   plain           : no vendor code
//   static_vendor   : Fullhan NPU .a archives linked in directly (pre-v2.1.0 SDK style)
//   isolated_vendor : links libHermesII_npu_vendor.so (current SDK style)
// Nothing here initializes or touches the NPU; vendor code is only linked, never called.
#include <cstdio>
#include <locale>
#include <sstream>
#include <string>
#include <typeinfo>

extern "C" {

// 1 if the classic locale (built by the system libstdc++.so) has a num_put facet
// as seen from THIS .so's copy of std::num_put<char>::id.
int probe_has_num_put() {
    return std::has_facet<std::num_put<char>>(std::locale::classic()) ? 1 : 0;
}

// 1 if std::use_facet<num_put> throws std::bad_cast inside this .so.
int probe_use_facet_throws() {
    try {
        (void)std::use_facet<std::num_put<char>>(std::locale());
        return 0;
    } catch (const std::bad_cast&) {
        return 1;
    }
}

// Formats numbers with an ostringstream inside this .so (what SDK log code does).
// Returns 0 when the stream stays good; writes whatever text was produced to out.
int probe_format_numbers(char* out, int cap) {
    std::ostringstream os;
    os << "int=" << 12345 << " double=" << 0.25;
    std::snprintf(out, size_t(cap), "%s", os.str().c_str());
    return os.fail() ? 1 : 0;
}

// Caller passes an EMPTY std::string created in the executable; this .so assigns it.
// Assigning releases the old (empty) representation from inside the .so.
void probe_assign(std::string* s) {
    *s = "assigned inside probe .so (long enough to allocate a new rep)";
}

// Returns an EMPTY std::string created inside this .so; the executable deletes it.
std::string* probe_new_empty() {
    return new std::string();
}

// Creates and destroys empty strings entirely inside this .so (no boundary crossing).
int probe_local_strings() {
    for (int i = 0; i < 1000; ++i) {
        std::string a, b;
        a = b;
        b = "x";
        a.swap(b);
    }
    return 0;
}

}  // extern "C"
