/* slimdeer: mozjpeg 4.1.5's jconfigint.h as its CMake build generates it, with the sizes taken from
 * the compiler's own macros so that it holds for every target (arm64, x86-64, wasm32). */

#define BUILD  "slimdeer"

#undef inline
#ifdef _MSC_VER
#define INLINE __forceinline
#define THREAD_LOCAL __declspec(thread)
#ifdef _WIN64
#define SIZEOF_SIZE_T 8
#else
#define SIZEOF_SIZE_T 4
#endif
#else
#define INLINE  __inline__ __attribute__((always_inline))
#define THREAD_LOCAL  __thread
#define SIZEOF_SIZE_T  __SIZEOF_SIZE_T__
#endif

#define PACKAGE_NAME  "mozjpeg"
#define VERSION  "4.1.5"

/* __builtin_ctzl counts in an unsigned long, which must be as wide as size_t */
#if defined(__SIZEOF_LONG__) && __SIZEOF_LONG__ == SIZEOF_SIZE_T
#define HAVE_BUILTIN_CTZL
#endif

#if defined(__has_attribute)
#if __has_attribute(fallthrough)
#define FALLTHROUGH  __attribute__((fallthrough));
#else
#define FALLTHROUGH
#endif
#else
#define FALLTHROUGH
#endif
