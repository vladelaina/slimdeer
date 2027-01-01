// vlcom: wasm32 has no C library; nothing vlcom builds sets errno.
#ifndef vlcom_ERRNO_H_
#define vlcom_ERRNO_H_
extern int errno;
#define EINVAL 22
#define ERANGE 34
#endif
