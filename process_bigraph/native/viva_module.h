// Pilot C ABI. No Python or C++ objects cross this boundary.
#ifndef VIVA_MODULE_H
#define VIVA_MODULE_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
enum viva_dtype { VIVA_I64=1, VIVA_F64=2 };
typedef struct viva_view {
    uint32_t dtype, rank;       // rank 0 means scalar
    uint64_t shape[4];          // contiguous row-major, host memory for v1 pilot
    uint64_t generation, bytes;
    const void *data;           // immutable; valid until next advance or close
} viva_view;
typedef struct viva_module_v1 {
    uint32_t abi_version, struct_size;
    const char *name;
    void *(*create)(const char *config, char *err, size_t errcap);
    int (*advance)(void *, uint64_t begin, uint64_t end, char *,size_t);
    int (*read)(void *, const char *port, viva_view *, char *, size_t);
    // bind must synchronously consume/copy; must not retain a borrowed view.
    int (*bind)(void *, const char *port, const viva_view *, char *, size_t);
    void (*close)(void *);
} viva_module_v1;
typedef const viva_module_v1 *(*viva_get_module_fn)(void);
const viva_module_v1 *viva_get_module_v1(void);
#ifdef __cplusplus
}
#endif
#endif
