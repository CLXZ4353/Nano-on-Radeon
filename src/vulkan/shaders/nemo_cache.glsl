#ifdef NEMO_HALF
#define CACHE U16
#define LOAD(value) unpackHalf2x16(uint(value)).x
#define STORE(x) uint16_t(packHalf2x16(vec2(x, 0.0)))
#else
#define CACHE F32
#define LOAD(x) (x)
#define STORE(x) (x)
#endif
