namespace tileops {
__device__ __forceinline__ void tileops_w4_store_pair(void* address, unsigned value) {
    *static_cast<unsigned*>(address) = value;
}
}
