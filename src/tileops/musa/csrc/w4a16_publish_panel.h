#pragma once

namespace tileops {
__device__ __forceinline__ void w4a16_publish_panel() {
    __threadfence_block();
}
}
