#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <stdexcept>

namespace nano { const char *fill_device_mask(void *,int,int,int); }

static void require(hipError_t e) {
    if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
int main() {
    require(hipSetDevice(0));
    uint16_t *device=nullptr;
    require(hipMalloc(reinterpret_cast<void **>(&device),size_t(524288)*256*2));
    int tests=0;
    auto test=[&](int end,int n) {
        const int start=end-n, window=((end+255)/256)*256;
        std::vector<uint16_t> expected(size_t(window)*n,0xfc00),actual(expected.size());
        for(int i=0;i<n;i++) std::fill_n(expected.data()+size_t(i)*window,start+i+1,0);
        if(auto err=nano::fill_device_mask(device,window,n,start)) throw std::runtime_error(err);
        require(hipMemcpy(actual.data(),device,actual.size()*2,hipMemcpyDeviceToHost));
        if(actual!=expected) {
            std::fprintf(stderr,"Mismatch at end=%d n=%d\n",end,n);
            throw std::runtime_error("mask differs");
        }
        ++tests;
    };
    for(int i=1;i<=256;i++) test(i+(i*77)%4096,i);
    for(int end:{524288,262145,262144,2049,2048,257,524287})
        for(int n:{256,1,4,3,2,127}) test(end,n);
    require(hipFree(device));
    std::printf("PASS: %d HIP mask comparisons\n",tests);
}
