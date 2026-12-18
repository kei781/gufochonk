#include "../nano.hpp"
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <array>
#include <cmath>
using namespace std;
int main(int argc,char** argv) {
    if(argc!=5) return 2;
    const int total=stoi(argv[3]);
    if(total<1 || total>524288) return 2;
    llama_backend_init();
    ::nano::Engine e(argv[1],524288,argv[2]);
    ofstream out(argv[4],ios::binary);
    out.exceptions(ios::badbit|ios::failbit);
    auto dump=[&](span<const float> x){
        if(x.size()!=::nano::vocab_size || !all_of(x.begin(),x.end(),[](float v){return isfinite(v);}))
            throw runtime_error("invalid logits");
        out.write(reinterpret_cast<const char*>(x.data()),x.size_bytes());
        return int32_t(max_element(x.begin(),x.end())-x.begin());
    };
    double elapsed=0, interval=0;
    int from=0;
    uint32_t seed=713;
    for(int p=0;p<total;){
        const int n=min(256,total-p);
        vector<int32_t> ids(n);
        for(auto &v:ids){seed=seed*1664525u+1013904223u;v=1000+(seed%60000);}
        const auto t=chrono::steady_clock::now();
        e.step(ids);
        const auto seconds=chrono::duration<double>(chrono::steady_clock::now()-t).count();
        elapsed+=seconds; interval+=seconds;
        p+=n;
        dump(e.logits());
        if(p%32768==0 || p==total) {
            cerr<<p<<" tokens, cumulative prefill "<<p/elapsed<<" t/s, interval "<<(p-from)/interval<<" t/s\n";
            from=p; interval=0;
        }
    }
    if(total<=524284){
        array<int32_t,4> c{};
        c[0]=dump(e.logits());
        c[1]=dump(e.mtp_start(c[0]));
        c[2]=dump(e.mtp_next(c[1]));
        c[3]=dump(e.mtp_next(c[2]));
        e.verify(c);
        for(int j=0;j<4;j++)dump(e.verify_logits(j));
        e.commit(1);
        dump(e.logits());
    }
    // Revisit an earlier DSA window after reset, including a partial batch.
    e.reset();
    vector<int32_t> again(256,1234);
    for(int i=0;i<11;i++) { e.step(again); dump(e.logits()); }
    e.step(span(again).first(7)); dump(e.logits());
#ifdef NANO_PARITY_PROBE
    // Timing and parity at the end of a 512K window, not long-context accuracy.
    for(int end:{262144,524288}) {
        e.reset_with_zero_prefix_for_test(end-8*256);
        double sec=0;
        for(int j=0;j<8;j++) {
            auto start=chrono::steady_clock::now();
            e.step(again);
            sec+=chrono::duration<double>(chrono::steady_clock::now()-start).count();
            dump(e.logits());
        }
        cerr<<"zero-prefix window "<<end<<" last 2048 tokens: "<<2048/sec<<" t/s\n";
    }
#endif
    out.close();
}
