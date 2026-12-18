// NemoChonk Nano text execution for Gufo. No llama_context or llama_decode.
// Layout and layer equations follow the Mistral checkpoint and the MIT-licensed
// fakerybakery/llama.cpp f588180 Mistral5 reference. GGML supplies GPU ops.
#include "nano.hpp"
#include <ggml-cpp.h>
#include <ggml-backend.h>
#include <ggml-alloc.h>
#include <gguf.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace nano {
using T = ggml_tensor*;
constexpr int dim=3072, channels=16896, heads=24, latent=768, routes=10, layers=40;
constexpr int max_verify=int(max_draft)+1;
constexpr float eps=1e-5f;
static int round_context(int n) { return ((n+255)/256)*256; }
static void check(bool ok, const std::string &why) { if(!ok) throw std::runtime_error(why); }
static bool enabled(const char *key) {
    const char *value=std::getenv(key);
    return value && std::strcmp(value,"1")==0;
}
#ifdef NANO_HIP_MASK
const char *fill_device_mask(void *,int,int,int);
#endif
static void upload_mask(T mask,int window,int n,int start) {
#ifdef NANO_HIP_MASK
    if(enabled("NANO_GPU_MASK")) {
        check(mask->data && mask->type==GGML_TYPE_F16 && ggml_is_contiguous(mask) &&
              mask->ne[0]==window && mask->ne[1]==n && !ggml_backend_buffer_is_host(mask->buffer),
              "Invalid ROCm mask layout");
        if(auto err=fill_device_mask(mask->data,window,n,start))
            throw std::runtime_error(std::string("HIP mask: ")+err);
        return;
    }
#else
    check(!enabled("NANO_GPU_MASK"),"Rebuild with NEMOCHONK_HIP_MASK=ON");
#endif
    std::vector<uint16_t> bits(size_t(n)*window,0xfc00);
    for(int i=0;i<n;i++) std::fill_n(bits.data()+size_t(i)*window,start+i+1,0);
    ggml_backend_tensor_set(mask,bits.data(),0,bits.size()*sizeof(uint16_t));
}
struct History { T conv{}, rec{}, rec_hist{}, conv_hist{}, key{}, val{}, index{}; };
// Cache only the unallocated graph topology. Never replay a captured HIP
// launch with a new shape or round a window beyond the reference length.
struct PrefillTemplate {
    std::vector<std::pair<T,ggml_tensor>> original;
    std::vector<T> order;
    std::vector<std::pair<T,int>> dimensions;

    T track(T t,int axis) {
        dimensions.emplace_back(t,axis);
        return t;
    }
    void save(ggml_context *ctx,ggml_cgraph *graph,int window) {
        for(auto [t,axis]:dimensions)
            check(ggml_is_contiguous(t) && t->ne[axis]==window,"Unexpected prefill tensor layout");
        auto nodes=ggml_graph_nodes(graph);
        order.assign(nodes,nodes+ggml_graph_n_nodes(graph));
        for(auto t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))
            original.emplace_back(t,*t);
    }
    void restore(ggml_cgraph *graph,int window) {
        check(int(order.size())==ggml_graph_n_nodes(graph),"Changed prefill graph");
        std::copy(order.begin(),order.end(),ggml_graph_nodes(graph));
        for(const auto &[t,value]:original) *t=value;
        for(auto [t,axis]:dimensions) {
            t->ne[axis]=window;
            for(int i=axis+1;i<GGML_MAX_DIMS;i++) t->nb[i]=t->nb[i-1]*t->ne[i-1];
        }
    }
};
struct Graph {
    std::unique_ptr<PrefillTemplate> prefill;
    T track(T t,int axis) { return prefill ? prefill->track(t,axis) : t; }
    ggml_context_ptr storage;
    ggml_cgraph *graph{};
    T ids{}, embd_in{}, pos{}, mask{}, h_in{}, result{}, hidden{};
#ifdef NANO_DIAGNOSTICS
    std::vector<T> trace;
#endif
    int count=0, window=0;
    bool verify_mode=false;
    bool need_hidden=false;
    bool use_embd=false;
};
struct MtpMeta {
    int32_t mtp_at=0;
    int32_t pending_count=0;
    std::array<int32_t,max_draft> pending_tokens{};
    std::array<float,dim> last_hidden{};
    std::array<std::array<float,dim>,max_draft> pending_hiddens{};
};
struct Engine::Impl {
    ggml_backend_ptr device, cpu;
    ggml_context_ptr meta, mtp_meta, states;
    ggml_backend_buffer_ptr params, mtp_params, memory;
    std::unordered_map<std::string,T> tensors;
    std::array<History,layers> cache{};
    History mtp_cache{};
    Graph plan;
    std::array<Graph,max_verify> mtp_small{};
    Graph mtp_prefill;
    std::array<ggml_context_ptr,max_verify*max_verify> commit_ctx{};
    std::array<ggml_cgraph*,max_verify*max_verify> commit_graphs{};
    std::array<ggml_gallocr_ptr,max_verify*max_verify> commit_alloc{};
    ggml_backend_sched_ptr sched;
    std::array<ggml_backend_sched_ptr,max_verify> mtp_small_sched{};
    ggml_backend_sched_ptr mtp_prefill_sched;
    std::vector<float> logits=std::vector<float>(vocab_size);
    std::vector<float> mtp_logits_buf;
    std::vector<float> verify_logits_buf;
    std::vector<float> verify_hidden_buf;
    std::vector<float> scratch_hidden_buf;
    std::array<float,dim> mtp_draft_hidden{};
    std::array<int32_t,max_verify> verify_tokens{};
    MtpMeta mtp_meta_state{};
    int capacity, at=0, mtp_draft_pos=0, verify_count=0;
    bool mtp_enabled=false;
    size_t bytes=0, state_size=0;
    std::vector<T> save_order;

    void load_gguf_tensors(const std::string &path, ggml_context_ptr &out_meta,
                           ggml_backend_buffer_ptr &out_buf, int expected_count,
                           int expected_mxfp4, int expected_q8, const char *label) {
        ggml_context *raw=nullptr;
        gguf_context_ptr file(gguf_init_from_file(path.c_str(),{true,&raw}));
        out_meta.reset(raw);
        check(file && out_meta && gguf_get_n_tensors(file.get())==expected_count,
              std::string("Expected ")+label+" GGUF");
        std::ifstream stream(path,std::ios::binary);
        int experts=0, q8=0;
        for(int i=0;i<expected_count;i++) {
            auto name=gguf_get_tensor_name(file.get(),i);
            auto t=ggml_get_tensor(raw,name);
            check(t!=nullptr,"Missing tensor");
            tensors.emplace(name,t);
            experts+=t->type==GGML_TYPE_MXFP4;
            q8+=t->type==GGML_TYPE_Q8_0;
        }
        check(experts==expected_mxfp4 && q8==expected_q8,
              std::string("Wrong quantization or model for ")+label);
        out_buf.reset(ggml_backend_alloc_ctx_tensors(raw,device.get()));
        check(bool(out_buf),std::string("Cannot allocate ")+label+" weights");
        ggml_backend_buffer_set_usage(out_buf.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<char> chunk(32u<<20);
        for(int i=0;i<expected_count;i++) {
            T t=tensors.at(gguf_get_tensor_name(file.get(),i));
            stream.seekg(gguf_get_data_offset(file.get())+gguf_get_tensor_offset(file.get(),i));
            for(size_t off=0;off<ggml_nbytes(t);off+=chunk.size()) {
                const auto len=std::min(chunk.size(),ggml_nbytes(t)-off);
                check(bool(stream.read(chunk.data(),len)),"Short read of "+std::string(t->name));
                ggml_backend_tensor_set(t,chunk.data(),off,len);
                bytes+=len;
            }
        }
    }

    ggml_backend_sched_ptr make_sched(size_t graph_size) {
        ggml_backend_t backends[2]={device.get(),cpu.get()};
        ggml_backend_sched_ptr s(ggml_backend_sched_new(backends,nullptr,2,graph_size,false,true));
        check(bool(s),"Cannot create Nano scheduler");
        return s;
    }

    void build_commit_graphs() {
        constexpr int64_t state_elems=128*128*heads;
        // Indexed by (rec_slot_idx = (verify_count - 1 - m)) in 0..3 and conv m in 0..3:
        // Wait: conv depends on m (0..3) and rec depends on slot = 3*(verify_count - 1 - m).
        // Prebuild all 16 (m, rev) pairs (tiny 64-op copy graphs, 0 scratch bytes).
        for(int m=0;m<max_verify;m++) {
            for(int rev=0;rev<max_verify;rev++) {
                int idx=m*max_verify+rev;
                commit_ctx[idx].reset(ggml_init({4u<<20,nullptr,true}));
                auto *c=commit_ctx[idx].get();
                auto *g=ggml_new_graph_custom(c,512,false);
                const size_t rec_slot=size_t(3*rev);
                for(int l=0;l<layers;l++) {
                    auto &s=cache[l];
                    if(!s.conv) continue;
                    auto rec_src=ggml_view_1d(c,s.rec_hist,state_elems,rec_slot*state_elems*sizeof(float));
                    auto rec_dst=ggml_view_1d(c,s.rec,state_elems,0);
                    ggml_build_forward_expand(g,ggml_cpy(c,rec_src,rec_dst));
                    auto conv_src=ggml_view_2d(c,s.conv_hist,3,channels,s.conv_hist->nb[1],size_t(m+1)*sizeof(float));
                    ggml_build_forward_expand(g,ggml_cpy(c,conv_src,s.conv));
                }
                commit_graphs[idx]=g;
                commit_alloc[idx].reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(device.get())));
                check(ggml_gallocr_alloc_graph(commit_alloc[idx].get(),g),"Cannot allocate GDP commit graph");
            }
        }
    }

    explicit Impl(const std::string &path,int limit,const std::string &mtp_path):capacity(limit) {
        check(limit>0 && limit<=nano::max_context_tokens,"Nano context exceeds supported range");
        device.reset(ggml_backend_init_by_name("ROCm0",nullptr));
        check(bool(device),"No GPU backend");
        cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU,nullptr));
        check(bool(cpu),"No CPU backend");
        load_gguf_tensors(path,meta,params,1048,56,402,"Nano MXFP4/Q8_0");
        check(tensors.at("output.weight")->ne[1]==vocab_size,"Wrong vocabulary size");
        if(!mtp_path.empty()) {
            load_gguf_tensors(mtp_path,mtp_meta,mtp_params,27,2,12,"Nano MTP MXFP4/Q8_0");
            check(tensors.at("mtp.linear.weight")->ne[0]==2*dim && tensors.at("mtp.linear.weight")->ne[1]==dim,
                  "Wrong MTP projection shape");
            mtp_enabled=true;
            mtp_logits_buf.resize(vocab_size);
            verify_logits_buf.resize(size_t(max_verify)*vocab_size);
            verify_hidden_buf.resize(size_t(max_verify)*dim);
            scratch_hidden_buf.resize(size_t(batch_size)*dim);
        }
        states.reset(ggml_init({2u<<20,nullptr,true}));
        auto state=[&](ggml_type type,int x,int y,int z=1,bool saved=true){
            auto t=ggml_new_tensor_3d(states.get(),type,x,y,z);
            if(saved){save_order.push_back(t); state_size+=ggml_nbytes(t);}
            return t;
        };
        for(int l=0;l<layers;l++) {
            auto &s=cache[l];
            if(tensors.contains("blk."+std::to_string(l)+".ssm_a")) {
                s.conv=state(GGML_TYPE_F32,3,channels);
                s.rec=state(GGML_TYPE_F32,128,128,heads);
                if(mtp_enabled) {
                    // K = 3*(max_verify-1)+1 = 10 slots so GDN cache fusion writes directly into rec_hist.
                    s.rec_hist=state(GGML_TYPE_F32,128*128*heads,1,3*(max_verify-1)+1,false);
                    s.conv_hist=state(GGML_TYPE_F32,3+max_verify,channels,1,false);
                }
            } else {
                s.key=state(GGML_TYPE_F16,256,round_context(limit));
                s.val=state(GGML_TYPE_F16,256,round_context(limit));
                s.index=state(GGML_TYPE_F16,128,round_context(limit));
            }
        }
        if(mtp_enabled) {
            mtp_cache.key=state(GGML_TYPE_F16,256,round_context(limit));
            mtp_cache.val=state(GGML_TYPE_F16,256,round_context(limit));
            mtp_cache.index=state(GGML_TYPE_F16,128,round_context(limit));
        }
        memory.reset(ggml_backend_alloc_ctx_tensors(states.get(),device.get()));
        check(bool(memory),"Cannot allocate recurrent and attention cache");
        ggml_backend_buffer_clear(memory.get(),0);
        sched=make_sched(16384);
        if(mtp_enabled) {
            for(int i=0;i<max_verify;i++) mtp_small_sched[i]=make_sched(1024);
            mtp_prefill_sched=make_sched(1024);
            build_commit_graphs();
        }
        std::fprintf(stderr,"Nano: %s, %zu weight bytes, %zu state bytes%s\n",
                     ggml_backend_name(device.get()),bytes,state_size,
                     mtp_enabled?", mtp=on":"");
    }

    struct Builder {
        Impl &m;
        Graph &p;
        ggml_context *c;
        int n;
        std::string prefix;
        bool verify_mode=false;
        bool need_hidden=false;
        bool use_embd=false;
        T w(const std::string &name) { return m.tensors.at(prefix+name); }
        T mm(const std::string &key,T x) { return ggml_mul_mat(c,w(key+".weight"),x); }
        T rms(T x,const std::string &key) { return ggml_mul(c,ggml_rms_norm(c,x,eps),w(key+".weight")); }
        T stream(const std::string &key) {
            auto t=w(key+".weight");
            if(key.ends_with("retention"))t=ggml_scale_bias(c,ggml_sigmoid(c,ggml_scale(c,t,-1.f)),-.1f,1.f);
            else {t=ggml_sigmoid(c,t);if(key.ends_with("write"))t=ggml_scale(c,t,2.f);}
            return ggml_reshape_3d(c,t,1,1,3);
        }
        T read(T h,const std::string &tag) {
            auto mix=ggml_mul(c,h,stream(tag+"wide_res_read"+(tag.empty()?"out":"")));
            auto part=[&](int i){return ggml_view_2d(c,mix,dim,n,mix->nb[1],mix->nb[2]*i);};
            return ggml_add(c,ggml_add(c,part(0),part(1)),part(2));
        }
        T write(T h,T update,const std::string &tag) {
            auto a=ggml_mul(c,h,stream(tag+"_wide_res_retention"));
            auto b=ggml_mul(c,ggml_repeat_4d(c,update,dim,n,3,1),stream(tag+"_wide_res_write"));
            return ggml_add(c,a,b);
        }
        void commit(T t) { ggml_build_forward_expand(p.graph,t); }
        T activation(T x) { return ggml_sqr(c,ggml_relu(c,ggml_scale(c,ggml_tanh(c,ggml_scale(c,x,1.f/16)),16))); }
        T experts(T x) {
            auto probs=ggml_sigmoid(c,mm("ffn_gate_inp",x));
            auto ids=ggml_argsort_top_k(c,ggml_add(c,probs,w("exp_probs_b.bias")),routes);
            auto weights=ggml_reshape_2d(c,ggml_get_rows(c,ggml_reshape_3d(c,probs,1,512,n),ids),routes,n);
            weights=ggml_div(c,weights,ggml_clamp(c,ggml_sum_rows(c,weights),6.103515625e-5,INFINITY));
            weights=ggml_scale(c,ggml_reshape_3d(c,weights,1,routes,n),3.16f);
            // Keep the routing subgraph contiguous so GGML can fuse top-k.
            commit(weights);
            auto z=ggml_reshape_3d(c,mm("ffn_routed_down",x),latent,1,n);
            auto up=ggml_mul_mat_id(c,w("ffn_up_exps.weight"),z,ids);
            auto down=ggml_mul_mat_id(c,w("ffn_down_exps.weight"),activation(up),ids);
            auto all=ggml_mul(c,down,weights);
            auto part=[&](int i){return ggml_view_2d(c,all,latent,n,all->nb[2],i*all->nb[1]);};
            std::array<T,routes> parts;
            for(int i=0;i<routes;i++){parts[i]=part(i);commit(parts[i]);}
            auto sum=parts[0];
            for(int i=1;i<routes;i++){sum=ggml_add(c,sum,parts[i]);commit(sum);}
            return mm("ffn_routed_up",rms(sum,"ffn_routed_norm"));
        }
        T gdp(T x,History &s) {
            auto qkv=ggml_concat(c,ggml_concat(c,mm("attn_q",x),mm("attn_k",x),0),mm("attn_v",x),0);
            auto padded=ggml_concat(c,s.conv,ggml_transpose(c,qkv),0);
            if(verify_mode) {
                auto conv_dst=ggml_view_2d(c,s.conv_hist,3+n,channels,s.conv_hist->nb[1],0);
                commit(ggml_cpy(c,padded,conv_dst));
            } else {
                auto tail=ggml_view_2d(c,padded,3,channels,padded->nb[1],n*sizeof(float));
                auto store=ggml_view_2d(c,s.conv,3*channels,1,3*channels*sizeof(float),0);
                commit(ggml_cpy(c,tail,store));
            }
            auto conv=ggml_silu(c,ggml_ssm_conv(c,padded,w("ssm_conv1d.weight")));
            commit(conv);
            auto slice=[&](size_t offset,int width,int steps){
                return ggml_cont(c,ggml_view_4d(c,conv,width,steps,heads,n,width*4,width*steps*4,channels*4,offset*4));
            };
            auto unit=[&](T t){return ggml_scale(c,ggml_rms_norm(c,t,1.e-6f/128),1.f/std::sqrt(128.f));};
            auto triples=[&](T t){return ggml_reshape_3d(c,ggml_cont(c,ggml_permute(c,t,0,2,1,3)),t->ne[0],heads,3*n);};
            auto q=triples(ggml_repeat_4d(c,unit(slice(0,128,1)),128,3,heads,n));
            auto k=triples(unit(slice(dim,128,3)));
            auto v=triples(ggml_pad(c,slice(4*dim,64,3),64,0,0,0));
            auto g=ggml_mul(c,ggml_softplus(c,ggml_add(c,mm("ssm_alpha",x),w("ssm_dt.bias"))),w("ssm_a"));
            g=triples(ggml_pad(c,ggml_reshape_4d(c,g,1,1,heads,n),0,2,0,0));
            auto b=triples(ggml_reshape_4d(c,ggml_sigmoid(c,mm("ssm_beta",x)),1,3,heads,n));
            const size_t stride=128*heads*sizeof(float);
            constexpr int64_t state_elems=128*128*heads;
            T a=nullptr;
            if(verify_mode) {
                // Only need slots 0..3*(n-1): token j finishes at step 3*j+2 -> slot 3*(n-1-j).
                // Using K = 3*(n-1)+1 <= 3*n-2 enables ggml_cuda_try_gdn_cache_fusion (zero extra cpy!).
                const int64_t K=3*(n-1)+1;
                a=ggml_gated_delta_net(c,q,k,v,g,b,s.rec,K);
                auto src=ggml_view_3d(c,a,state_elems,1,K,state_elems*sizeof(float),state_elems*sizeof(float),size_t(3*n)*stride);
                auto dst=ggml_view_3d(c,s.rec_hist,state_elems,1,K,state_elems*sizeof(float),state_elems*sizeof(float),0);
                commit(ggml_cpy(c,src,dst));
            } else {
                a=ggml_gated_delta_net_ext(c,q,k,v,g,b,s.rec,nullptr,nullptr,nullptr,nullptr,false);
                auto rec_dst=ggml_view_3d(c,s.rec,state_elems,1,1,state_elems*sizeof(float),state_elems*sizeof(float),0);
                commit(ggml_cpy(c,ggml_view_1d(c,a,state_elems,3*n*stride),rec_dst));
            }
            auto y=ggml_cont(c,ggml_view_3d(c,a,64,heads,n,128*4,3*stride,2*stride));
            auto gate=ggml_silu(c,ggml_reshape_3d(c,mm("attn_gate",x),64,heads,n));
            auto norm=ggml_rms_norm(c,ggml_mul(c,y,gate),eps);
            return mm("ssm_out",ggml_mul(c,ggml_reshape_2d(c,norm,64*heads,n),w("ssm_norm.weight")));
        }
        T attention(T x,History &s) {
            auto append=[&](T dest,T rows){
                commit(ggml_set_rows(c,dest,rows,p.pos));
                return p.track(ggml_view_2d(c,dest,dest->ne[0],p.window,dest->nb[1],0),1);
            };
            auto ln=[&](T t,std::string name){return ggml_add(c,ggml_mul(c,ggml_norm(c,t,1e-6f),w(name+".weight")),w(name+".bias"));};
            auto ik=append(s.index,ln(mm("indexer.attn_k",x),"indexer.k_norm"));
            T mask=p.mask;
            if(p.window>2048) {
                auto iq=ggml_reshape_3d(c,mm("indexer.attn_q_b",ln(x,"indexer.q_norm")),128,4,n);
                auto iw=ggml_scale(c,mm("indexer.proj",x),1.f/std::sqrt(512.f));
                auto index=p.track(ggml_reshape_3d(c,ik,128,1,p.window),2);
                auto score=p.track(ggml_lightning_indexer(c,iq,index,iw,mask),0);
                auto ids=ggml_reshape_2d(c,ggml_cont(c,ggml_top_k(c,score,2048)),2048,n);
                mask=p.track(ggml_top_k_mask(c,mask,ids,nullptr,nullptr,nullptr),0);
            }
            auto key=append(s.key,mm("attn_k",x));
            auto val=append(s.val,mm("attn_v",x));
            auto q=ggml_permute(c,ggml_reshape_3d(c,mm("attn_q",x),256,16,n),0,2,1,3);
            auto y=ggml_flash_attn_ext(c,q,key,val,mask,1.f/16,0,0);
            ggml_flash_attn_ext_set_n_kv_max(y,std::min(p.window,2048));
            ggml_prec_set_acc(y,GGML_PREC_F32);
            return mm("attn_output",ggml_reshape_2d(c,y,4096,n));
        }
        void finalize(ggml_backend_sched_t target_sched) {
            ggml_backend_sched_reset(target_sched);
            for(T t:{p.ids,p.embd_in,p.pos,p.mask,p.h_in}) {
                if(t) ggml_backend_sched_set_tensor_backend(target_sched,t,m.device.get());
            }
            for(int i=0;i<ggml_graph_n_nodes(p.graph);i++) {
                auto node=ggml_graph_node(p.graph,i);
                check(ggml_backend_supports_op(m.device.get(),node),std::string("Unsupported GPU operation: ")+ggml_op_desc(node));
                ggml_backend_sched_set_tensor_backend(target_sched,node,m.device.get());
            }
            check(ggml_backend_sched_alloc_graph(target_sched,p.graph),"Cannot allocate Nano graph");
        }
        void build() {
            p.graph=ggml_new_graph_custom(c,16384,false);
            p.pos=ggml_new_tensor_1d(c,GGML_TYPE_I64,n);
            p.mask=p.track(ggml_new_tensor_2d(c,GGML_TYPE_F16,p.window,n),0);
            ggml_set_input(p.pos); ggml_set_input(p.mask);
            T emb=nullptr;
            if(use_embd) {
                p.embd_in=ggml_new_tensor_2d(c,GGML_TYPE_F32,dim,n);
                ggml_set_input(p.embd_in);
                emb=p.embd_in;
            } else {
                p.ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
                ggml_set_input(p.ids);
                emb=ggml_get_rows(c,w("token_embd.weight"),p.ids);
            }
            auto h=ggml_repeat_4d(c,emb,dim,n,3,1);
            for(int l=0;l<layers;l++) {
                prefix="blk."+std::to_string(l)+".";
                auto &s=m.cache[l];
                auto before=h;
                auto x=rms(read(h,"attn_"),"attn_norm");
                h=write(h,s.conv?gdp(x,s):attention(x,s),"attn");
#ifdef NANO_DIAGNOSTICS
                if(std::getenv("NANO_TRACE"))p.trace.push_back(h);
#endif
                if(!m.tensors.contains(prefix+"ffn_norm.weight")) continue;
                auto f=rms(read(h,"ffn_"),"ffn_norm");
                bool routed=m.tensors.contains(prefix+"ffn_gate_inp.weight");
                std::string suffix=routed?"_shexp":"";
                auto delta=mm("ffn_down"+suffix,activation(mm("ffn_up"+suffix,f)));
                if(routed)delta=ggml_add(c,experts(rms(read(before,"ffn_shortcut_"),"ffn_shortcut_norm")),delta);
                h=write(h,delta,"ffn");
#ifdef NANO_DIAGNOSTICS
                if(!p.trace.empty())p.trace.back()=h;
#endif
            }
#ifdef NANO_DIAGNOSTICS
            for(auto t:p.trace)ggml_set_output(t);
#endif
            prefix.clear();
            auto out=read(h,"");
            if(verify_mode) {
                p.hidden=rms(out,"output_norm");
                p.result=mm("output",p.hidden);
                ggml_set_output(p.hidden);
                ggml_set_output(p.result);
                commit(p.result);
            } else if(need_hidden) {
                p.hidden=rms(out,"output_norm");
                auto last=ggml_view_1d(c,p.hidden,dim,size_t(n-1)*p.hidden->nb[1]);
                p.result=mm("output",last);
                ggml_set_output(p.hidden);
                ggml_set_output(p.result);
                commit(p.result);
            } else {
                p.result=mm("output",rms(ggml_view_1d(c,out,dim,(n-1)*out->nb[1]),"output_norm"));
                ggml_set_output(p.result);
                commit(p.result);
            }
            if(p.prefill) p.prefill->save(c,p.graph,p.window);
            finalize(m.sched.get());
        }
        void build_mtp(ggml_backend_sched_t target_sched, bool compute_logits) {
            p.graph=ggml_new_graph_custom(c,1024,false);
            p.pos=ggml_new_tensor_1d(c,GGML_TYPE_I64,n);
            p.h_in=ggml_new_tensor_2d(c,GGML_TYPE_F32,dim,n);
            ggml_set_input(p.pos); ggml_set_input(p.h_in);
            if(compute_logits) {
                p.mask=p.track(ggml_new_tensor_2d(c,GGML_TYPE_F16,p.window,n),0);
                ggml_set_input(p.mask);
            }
            prefix="mtp.";
            T emb=nullptr;
            if(use_embd) {
                p.embd_in=ggml_new_tensor_2d(c,GGML_TYPE_F32,dim,n);
                ggml_set_input(p.embd_in);
                emb=p.embd_in;
            } else {
                p.ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
                ggml_set_input(p.ids);
                emb=ggml_get_rows(c,m.tensors.at("token_embd.weight"),p.ids);
            }
            auto e=rms(emb,"norm_e");
            auto h=rms(p.h_in,"norm_h");
            auto x=mm("linear",ggml_concat(c,e,h,0));
            auto normed_attn=rms(x,"attn_norm");
            if(!compute_logits) {
                // Prefill only needs to populate MTP's single-layer KV and indexer caches.
                auto ln=[&](T t,std::string name){return ggml_add(c,ggml_mul(c,ggml_norm(c,t,1e-6f),w(name+".weight")),w(name+".bias"));};
                commit(ggml_set_rows(c,m.mtp_cache.index,ln(mm("indexer.attn_k",normed_attn),"indexer.k_norm"),p.pos));
                commit(ggml_set_rows(c,m.mtp_cache.key,mm("attn_k",normed_attn),p.pos));
                commit(ggml_set_rows(c,m.mtp_cache.val,mm("attn_v",normed_attn),p.pos));
            } else {
                auto attn_out=attention(normed_attn,m.mtp_cache);
                auto res=ggml_add(c,x,attn_out);
                auto normed_ffn=rms(res,"ffn_norm");
                auto routed_in=rms(x,"ffn_shortcut_norm");
                auto shared_out=mm("ffn_down_shexp",activation(mm("ffn_up_shexp",normed_ffn)));
                auto routed_out=experts(routed_in);
                auto h_out=rms(ggml_add(c,res,ggml_add(c,routed_out,shared_out)),"norm");
                p.hidden=ggml_view_1d(c,h_out,dim,size_t(n-1)*h_out->nb[1]);
                p.result=ggml_mul_mat(c,m.tensors.at("output.weight"),p.hidden);
                ggml_set_output(p.hidden);
                ggml_set_output(p.result);
                commit(p.result);
            }
            finalize(target_sched);
        }
    };

    void run_mtp(int start_pos, std::span<const int32_t> ids, const float *embd_in, const float *h_in, bool compute_logits) {
        const bool use_embd=(embd_in!=nullptr);
        int n=int(ids.size());
        check(n>0 && start_pos>=0 && start_pos+n<=capacity,"Invalid MTP step");
        int win=compute_logits ? round_context(start_pos+n) : 0;
        Graph *gp=nullptr;
        ggml_backend_sched_t sp=nullptr;
        if(compute_logits && n<=max_verify && !use_embd) {
            gp=&mtp_small[n-1];
            sp=mtp_small_sched[n-1].get();
        } else {
            gp=&mtp_prefill;
            sp=mtp_prefill_sched.get();
        }
        if(gp->count!=n || gp->window!=win || gp->need_hidden!=compute_logits || gp->use_embd!=use_embd) {
            ggml_backend_sched_reset(sp);
            *gp={};
            gp->count=n;
            gp->window=win;
            gp->need_hidden=compute_logits;
            gp->use_embd=use_embd;
            gp->storage.reset(ggml_init({8u<<20,nullptr,true}));
            Builder{*this,*gp,gp->storage.get(),n,{},false,compute_logits,use_embd}.build_mtp(sp,compute_logits);
        }
        std::vector<int64_t> pos(n);
        std::iota(pos.begin(),pos.end(),start_pos);
        ggml_backend_tensor_set(gp->pos,pos.data(),0,size_t(n)*8);
        if(use_embd) ggml_backend_tensor_set(gp->embd_in,embd_in,0,size_t(n)*dim*sizeof(float));
        else ggml_backend_tensor_set(gp->ids,ids.data(),0,size_t(n)*4);
        ggml_backend_tensor_set(gp->h_in,h_in,0,size_t(n)*dim*sizeof(float));
        if(compute_logits) {
            upload_mask(gp->mask,win,n,start_pos);
        }
        check(ggml_backend_sched_graph_compute(sp,gp->graph)==GGML_STATUS_SUCCESS,"MTP GPU execution failed");
        if(compute_logits) {
            ggml_backend_tensor_get(gp->hidden,mtp_draft_hidden.data(),0,size_t(dim)*sizeof(float));
            ggml_backend_tensor_get(gp->result,mtp_logits_buf.data(),0,size_t(vocab_size)*sizeof(float));
            check(std::all_of(mtp_logits_buf.begin(),mtp_logits_buf.end(),[](float f){return std::isfinite(f);}),"Nonfinite MTP logits");
        }
    }

    void run_trunk(std::span<const int32_t> ids, std::span<const float> embd_in, bool verify_mode) {
        const bool use_embd=!embd_in.empty();
        int n=0;
        if(use_embd) {
            check(embd_in.size()%dim==0 && !verify_mode,"Invalid embedding step");
            n=int(embd_in.size()/dim);
        } else {
            n=int(ids.size());
            for(int32_t id:ids) check(uint32_t(id)<vocab_size,"Invalid token");
        }
        check(n>0 && n<=int(batch_size) && at+n<=capacity,"Invalid step size/context");
        if(verify_mode) check(mtp_enabled && n<=max_verify,"Invalid verify call");
        const bool need_hidden=mtp_enabled;
        const int win=round_context(at+n);
        // Only full text batches above the DSA transition share a topology.
        const bool reuse=enabled("NANO_REUSE_PREFILL") && n==int(batch_size) &&
                         !verify_mode && !use_embd && win>2048;
        if(reuse && plan.prefill && plan.window!=win) {
            ggml_backend_sched_reset(sched.get());
            plan.prefill->restore(plan.graph,win);
            plan.window=win;
            Builder{*this,plan,plan.storage.get(),n,{},false,need_hidden,false}.finalize(sched.get());
        } else if(n!=plan.count || win!=plan.window || verify_mode!=plan.verify_mode ||
           need_hidden!=plan.need_hidden || use_embd!=plan.use_embd) {
            ggml_backend_sched_reset(sched.get());
            plan={}; plan.count=n; plan.window=win; plan.verify_mode=verify_mode;
            plan.need_hidden=need_hidden; plan.use_embd=use_embd;
            if(reuse) plan.prefill=std::make_unique<PrefillTemplate>();
            plan.storage.reset(ggml_init({32u<<20,nullptr,true}));
            Builder{*this,plan,plan.storage.get(),n,{},verify_mode,need_hidden,use_embd}.build();
        }
        std::vector<int64_t> pos(n); std::iota(pos.begin(),pos.end(),at);
        ggml_backend_tensor_set(plan.pos,pos.data(),0,size_t(n)*8);
        if(use_embd) ggml_backend_tensor_set(plan.embd_in,embd_in.data(),0,size_t(n)*dim*sizeof(float));
        else ggml_backend_tensor_set(plan.ids,ids.data(),0,size_t(n)*4);
        upload_mask(plan.mask,win,n,at);
        check(ggml_backend_sched_graph_compute(sched.get(),plan.graph)==GGML_STATUS_SUCCESS,"GPU execution failed");
        if(verify_mode) {
            ggml_backend_tensor_get(plan.hidden,verify_hidden_buf.data(),0,size_t(n)*dim*sizeof(float));
            ggml_backend_tensor_get(plan.result,verify_logits_buf.data(),0,size_t(n)*vocab_size*sizeof(float));
            check(std::all_of(verify_logits_buf.begin(),verify_logits_buf.begin()+size_t(n)*vocab_size,
                              [](float f){return std::isfinite(f);}),"Nonfinite verify logits");
            std::copy_n(ids.data(),n,verify_tokens.data());
            verify_count=n;
            return;
        }
        ggml_backend_tensor_get(plan.result,logits.data(),0,logits.size()*4);
        if(need_hidden) {
            ggml_backend_tensor_get(plan.hidden,scratch_hidden_buf.data(),0,size_t(n)*dim*sizeof(float));
        }
#ifdef NANO_DIAGNOSTICS
        int index=0;
        for(auto t:plan.trace){std::vector<char> data(ggml_nbytes(t));ggml_backend_tensor_get(t,data.data(),0,data.size());std::ofstream("diagnostics/new-l_out-"+std::to_string(index++),std::ios::binary).write(data.data(),data.size());}
#endif
        check(std::all_of(logits.begin(),logits.end(),[](float f){return std::isfinite(f);}),"Nonfinite logits");
        const int prev_at=at;
        at+=n;
        if(mtp_enabled) {
            int pos_cur=mtp_meta_state.mtp_at;
            if(use_embd) {
                // Flush any pending text tokens from a prior speculative commit first.
                const int pc=mtp_meta_state.pending_count;
                if(prev_at>0 && pc>0) {
                    std::vector<int32_t> pids(pc);
                    std::vector<float> ph(size_t(pc)*dim);
                    for(int j=0;j<pc;j++) {
                        pids[j]=mtp_meta_state.pending_tokens[j];
                        std::memcpy(ph.data()+size_t(j)*dim,mtp_meta_state.pending_hiddens[j].data(),size_t(dim)*sizeof(float));
                    }
                    run_mtp(pos_cur,pids,nullptr,ph.data(),false);
                    pos_cur+=pc;
                }
                const int count=(prev_at==0)?(n-1):n;
                if(count>0) {
                    std::vector<float> sync_h(size_t(count)*dim);
                    const float *sync_e=nullptr;
                    if(prev_at==0) {
                        sync_e=embd_in.data()+dim;
                        std::memcpy(sync_h.data(),scratch_hidden_buf.data(),size_t(count)*dim*sizeof(float));
                    } else {
                        sync_e=embd_in.data();
                        std::memcpy(sync_h.data(),mtp_meta_state.last_hidden.data(),size_t(dim)*sizeof(float));
                        if(n>1) {
                            std::memcpy(sync_h.data()+dim,scratch_hidden_buf.data(),size_t(n-1)*dim*sizeof(float));
                        }
                    }
                    std::vector<int32_t> dummy_ids(count,0);
                    run_mtp(pos_cur,dummy_ids,sync_e,sync_h.data(),false);
                    pos_cur+=count;
                }
            } else {
                // Sync MTP KV cache up to at - 1 using true trunk hidden states.
                std::vector<int32_t> sync_ids;
                std::vector<float> sync_h;
                if(prev_at==0) {
                    if(n>1) {
                        sync_ids.assign(ids.begin()+1,ids.end());
                        sync_h.assign(scratch_hidden_buf.begin(),scratch_hidden_buf.begin()+size_t(n-1)*dim);
                    }
                } else {
                    const int pc=mtp_meta_state.pending_count;
                    sync_ids.reserve(size_t(pc+n));
                    sync_h.reserve(size_t(pc+n)*dim);
                    for(int j=0;j<pc;j++) {
                        sync_ids.push_back(mtp_meta_state.pending_tokens[j]);
                        sync_h.insert(sync_h.end(),mtp_meta_state.pending_hiddens[j].begin(),mtp_meta_state.pending_hiddens[j].end());
                    }
                    sync_ids.push_back(ids[0]);
                    sync_h.insert(sync_h.end(),mtp_meta_state.last_hidden.begin(),mtp_meta_state.last_hidden.end());
                    for(int j=1;j<n;j++) {
                        sync_ids.push_back(ids[j]);
                        sync_h.insert(sync_h.end(),scratch_hidden_buf.begin()+size_t(j-1)*dim,scratch_hidden_buf.begin()+size_t(j)*dim);
                    }
                }
                for(size_t off=0;off<sync_ids.size();off+=batch_size) {
                    size_t chunk=std::min(size_t(batch_size),sync_ids.size()-off);
                    run_mtp(pos_cur,std::span<const int32_t>(sync_ids.data()+off,chunk),nullptr,sync_h.data()+off*dim,false);
                    pos_cur+=int(chunk);
                }
            }
            mtp_meta_state.mtp_at=pos_cur;
            mtp_meta_state.pending_count=0;
            std::memcpy(mtp_meta_state.last_hidden.data(),
                        scratch_hidden_buf.data()+size_t(n-1)*dim,
                        size_t(dim)*sizeof(float));
            check(mtp_meta_state.mtp_at==at-1,"MTP prefill position invariant violated");
        }
    }

    std::span<const float> mtp_start(int32_t first_token) {
        check(mtp_enabled && at>0 && verify_count==0,"Invalid mtp_start");
        check(uint32_t(first_token)<vocab_size,"Invalid token");
        const int pc=mtp_meta_state.pending_count;
        const int count=pc+1;
        check(mtp_meta_state.mtp_at+count==at,"MTP position invariant violated");
        std::array<int32_t,max_verify> ids{};
        std::vector<float> h_buf(size_t(count)*dim);
        for(int j=0;j<pc;j++) {
            ids[j]=mtp_meta_state.pending_tokens[j];
            std::memcpy(h_buf.data()+size_t(j)*dim,mtp_meta_state.pending_hiddens[j].data(),size_t(dim)*sizeof(float));
        }
        ids[pc]=first_token;
        std::memcpy(h_buf.data()+size_t(pc)*dim,mtp_meta_state.last_hidden.data(),size_t(dim)*sizeof(float));
        run_mtp(mtp_meta_state.mtp_at,std::span<const int32_t>(ids.data(),count),nullptr,h_buf.data(),true);
        mtp_meta_state.mtp_at=at;
        mtp_meta_state.pending_count=0;
        mtp_draft_pos=at;
        return mtp_logits_buf;
    }

    std::span<const float> mtp_next(int32_t draft_token) {
        check(mtp_enabled && verify_count==0 && mtp_draft_pos<capacity,"Invalid mtp_next");
        check(uint32_t(draft_token)<vocab_size,"Invalid token");
        run_mtp(mtp_draft_pos,std::span<const int32_t>(&draft_token,1),nullptr,mtp_draft_hidden.data(),true);
        mtp_draft_pos++;
        return mtp_logits_buf;
    }

    void commit_verify(size_t accept_count) {
        check(verify_count>0 && accept_count>=1 && accept_count<=size_t(verify_count),"Invalid commit count");
        const int m=int(accept_count)-1;
        const int rev=verify_count-1-m;
        check(ggml_backend_graph_compute(device.get(),commit_graphs[m*max_verify+rev])==GGML_STATUS_SUCCESS,"GDP commit copy failed");
        at+=int(accept_count);
        std::memcpy(logits.data(),verify_logits_buf.data()+size_t(m)*vocab_size,size_t(vocab_size)*sizeof(float));
        std::memcpy(mtp_meta_state.last_hidden.data(),verify_hidden_buf.data()+size_t(m)*dim,size_t(dim)*sizeof(float));
        mtp_meta_state.pending_count=m;
        for(int j=0;j<m;j++) {
            mtp_meta_state.pending_tokens[j]=verify_tokens[j+1];
            std::memcpy(mtp_meta_state.pending_hiddens[j].data(),
                        verify_hidden_buf.data()+size_t(j)*dim,
                        size_t(dim)*sizeof(float));
        }
        verify_count=0;
        check(mtp_meta_state.mtp_at+mtp_meta_state.pending_count==at-1,"MTP commit invariant violated");
    }
};

Engine::Engine(const std::string &path,int capacity,const std::string &mtp_path)
    :impl(std::make_unique<Impl>(path,capacity,mtp_path)){}
Engine::~Engine()=default;
bool Engine::has_mtp()const{return impl->mtp_enabled;}
void Engine::reset(){
    impl->at=0; impl->verify_count=0; impl->mtp_draft_pos=0;
    impl->mtp_meta_state={};
    ggml_backend_buffer_clear(impl->memory.get(),0);
}
#ifdef NANO_PARITY_PROBE
// Exercise long-window shapes with synthetic KV state, never exposed in serving.
void Engine::reset_with_zero_prefix_for_test(int position) {
    check(position>0 && position<impl->capacity,"Bad synthetic prefix");
    reset();
    impl->at=position;
    impl->mtp_meta_state.mtp_at=position-1;
}
#endif
void Engine::step(std::span<const int32_t> tokens){
    check(impl->verify_count==0,"Uncommitted verify before step");
    impl->run_trunk(tokens,{},false);
}
void Engine::step_embd(std::span<const float> embd){
    check(impl->verify_count==0,"Uncommitted verify before step_embd");
    impl->run_trunk({},embd,false);
}
std::span<const float> Engine::mtp_start(int32_t first_token){return impl->mtp_start(first_token);}
std::span<const float> Engine::mtp_next(int32_t draft_token){return impl->mtp_next(draft_token);}
void Engine::verify(std::span<const int32_t> tokens){
    check(impl->verify_count==0,"Nested verify");
    impl->run_trunk(tokens,{},true);
}
std::span<const float> Engine::verify_logits(size_t row)const{
    check(row<size_t(impl->verify_count),"Verify row out of range");
    return std::span<const float>(impl->verify_logits_buf.data()+row*vocab_size,vocab_size);
}
void Engine::commit(size_t accept_count){impl->commit_verify(accept_count);}
std::span<const float> Engine::logits() const{return impl->logits;}
size_t Engine::position()const{return impl->at;}
size_t Engine::weights_bytes()const{return impl->bytes;}
size_t Engine::state_bytes()const{
    return impl->state_size+size_t(vocab_size)*4+(impl->mtp_enabled?sizeof(MtpMeta):0);
}
void Engine::save(std::span<std::byte> dst)const{
    check(impl->verify_count==0,"Cannot save during uncommitted verify");
    check(dst.size()==state_bytes(),"Invalid snapshot size");
    for(auto t:impl->save_order){ggml_backend_tensor_get(t,dst.data(),0,ggml_nbytes(t));dst=dst.subspan(ggml_nbytes(t));}
    std::memcpy(dst.data(),impl->logits.data(),size_t(vocab_size)*4);
    dst=dst.subspan(size_t(vocab_size)*4);
    if(impl->mtp_enabled) std::memcpy(dst.data(),&impl->mtp_meta_state,sizeof(MtpMeta));
}
void Engine::load(std::span<const std::byte> src,size_t position){
    check(src.size()==state_bytes() && position<=size_t(impl->capacity),"Invalid snapshot");
    for(auto t:impl->save_order){ggml_backend_tensor_set(t,src.data(),0,ggml_nbytes(t));src=src.subspan(ggml_nbytes(t));}
    std::memcpy(impl->logits.data(),src.data(),size_t(vocab_size)*4);
    src=src.subspan(size_t(vocab_size)*4);
    if(impl->mtp_enabled) std::memcpy(&impl->mtp_meta_state,src.data(),sizeof(MtpMeta));
    else impl->mtp_meta_state={};
    impl->at=int(position);
    impl->verify_count=0;
    impl->mtp_draft_pos=impl->mtp_meta_state.mtp_at;
}
}
