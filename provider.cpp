#include "cache.hpp"
#include <gufo/ext/registry.hpp>
#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <llama.h>
#include <mtmd.h>
#include <mtmd-helper.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>

namespace gufo::nano_ext {
using Token=ext::TextRunnerToken;
using Tokens=std::vector<Token>;
using Json=nlohmann::ordered_json;
using View=std::string_view;
constexpr View call_marker="<nano_call>";

// Gufo's tool scanner requires '<' in its opening marker. Map only the
// dedicated Tekken control piece, never a substring of an ordinary piece.
void scan(View text,std::span<const View>,std::vector<ext::ScannedToolCall>*calls,
          std::vector<std::pair<size_t,size_t>>*spans,bool partial) {
    for(size_t cursor=0;;) {
        auto start=text.find(call_marker,cursor);
        if(start==View::npos)return;
        auto name=start+call_marker.size();
        auto args=text.find("[ARGS]",name);
        if(args==View::npos)return;
        auto endname=std::min(args,text.find("[CALL_ID]",name));
        ext::ScannedToolCall call;call.name=std::string(text.substr(name,endname-name));
        cursor=args+6;
        while(cursor<text.size() && std::isspace((unsigned char)text[cursor]))cursor++;
        if(cursor==text.size()||text[cursor]!='{')return;
        bool quote=false,escape=false; int depth=0;
        size_t body=cursor;
        for(;cursor<text.size();++cursor){
            char ch=text[cursor];
            if(escape){escape=false;continue;}
            if(quote && ch=='\\'){escape=true;continue;}
            if(ch=='"'){quote=!quote;continue;}
            if(quote)continue;
            if(ch=='{')++depth;
            if(ch=='}' && --depth==0){cursor++;break;}
        }
        if(depth!=0){if(partial)calls->push_back(std::move(call));return;}
        auto parsed=Json::parse(text.substr(body,cursor-body),nullptr,false);
        if(!parsed.is_object())return;
        for(auto &[key,v]:parsed.items())call.arguments.push_back({key,v.is_string()?v.get<std::string>():v.dump(),v.is_string()});
        call.valid=call.complete=true;calls->push_back(std::move(call));spans->emplace_back(start,cursor);
    }
}
struct ChunkDeleter { void operator()(mtmd_input_chunk *p)const noexcept{if(p)mtmd_input_chunk_free(p);} };
struct ImageSpan {
    size_t offset=0;
    size_t n_tokens=0;
    std::unique_ptr<mtmd_input_chunk,ChunkDeleter> chunk;
    std::string sha256;
    mutable std::vector<float> embd;
};
struct NanoPromptContext final : ext::TextPromptContext {
    std::vector<ImageSpan> images;
    mutable std::mutex encode_mu;
};
static constexpr Token kImgPlaceholderToken=10; // Tekken v15 [IMG]

class Runner final : public ext::TextModelRunner {
    std::unique_ptr<llama_model,decltype(&llama_model_free)> vocab_model{nullptr,llama_model_free};
    std::unique_ptr<mtmd_context,decltype(&mtmd_free)> vision{nullptr,mtmd_free};
    mutable std::mutex vision_mu;
    size_t vision_bytes=0;
    std::string vision_identity;
    const llama_vocab* vocab;
    uint32_t capacity;
    uint32_t draft_limit=0;
    std::shared_ptr<nano::Engine> engine;
    Tokens tokenize(View text,bool control)const{
        if(text.empty())return {};
        if(text.size()>size_t(INT32_MAX-2))throw std::length_error("oversize prompt");
        std::vector<int32_t> ids(text.size()+2);
        int n=llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,control);
        if(n<0)throw std::runtime_error("Tekken tokenization failed");
        return {ids.begin(),ids.begin()+n};
    }
    std::string piece(Token t)const{
        std::array<char,4096> buf;
        int n=llama_token_to_piece(vocab,t,buf.data(),buf.size(),0,true);
        if(n<0)throw std::runtime_error("Invalid token piece");
        View v(buf.data(),size_t(n));return std::string(v=="[TOOL_CALLS]"?call_marker:v);
    }
    static bool has_images(const ext::ChatRequest &r){
        return std::any_of(r.messages.begin(),r.messages.end(),[](const auto &m){return !m.images.empty();});
    }
    void append_image(const ext::ChatMessage::ImagePart &img,Tokens &out,std::vector<ImageSpan> &spans)const{
        if(!vision)throw std::invalid_argument("Nano image input requires --mmproj");
        if(!img.bytes||img.bytes->empty())throw std::invalid_argument("Empty image payload");
        auto opt=mtmd_helper_init_opt_default();
        auto wrapped=mtmd_helper_bitmap_init_from_buf(vision.get(),img.bytes->data(),img.bytes->size(),false,opt);
        if(!wrapped.bitmap||wrapped.video_ctx){
            if(wrapped.bitmap)mtmd_bitmap_free(wrapped.bitmap);
            throw std::invalid_argument("Unsupported or invalid image payload");
        }
        std::unique_ptr<mtmd_bitmap,decltype(&mtmd_bitmap_free)> bm(wrapped.bitmap,mtmd_bitmap_free);
        const char *id_c=mtmd_bitmap_get_id(bm.get());
        std::string sha=id_c?std::string(id_c):std::to_string(img.bytes->size());
        mtmd_input_part part{};
        part.text=nullptr;
        part.bitmap=bm.get();
        const mtmd_input_part *parts[1]={&part};
        std::unique_ptr<mtmd_input_chunks,decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),mtmd_input_chunks_free);
        if(mtmd_tokenize_from_parts(vision.get(),chunks.get(),parts,1,false)!=0){
            throw std::runtime_error("Failed to preprocess image for Pixtral");
        }
        const size_t n_chunks=mtmd_input_chunks_size(chunks.get());
        for(size_t ci=0;ci<n_chunks;++ci){
            const auto *ch=mtmd_input_chunks_get(chunks.get(),ci);
            const auto type=mtmd_input_chunk_get_type(ch);
            if(type==MTMD_INPUT_CHUNK_TYPE_IMAGE){
                const size_t n_tok=mtmd_input_chunk_get_n_tokens(ch);
                std::unique_ptr<mtmd_input_chunk,ChunkDeleter> copy(mtmd_input_chunk_copy(ch));
                if(!copy)throw std::runtime_error("Failed to copy image chunk");
                spans.push_back({.offset=out.size(),.n_tokens=n_tok,.chunk=std::move(copy),.sha256=sha,.embd={}});
                out.insert(out.end(),n_tok,kImgPlaceholderToken);
            } else if(type==MTMD_INPUT_CHUNK_TYPE_TEXT){
                size_t n_tok=0;
                const auto *toks=mtmd_input_chunk_get_tokens_text(ch,&n_tok);
                for(size_t ti=0;ti<n_tok;++ti)out.push_back(static_cast<Token>(toks[ti]));
            } else {
                throw std::invalid_argument("Nano vision supports images only");
            }
        }
    }
    std::pair<Tokens,std::vector<ImageSpan>> render_prompt_parts(const ext::ChatRequest &r,bool allow_images)const{
        using Role=ext::ChatRole;
        Tokens out;
        std::vector<ImageSpan> spans;
        auto append=[&](View v,bool control=false){auto ids=tokenize(v,control);out.insert(out.end(),ids.begin(),ids.end());};
        auto tag=[&](View v){append(v,true);};
        auto append_with_images=[&](const ext::ChatMessage &m){
            if(m.images.empty()){append(m.content);return;}
            if(!allow_images)throw std::invalid_argument("Nano image input requires PreparePrompt");
            std::vector<size_t> order(m.images.size());
            std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){return m.images[a].offset<m.images[b].offset;});
            size_t cursor=0;
            for(size_t idx:order){
                const auto &img=m.images[idx];
                const size_t pos=std::min(img.offset,m.content.size());
                if(pos>cursor){append(View(m.content).substr(cursor,pos-cursor));cursor=pos;}
                append_image(img,out,spans);
            }
            if(cursor<m.content.size())append(View(m.content).substr(cursor));
        };
        tag("<s>");
        for(auto &m:r.messages)if(m.role==Role::kSystem||m.role==Role::kDeveloper){tag("[SYSTEM_PROMPT]");append(m.content);tag("[/SYSTEM_PROMPT]");}
        if(!r.tools.empty() && r.tool_choice!=ext::ChatRequest::ToolChoice::kNone){
            auto list=Json::array();
            for(auto &t:r.tools){
                if(!r.forced_tool_name.empty()&&r.forced_tool_name!=t.name)continue;
                Json f={{"name",t.name},{"description",t.description},{"parameters",Json::parse(t.parameters_json)}};
                list.push_back({{"type","function"},{"function",f}});
            }
            tag("[AVAILABLE_TOOLS]");append(list.dump());tag("[/AVAILABLE_TOOLS]");
        }
        auto e=r.reasoning.effort.value_or(ReasoningEffort::kLow);
        const char* effort=e==ReasoningEffort::kMax?"max":e>=ReasoningEffort::kHigh?"high":"low";
        tag("[MODEL_SETTINGS]");append(std::string("{\"reasoning_effort\": \"")+effort+"\"}");tag("[/MODEL_SETTINGS]");
        for(auto &m:r.messages){
            if(m.role==Role::kUser){tag("[INST]");append_with_images(m);tag("[/INST]");}
            if(m.role==Role::kAssistant){
                if(!m.thought.empty()){tag("[THINK]");append(m.thought);tag("[/THINK]");}
                append(m.content);
                for(auto &t:m.tool_calls){
                    tag("[TOOL_CALLS]");append(t.name);
                    if(!t.id.empty()){tag("[CALL_ID]");append(t.id);}
                    auto args=Json::object();
                    for(auto &a:t.arguments)args[a.name]=a.is_string?Json(a.value):Json::parse(a.value);
                    tag("[ARGS]");append(args.dump());
                }
                tag("</s>");
            }
            if(m.role==Role::kTool){
                tag("[TOOL_RESULTS]");if(!m.tool_call_id.empty()){tag("[CALL_ID]");append(m.tool_call_id);tag("[TOOL_CONTENT]");}
                append_with_images(m);tag("[/TOOL_RESULTS]");
            }
        }
        return {std::move(out),std::move(spans)};
    }
    const std::vector<float>& ensure_encoded(const NanoPromptContext &ctx,const ImageSpan &img)const{
        std::lock_guard<std::mutex> lock(ctx.encode_mu);
        if(!img.embd.empty())return img.embd;
        if(!vision)throw std::invalid_argument("Nano image input has no vision encoder");
        std::lock_guard<std::mutex> vlock(vision_mu);
        if(mtmd_encode_chunk(vision.get(),img.chunk.get())!=0){
            throw std::runtime_error("Pixtral vision encoding failed");
        }
        const float *out=mtmd_get_output_embd(vision.get());
        if(!out)throw std::runtime_error("Pixtral vision returned null embeddings");
        const size_t total=img.n_tokens*nano::hidden_dim;
        img.embd.assign(out,out+total);
        return img.embd;
    }
public:
    explicit Runner(const ext::TextRunnerOptions &o):capacity(o.max_context?o.max_context:32768){
        if(capacity>nano::max_context_tokens || o.session_count!=1)throw std::invalid_argument("Nano requires one session and context <= "+std::to_string(nano::max_context_tokens));
        if(!o.disk_cache.directory.empty())throw std::invalid_argument("Nano supports RAM cache only");
        auto mp=llama_model_default_params();mp.vocab_only=true;mp.n_gpu_layers=0;
        vocab_model.reset(llama_model_load_from_file(o.model_path.c_str(),mp));
        if(!vocab_model)throw std::runtime_error("Cannot read Nano vocabulary");
        vocab=llama_model_get_vocab(vocab_model.get());
        if(llama_vocab_n_tokens(vocab)!=nano::vocab_size)throw std::runtime_error("Not a Nano vocabulary");
        std::string mtp_path;
        if(o.speculative.backend==ext::TextSpeculativeBackend::kMtp) {
            if(o.speculative.draft_model_path.empty())throw std::invalid_argument("Nano --speculative mtp requires --mtp-model");
            mtp_path=o.speculative.draft_model_path;
            draft_limit=std::clamp<uint32_t>(o.speculative.max_draft_tokens,1,nano::max_draft);
        } else if(o.speculative.backend!=ext::TextSpeculativeBackend::kDisabled) {
            throw std::invalid_argument("Nano supports only --speculative mtp or off");
        }
        engine=std::make_shared<nano::Engine>(o.model_path,capacity,mtp_path);
        if(!o.vision_model_path.empty()){
            auto vp=mtmd_context_params_default();
            vp.use_gpu=true;
            vp.warmup=false;
            vp.print_timings=false;
            vp.n_threads=4;
            vp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_AUTO;
            vision.reset(mtmd_init_from_file(o.vision_model_path.c_str(),vocab_model.get(),vp));
            if(!vision||!mtmd_support_vision(vision.get())){
                throw std::runtime_error("Cannot load Nano Pixtral vision sidecar: "+o.vision_model_path);
            }
            std::error_code ec;
            vision_bytes=std::filesystem::file_size(o.vision_model_path,ec);
            vision_identity=std::filesystem::path(o.vision_model_path).filename().string()+":"+std::to_string(vision_bytes);
            std::fprintf(stderr,"Nano: Pixtral vision loaded (%s, %zu bytes)\n",
                         o.vision_model_path.c_str(),vision_bytes);
        }
    }
    ext::TextRunnerDescriptor Descriptor()const override{
        return {.model_id="nemochonk-nano",.state_abi=engine->has_mtp()?"nano-hip-mtp-1":"nano-hip-1",.max_context=capacity,
            .capabilities={.supports_vision=vision!=nullptr,.incremental_prefill=true,.final_token_advance_required=false,
                           .incremental_text_is_exact=true,.multi_token_decode=engine->has_mtp(),.prefix_reuse=true},
            .scheduling={.pass_tokens=nano::batch_size,.max_layer_groups=1,.max_yield_decode_width=1}};
    }
    ext::TextRunnerResourceClaim ResourceClaim()const override{
        const size_t sb=engine->state_bytes();
        const size_t snap_cap=std::max(2*sb,std::min(4*sb,size_t(8ull<<30)))+(64ull<<20);
        return {.resident_weights_bytes=engine->weights_bytes()+vision_bytes,.per_request_state_bytes=sb,
          .temporary_scratch_bytes=2048ull<<20,.retained_snapshot_capacity_bytes=snap_cap};
    }
    std::vector<ext::TextExecutionPlan> SupportedPlans()const override{return {{.kind=ext::TextExecutionPlanKind::kSerial,.physical_width=1}};}
    uint32_t VocabularySize()const override{return nano::vocab_size;}
    Tokens Tokenize(View text)const override{return tokenize(text,false);}
    Tokens TokenizeControl(View text)const override{return tokenize(text,true);}
    ReasoningTags ReasoningBudgetTags()const override{return {"[THINK]","[/THINK]",{"[/THINK]"}};}
    std::shared_ptr<const sampling::ConstraintVocabulary> BuildConstraintVocabulary()const override {
        return std::make_shared<const sampling::ConstraintVocabulary>(nano::vocab_size,[this](uint32_t id){
            bool stop=llama_vocab_is_eog(vocab,id);
            return sampling::ConstraintVocabulary::Piece{stop?std::string{}:piece(id),stop};
        });
    }
    std::string ToolDialectId()const override{return "nano-v15";}
    std::optional<Tokens> RenderAndTokenize(const ext::ChatRequest &r)const override{
        if(has_images(r))throw std::invalid_argument("Nano image input requires PreparePrompt");
        return render_prompt_parts(r,false).first;
    }
    std::optional<ext::TextPreparedPrompt> PreparePrompt(const ext::ChatRequest &r)const override{
        if(!has_images(r)){
            auto tokens=RenderAndTokenize(r);
            if(!tokens)return std::nullopt;
            return ext::TextPreparedPrompt{std::move(*tokens),{}};
        }
        auto [tokens,spans]=render_prompt_parts(r,true);
        auto ctx=std::make_shared<NanoPromptContext>();
        std::string accum;
        for(const auto &sp:spans){
            ctx->cache_prefixes.push_back({sp.offset,{accum.begin(),accum.end()}});
            if(accum.empty())accum="nano-pixtral-v1:"+vision_identity;
            accum+="|"+std::to_string(sp.offset)+":"+std::to_string(sp.n_tokens)+":"+sp.sha256;
        }
        ctx->cache_identity.assign(accum.begin(),accum.end());
        ctx->images=std::move(spans);
        return ext::TextPreparedPrompt{std::move(tokens),std::move(ctx)};
    }
    std::optional<size_t> CountPromptTokens(const ext::ChatRequest &r)const override{
        auto prepared=PreparePrompt(r);
        if(!prepared)return std::nullopt;
        return prepared->tokens.size();
    }
    void SetPromptContext(ext::TextRunnerState &s,std::shared_ptr<const ext::TextPromptContext> ctx)const override{
        if(ctx && !dynamic_cast<const NanoPromptContext*>(ctx.get())){
            throw std::invalid_argument("Invalid Nano prompt context");
        }
        dynamic_cast<Session&>(s).prompt_ctx=std::move(ctx);
    }
    std::string Decode(std::span<const Token> tokens)const override{
        std::string s;for(auto t:tokens)s+=piece(t);return s;
    }
    std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(cache::ResourceLedger&ledger,size_t)const override{return resources(ledger,engine);}
    std::unique_ptr<ext::TextRunnerState> BindComponentState(cache::Adapter&,cache::Slot &s)const override{return std::make_unique<Session>(dynamic_cast<Row&>(s));}
    void ReconcileComponentState(ext::TextRunnerState &s,size_t pos)const override{
        if(pos==0)engine->reset();
        if(engine->position()!=pos)throw std::logic_error("Nano restore position mismatch");
        dynamic_cast<Session&>(s).row.position=pos;
    }
    ext::TextPrefillStep Prefill(ext::TextRunnerState&s,std::span<const Token> prompt,size_t offset,size_t max_tokens)const override{
        auto &sess=dynamic_cast<Session&>(s);
        auto &row=sess.row;
        if(!offset && engine->position())engine->reset();
        if(offset!=engine->position()||offset>=prompt.size())throw std::logic_error("Nano prefill position mismatch");
        const size_t total=std::min({max_tokens,prompt.size()-offset,size_t(nano::batch_size)});
        const auto *pctx=dynamic_cast<const NanoPromptContext*>(sess.prompt_ctx.get());
        if(!pctx||pctx->images.empty()){
            auto ids=prompt.subspan(offset,total);
            engine->step(std::vector<int32_t>(ids.begin(),ids.end()));
            row.position=engine->position();
            return {.consumed_tokens=total,.decode_ready=offset+total==prompt.size()};
        }
        const size_t end=offset+total;
        size_t cur=offset;
        while(cur<end){
            const ImageSpan *active=nullptr;
            size_t next_img=end;
            for(const auto &sp:pctx->images){
                if(sp.offset<=cur && cur<sp.offset+sp.n_tokens){active=&sp;break;}
                if(sp.offset>cur && sp.offset<next_img){next_img=sp.offset;}
            }
            if(active){
                const auto &embd=ensure_encoded(*pctx,*active);
                const size_t chunk=std::min(end-cur,active->offset+active->n_tokens-cur);
                const size_t local_off=cur-active->offset;
                engine->step_embd(std::span<const float>(embd.data()+local_off*nano::hidden_dim,chunk*nano::hidden_dim));
                cur+=chunk;
            } else {
                const size_t chunk=std::min(end-cur,next_img-cur);
                auto ids=prompt.subspan(cur,chunk);
                engine->step(std::vector<int32_t>(ids.begin(),ids.end()));
                cur+=chunk;
            }
        }
        row.position=engine->position();
        return {.consumed_tokens=total,.decode_ready=end==prompt.size()};
    }
    ext::TextDecodeSelection SelectNext(ext::TextRunnerState&s,sampling::SamplerState &sampler)const override{
        auto logits=engine->logits();
        auto token=static_cast<Token>(sampler.Sample(logits));
        bool stop=s.stop_at_eos()&&llama_vocab_is_eog(vocab,token);
        return {.stop=stop,.token=token,.piece=stop?std::string{}:piece(token),.logprobs=sampling::CollectLogprobs(logits,token,sampler.config().logprobs)};
    }
    void Advance(ext::TextRunnerState&s,Token token)const override{
        int32_t id=token;engine->step({&id,1});dynamic_cast<Session&>(s).row.position=engine->position();
    }
    ext::TextDecodeStep DecodeStep(ext::TextRunnerState&s,size_t max_tokens,sampling::SamplerState&sampler)const override{
        if(!engine->has_mtp()||draft_limit==0||max_tokens<=1||engine->position()+1>=capacity) {
            return ext::TextModelRunner::DecodeStep(s,max_tokens,sampler);
        }
        ext::TextDecodeStep step;
        auto first=SelectNext(s,sampler);
        step.stop=first.stop;
        if(first.stop){step.terminal_logprobs=std::move(first.logprobs);return step;}
        const Token t0=first.token;
        step.selections.push_back(std::move(first));
        const size_t d_count=std::min<size_t>({draft_limit,max_tokens-1,size_t(capacity)-engine->position()-1});
        if(d_count==0){Advance(s,t0);return step;}

        std::array<int32_t,nano::max_draft+1> cand{};
        cand[0]=int32_t(t0);
        const bool greedy=sampler.config().temperature<=0.0f||sampler.ForcedToken().has_value();
        std::array<sampling::SamplingDistribution,nano::max_draft> q_dists{};
        if(greedy) {
            auto argmax=[](std::span<const float> l){return int32_t(std::max_element(l.begin(),l.end())-l.begin());};
            cand[1]=argmax(engine->mtp_start(cand[0]));
            for(size_t k=1;k<d_count;k++) cand[k+1]=argmax(engine->mtp_next(cand[k]));
        } else {
            auto draft_sampler=sampler.WithoutConstraint();
            auto sample_draft=[&](std::span<const float> l,size_t idx){
                q_dists[idx]=draft_sampler.Distribution(l);
                auto tok=q_dists[idx].Sample(draft_sampler.mutable_rng_state());
                draft_sampler.Accept(tok);
                return int32_t(tok);
            };
            cand[1]=sample_draft(engine->mtp_start(cand[0]),0);
            for(size_t k=1;k<d_count;k++) cand[k+1]=sample_draft(engine->mtp_next(cand[k]),k);
        }

        engine->verify(std::span<const int32_t>(cand.data(),d_count+1));
        size_t accepted=0;
        for(size_t k=0;k<d_count;k++) {
            auto vlogits=engine->verify_logits(k);
            const Token draft_tok=Token(cand[k+1]);
            if(greedy||sampler.ForcedToken().has_value()) {
                auto probe=sampler;
                const Token target_tok=static_cast<Token>(probe.Sample(vlogits));
                if(target_tok!=draft_tok) break;
                sampler=std::move(probe);
                const bool is_stop=s.stop_at_eos()&&llama_vocab_is_eog(vocab,target_tok);
                if(is_stop) {
                    step.stop=true;
                    step.terminal_logprobs=sampling::CollectLogprobs(vlogits,target_tok,sampler.config().logprobs);
                    break;
                }
                step.selections.push_back({.stop=false,.token=target_tok,.piece=piece(target_tok),
                                           .logprobs=sampling::CollectLogprobs(vlogits,target_tok,sampler.config().logprobs)});
                accepted++;
            } else {
                auto p_dist=sampler.Distribution(vlogits);
                const double p_prob=p_dist.probability(draft_tok);
                const double q_prob=q_dists[k].probability(draft_tok);
                if(q_prob>0.0 && sampler.Uniform()*q_prob<p_prob) {
                    sampler.Accept(draft_tok);
                    const bool is_stop=s.stop_at_eos()&&llama_vocab_is_eog(vocab,draft_tok);
                    if(is_stop) {
                        step.stop=true;
                        step.terminal_logprobs=sampling::CollectLogprobs(vlogits,draft_tok,sampler.config().logprobs);
                        break;
                    }
                    step.selections.push_back({.stop=false,.token=draft_tok,.piece=piece(draft_tok),
                                               .logprobs=sampling::CollectLogprobs(vlogits,draft_tok,sampler.config().logprobs)});
                    accepted++;
                } else {
                    std::vector<sampling::TokenId> q_ids;
                    std::vector<float> q_probs;
                    auto entries=q_dists[k].entries();
                    q_ids.reserve(entries.size()); q_probs.reserve(entries.size());
                    for(const auto &e:entries){q_ids.push_back(e.token);q_probs.push_back(float(e.value));}
                    auto corr=p_dist.SampleResidual(q_ids,q_probs,sampler.mutable_rng_state());
                    sampler.DeferSample(corr);
                    break;
                }
            }
        }
        engine->commit(accepted+1);
        dynamic_cast<Session&>(s).row.position=engine->position();
        step.draft_rounds=1;
        step.draft_tokens=d_count;
        step.draft_accepted_tokens=accepted;
        return step;
    }
    size_t CheckpointPosition(const ext::TextRunnerState&s)const override{return dynamic_cast<const Session&>(s).row.position;}
};
bool probe(const core::GgufReader &reader){
    return reader.GetMetadataString("general.architecture")=="mistral5" && reader.GetTensorCount()==1048 && reader.FindTensor("blk.39.ssm_a") && reader.FindTensor("blk.3.ffn_up_exps.weight");
}
bool path_probe(View path){
    if(!std::filesystem::is_regular_file(path))return false;
    std::string error;
    auto r=core::GgufReader::OpenFile(std::filesystem::path(path),&error,{.allow_unsized_tensors=true});return r&&probe(*r);
}
std::shared_ptr<ext::TextModelRunner> create(const ext::TextRunnerOptions &opts,std::string *error){
    try{return std::make_shared<Runner>(opts);}catch(const std::exception&e){if(error)*error=e.what();return {};}
}
}
void nemochonk_register(gufo::ext::Registry&){
    using namespace gufo;
    sampling::JsonConstraint::ToolSyntax syntax;
    syntax.open=nano_ext::call_marker;
    syntax.name_suffix="[ARGS]";
    syntax.name_delimiters="[";
    ext::RegisterToolDialect({.markers={nano_ext::call_marker},.scan_tool_calls=nano_ext::scan,.id="nano-v15",.syntax=syntax});
}
void nemochonk_provider_register(gufo::ext::Registry &reg){
    using namespace gufo;
    reg.AddProvider(ext::generated::extension_nemochonk::kProvider_nemochonk_nano);
    reg.AddTextProvider({.id="nemochonk-nano",.probe=nano_ext::path_probe,.probe_gguf=nano_ext::probe,.create=nano_ext::create,.accepts_unsized_tensors=true,
                         .speculative_defaults={{.backend="mtp",.max_draft_tokens=nano::max_draft,.min_draft_tokens=1}}});
}
