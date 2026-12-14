// GigaAM v4 E2E RNNT for Hex. The Rust owner serializes all access.
#include <mlx/mlx.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <iostream>
namespace mx=mlx::core;
using mx::array;
using std::string;
extern "C" int greedy(const float*,int,const float*,const float*,const float*,
                      const float*,const float*,const float*,int*);

namespace {
struct Entry {
    const char* name;
    int offset, length;
    mx::Dtype dtype;
    mx::Shape shape;
};
#include "weights.inc"

array map_file(const char* path) {
    int fd=open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    if(fd<0) throw std::runtime_error("opening weight file failed");
    struct stat st{};
    bool valid=fstat(fd,&st)==0 && S_ISREG(st.st_mode) && st.st_size==bytes;
    void* data=valid?mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0):MAP_FAILED;
    close(fd);
    if(data==MAP_FAILED) throw std::runtime_error("mapping weight file failed");
    auto owner=std::shared_ptr<void>(data,[](void* p){munmap(p,bytes);});
    // The pinned Metal allocator uses newBufferWithBytesNoCopy. Retain the
    // file mapping until Metal and the last array view release the buffer.
    auto buffer=mx::allocator::make_buffer(data,bytes);
    if(!buffer.ptr()) throw std::runtime_error("Metal rejected mapped buffer");
    mx::allocator::Data shared(buffer,[owner](mx::allocator::Buffer b){
        mx::allocator::release(b);
    });
    if(buffer.raw_ptr()!=data) throw std::runtime_error("unexpected Metal copy");
    return array(std::move(shared),{bytes},mx::uint8);
}

array silu(const array& x) {return x*mx::sigmoid(x);}
struct Model {
    std::unordered_map<string,array> weights;
    mx::fast::CustomKernelFunction kernel;
    explicit Model(const char* path) {
        auto file=map_file(path);
        std::vector<array> all;
        for(const auto& e:metadata) {
            auto sub=mx::slice(file,{e.offset},{e.offset+e.length});
            auto x=mx::reshape(mx::view(sub,e.dtype),e.shape);
            weights.emplace(e.name,x);
            all.push_back(x);
        }
        mx::eval(all);
        for(const auto& e:metadata) {
            auto& x=weights.at(e.name);
            if(x.buffer().ptr()!=file.buffer().ptr() ||
               x.data<uint8_t>()!=file.data<uint8_t>()+e.offset)
                throw std::runtime_error(string("tensor was copied: ")+e.name);
        }
        kernel=mx::fast::metal_kernel("giga_q8_epilogue",
            {"src","packed","scale","bias","skip"},{"dst"},shader,
            "#include <metal_simdgroup_matrix>\n");
    }
    const array& w(const string& name) const {return weights.at(name);}
    const float* cpu(const string& name) const {return w(name).data<float>();}
    array q(const array& x,const string& name,const array* skip=nullptr,bool activate=false) {
        auto& scale=w(name+".scale");
        auto& bias=w(name+".bias");
        int t=x.shape(0), k=x.shape(1), n=scale.shape(1);
        int r=(t>=49 && t<=64)?4:2, c=8/r, op=skip?2:int(activate);
        if(t<=0 || x.dtype()!=mx::float16 || k!=32*scale.shape(0) ||
           n%32 || (skip && (skip->size()!=size_t(t*n) || skip->dtype()!=x.dtype())))
            throw std::runtime_error("invalid projection");
        return kernel({x,w(name+".q8"),scale,bias,skip?*skip:bias},
              {{t,n}},{mx::float16},{n/(c*8)*32,(t+r*8-1)/(r*8),1},{32,1,1},
              {{"R",r},{"C",c},{"OP",op}},std::nullopt,false,{})[0];
    }
    array linear(const array& x,const string& name) {
        return mx::addmm(w(name+".bias"),x,mx::transpose(w(name+".weight")));
    }
    array front(const float* pcm,int count) {
        int frames=(count-320)/160+1;
        auto raw=mx::as_strided(array(pcm,{count},mx::float32),{frames,320},{160,1},0);
        auto mag=mx::abs(mx::fft::rfft(raw*w("frontend.window")));
        auto mel=mx::matmul(mag*mag,mx::transpose(w("frontend.mel_filterbank")));
        auto x=mx::reshape(mx::log(mx::clip(mel,array(1e-9f),array(1e9f))),{1,frames,64,1});
        auto causal=[](const array& z){return mx::pad(z,{1,2},{2,1},{0,1});};
        auto conv=[this](const array& z,string p,int stride=1,int pad=0,int groups=1){
            p="enc.frontend."+p;
            return mx::conv2d(z,w(p+".weight"),{stride,stride},{pad,0},{1,1},groups)+w(p+".bias");
        };
        x=silu(conv(causal(x),"conv.0"));
        x=silu(conv(x,"conv.1",2,1));
        x=silu(conv(x,"conv.2",2,1));
        auto z=conv(causal(x),"convnext.conv.dw",1,0,64);
        x=x+conv(silu(conv(z,"convnext.conv.pw1")),"convnext.conv.pw2");
        return linear(mx::reshape(mx::transpose(x,{0,1,3,2}),{-1,960}),"enc.frontend.out");
    }
    array layer(array x,const string& p,bool conv) {
        auto ff=[&](const array& y,const string& name){
            return q(q(y,p+name+".in",nullptr,true),p+name+".out",&y);
        };
        const auto residual=x;
        int t=x.shape(0), d=x.shape(1);
        auto qk=q(mx::fast::rms_norm(x,w(p+"attn.in_norm.weight"),1e-6f),p+"attn.qk_in");
        auto heads=[t](const array& z){
            return mx::transpose(mx::reshape(z,{1,t,-1,32}),{0,2,1,3});
        };
        auto parts=mx::split(mx::fast::rope(heads(qk),32,true,10000.f,1.f,0),2,1);
        x=ff(x,"ff1");
        auto vg=mx::split(q(x,p+"attn.vg_in"),3,-1);
        auto v=heads(vg[0]*mx::sigmoid(vg[1]));
        auto a=mx::fast::scaled_dot_product_attention(parts[0],parts[1],v,1.f/std::sqrt(32.f));
        auto mixed=mx::reshape(mx::transpose(a,{0,2,1,3}),{t,-1})*mx::sigmoid(vg[2]);
        x=q(mixed,p+"attn.out",&x);
        if(conv) {
            auto cg=mx::split(q(x,p+"conv_in"),2,-1);
            auto z=mx::reshape(mx::conv1d(mx::reshape(cg[0],{1,t,d}),w(p+"conv.dw.weight"),1,2,1,d),{t,d});
            z=z+w(p+"conv.dw.bias")+mx::mean(cg[0],0)*w(p+"conv.weighted_mean.weight");
            x=q(silu(z*mx::sigmoid(cg[1])),p+"conv_out",&x);
            x=ff(x,"ff2");
        }
        return mx::fast::rms_norm(residual+array(0.25f,mx::float16)*(x-residual),w(p+"out_norm.weight"),1e-6f);
    }
    array encode(const float* pcm,int count) {
        auto x=mx::astype(front(pcm,count),mx::float16);
        int t=x.shape(0);
        for(int s=0;s<3;s++) {
            auto p="enc.stages."+std::to_string(s)+".";
            if(s==1) x=mx::reshape(mx::pad(x,{0},{0},{t%2}),{-1,1536});
            auto skip=x;
            x=q(x,p+"proj");
            auto bypass=x*array(scales[s][0],mx::float16);
            x=x*array(factors[s],mx::float16);
            for(int j=0;j<(s==1?11:4);j++){
                x=layer(x,p+"layers."+std::to_string(j)+".",s!=1);
                bypass=bypass+x*array(scales[s][j+1],mx::float16);
            }
            x=mx::reshape(q(bypass,p+"proj_out",&skip),{-1,768});
            if(x.shape(0)>t) x=mx::slice(x,{0,0},{t,768});
        }
        auto y=mx::fast::rms_norm(mx::astype(x,mx::float32),std::nullopt,epsilon*epsilon);
        return linear(y*norm_scale,"joint.enc");
    }
    string run(const float* pcm,int count) {
        if(count<320) return {};
        auto x=mx::contiguous(encode(pcm,count));
        mx::eval(x);
        int t=x.shape(0);
        if(t>750 || x.shape(1)!=320 || x.dtype()!=mx::float32) throw std::runtime_error("invalid output");
        const auto* samples=x.data<float>();
        for(int i=0;i<t*320;i++) if(!std::isfinite(samples[i])) throw std::runtime_error("nonfinite");
        std::vector<int> ids(t*5);
        int n=greedy(samples,t,cpu("pred.inputs"),cpu("pred.lstm.0.Wh"),
                     cpu("joint.pred.weight"),cpu("joint.pred.bias"),
                     cpu("joint.out.weight"),cpu("joint.out.bias"),ids.data());
        string result;
        for(int i=0;i<n;++i) result+=tokens[ids[i]];
        auto first=result.find_first_not_of(" \t\r\n");
        return first==string::npos ? string() : result.substr(first,result.find_last_not_of(" \t\r\n")-first+1);
    }
};
}

extern "C" void* giga_open(const char* path) noexcept {
    try {
        mx::set_cache_limit(128ULL<<20);
        return new Model(path);
    } catch(const std::exception& e){std::cerr<<"MLX open: "<<e.what()<<'\n';return nullptr;}
}
extern "C" int giga_run(void* model,const float* pcm,size_t n,unsigned char* out,size_t cap) noexcept {
    try {
        if(!model || n>480000) return -1;
        auto text=static_cast<Model*>(model)->run(pcm,int(n));
        if(text.size()>cap) return -1;
        std::memcpy(out,text.data(),text.size());
        return int(text.size());
    } catch(const std::exception& e){std::cerr<<"MLX inference: "<<e.what()<<'\n';return -1;}
}
extern "C" void giga_trim() noexcept {
    try {mx::clear_cache();}catch(...){}
}
extern "C" void giga_close(void* model) noexcept {
    try {mx::synchronize();} catch(...) {}
    delete static_cast<Model*>(model);
    giga_trim();
}
