// Copyright (c) 2026 Rohit Jena. All rights reserved.
// Distributed under the FireANTs License version 1.0; see LICENSE.
#include <array>
#include <type_traits>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "CrossCorrelation.h"

namespace {
constexpr int TX = 8, TY = 8, TZ = 4;

template<typename T> __device__ inline float rounded(float v) {
    return static_cast<float>(static_cast<T>(v));
}

template<typename T>
__device__ inline void add_moments(float* sums, float a, float b, float w) {
    sums[0] += w*a; sums[1] += w*b;
    sums[2] += w*rounded<T>(a*a);
    sums[3] += w*rounded<T>(b*b);
    sums[4] += w*rounded<T>(a*b);
}

__device__ inline float ncc_value(const float* sums,float volume,float nr,float dr) {
    const float a=volume*(sums[4]-sums[0]*sums[1]);
    const float b=fmaxf(volume*(sums[2]-sums[0]*sums[0]),dr);
    const float c=fmaxf(volume*(sums[3]-sums[1]*sums[1]),dr);
    float value=(a*a+nr)/(b*c+dr);
    if (value < -1.f) value=-1.f;
    if (value > 1.f) value=1.f;
    return value;
}

// Five moments remain local. FP32 saves reduction-scaled adjoints, matching
// the original default scalar backward. Low-precision images use factorized
// FP32 state so arbitrary upstream scaling is still rounded in backward.
template<typename T>
__device__ inline void save_factors(const float* sums,float* state,int64_t idx,int64_t total,
                                   float volume,float dr,int reduction,int planes,bool single_target) {
    const float pi=sums[0], ti=sums[1];
    const float a=volume*(sums[4]-pi*ti);
    const float b=volume*(sums[2]-pi*pi), c=volume*(sums[3]-ti*ti);
    const bool target=single_target && planes==3;
    const float variance=(target ? c : b)+dr;
    const float mean=target ? ti : pi, other=target ? pi : ti;
    if constexpr (std::is_same<T,float>::value) {
        const float scale=reduction==0 ? volume/static_cast<float>(total) : volume;
        const float g=2.f*scale*a/(b*c+dr);
        state[idx]=g;
        state[total+idx]=g*a/variance;
        state[2*total+idx]=g*(a/variance*mean-other);
        if (planes==5) {
            state[3*total+idx]=g*a/(c+dr);
            state[4*total+idx]=g*(a/(c+dr)*ti-pi);
        }
    } else {
        state[idx]=2.f*a/(b*c+dr);
        const float ratio=a/variance;
        state[total+idx]=ratio;
        state[2*total+idx]=ratio*mean-other;
        if (planes==5) {
            const float rt=a/(c+dr);
            state[3*total+idx]=rt;
            state[4*total+idx]=rt*ti-pi;
        }
    }
}

template<typename T>
__device__ inline float upstream(float value,float factor) {
    if constexpr (std::is_same<T,float>::value) return value;
    else return rounded<T>(value*factor);
}

// Keep launch dimensions and reduction-buffer sizing on the same tile geometry.
std::array<int64_t,3> tile_grid(const torch::Tensor& input) {
    return {input.size(0)*input.size(1)*((input.size(-1)+TX-1)/TX),
            (input.size(-2)+TY-1)/TY,
            input.dim()==5 ? (input.size(-3)+TZ-1)/TZ : 1};
}

// Small windows fuse all five local moments and persist compact backward factors.
template<int Dim, int K, typename T>
__global__ void tiled_forward(const T* p, const T* t, const float* weights,
                             float* stats, T* output, int64_t D, int64_t H, int64_t W,
                             int64_t total, int reduction, float nr, float dr,int cache_planes,bool single_target) {
    constexpr int R = K/2, Z = Dim == 3 ? TZ : 1;
    constexpr int SX = TX + 2*R, SY = TY + 2*R, SZ = Dim == 3 ? Z + 2*R : 1;
    constexpr int RAW = SZ*SY*SX;
    constexpr int FIRST = Dim == 3 ? 5*Z*SY*SX : 0;
    extern __shared__ float memory[];
    float* ip = memory;
    float* it = ip + RAW;
    float* first = it + RAW;
    float* second = first + FIRST;
    const int tid = threadIdx.x;
    const int nt = TX*TY*Z;
    const int64_t tiles_x = (W + TX - 1)/TX;
    const int64_t bc = blockIdx.x/tiles_x;
    const int64_t x0 = (blockIdx.x % tiles_x)*TX;
    const int64_t y0 = static_cast<int64_t>(blockIdx.y)*TY;
    const int64_t z0 = static_cast<int64_t>(blockIdx.z)*Z;
    for (int j = tid; j < RAW; j += nt) {
        const int sx = j % SX, sy = j/SX % SY, sz = j/(SX*SY);
        const int64_t x = x0+sx-R, y = y0+sy-R, z = Dim == 3 ? z0+sz-R : 0;
        const bool valid = x>=0 && x<W && y>=0 && y<H && z>=0 && z<D;
        const int64_t idx = (bc*D+z)*H*W + y*W+x;
        ip[j] = valid ? static_cast<float>(p[idx]) : 0.f;
        it[j] = valid ? static_cast<float>(t[idx]) : 0.f;
    }
    __syncthreads();
    // Match the legacy slow-axis -> middle-axis -> fast-axis filter order.
    if constexpr (Dim == 3) {
        for (int j = tid; j < Z*SY*SX; j += nt) {
            const int x = j % SX, y = j/SX % SY, z = j/(SX*SY);
            float sums[5] = {};
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                const int source = ((z+k)*SY+y)*SX+x;
                add_moments<T>(sums,ip[source],it[source],weights[k]);
            }
            #pragma unroll
            for (int q=0; q<5; ++q) first[q*Z*SY*SX+j] = rounded<T>(sums[q]);
        }
        __syncthreads();
    }
    for (int j=tid; j<Z*TY*SX; j+=nt) {
        const int x=j%SX, y=j/SX%TY, z=j/(SX*TY);
        float sums[5] = {};
        #pragma unroll
        for (int k=0; k<K; ++k) {
            if constexpr (Dim == 3) {
                const int source=(z*SY+y+k)*SX+x;
                #pragma unroll
                for (int q=0; q<5; ++q) sums[q] += weights[k]*first[q*Z*SY*SX+source];
            } else {
                const int source=(y+k)*SX+x;
                add_moments<T>(sums,ip[source],it[source],weights[k]);
            }
        }
        #pragma unroll
        for (int q=0; q<5; ++q) second[q*Z*TY*SX+j]=rounded<T>(sums[q]);
    }
    __syncthreads();
    const int x=tid%TX, y=tid/TX%TY, z=tid/(TX*TY);
    float value=0.f;
    if (x0+x<W && y0+y<H && z0+z<D) {
        float sums[5] = {};
        #pragma unroll
        for (int k=0; k<K; ++k) {
            const int source=(z*TY+y)*SX+x+k;
            #pragma unroll
            for (int q=0; q<5; ++q) sums[q]+=weights[k]*second[q*Z*TY*SX+source];
        }
        const int64_t idx=(bc*D+z0+z)*H*W+(y0+y)*W+x0+x;
        #pragma unroll
        for (int q=0; q<5; ++q) {
            sums[q]=rounded<T>(sums[q]);
        }
        constexpr float volume=Dim==3 ? K*K*K : K*K;
        save_factors<T>(sums,stats,idx,total,volume,dr,reduction,cache_planes,single_target);
        value=ncc_value(sums,volume,nr,dr);
        if (reduction==2) output[idx]=static_cast<T>(value);
    }
    if (reduction!=2) {
        // Reuse storage after all neighbor reads finish. FP32 block reduction
        // also avoids introducing reduced-precision accumulation in new code.
        __syncthreads();
        memory[tid]=value;
        __syncthreads();
        for (int stride=nt/2; stride; stride/=2) {
            if (tid<stride) memory[tid]+=memory[tid+stride];
            __syncthreads();
        }
        if (tid==0) {
            const int64_t block=(static_cast<int64_t>(blockIdx.z)*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
            output[block]=static_cast<T>(memory[0]);
        }
    }
}

template<typename T>
__device__ inline void coefficients(const float* state,int64_t idx,int64_t total,float go,
                                   int planes,bool need_p,bool need_t,float* c) {
    const float g=go*state[idx];
    c[0]=rounded<T>(g);
    if constexpr (std::is_same<T,float>::value) {
        if (need_p) {
            c[1]=go*state[total+idx]; c[2]=go*state[2*total+idx];
            if (need_t) { c[3]=go*state[3*total+idx]; c[4]=go*state[4*total+idx]; }
        } else {
            const int q=planes==5 ? 3 : 1;
            c[1]=go*state[q*total+idx]; c[2]=go*state[(q+1)*total+idx];
        }
    } else {
        if (need_p) {
            c[1]=rounded<T>(g*state[total+idx]);
            c[2]=rounded<T>(g*state[2*total+idx]);
            if (need_t) {
                c[3]=rounded<T>(g*state[3*total+idx]);
                c[4]=rounded<T>(g*state[4*total+idx]);
            }
        } else {
            const int q=planes==5 ? 3 : 1;
            c[1]=rounded<T>(g*state[q*total+idx]);
            c[2]=rounded<T>(g*state[(q+1)*total+idx]);
        }
    }
}

template<typename T>
__device__ __forceinline__ void write_gradients(const float* c,const T* p,const T* t,T* gp,T* gt,
                                       int64_t idx,bool need_p,bool need_t) {
    const float pv=static_cast<float>(p[idx]), tv=static_cast<float>(t[idx]);
    if (need_p) gp[idx]=static_cast<T>(c[0]*tv-c[1]*pv+c[2]);
    if (need_t) {
        if (need_p) gt[idx]=static_cast<T>(c[0]*pv-c[3]*tv+c[4]);
        else gt[idx]=static_cast<T>(c[0]*pv-c[1]*tv+c[2]);
    }
}

template<int Dim, int K, typename T>
__global__ void tiled_backward(const float* stats, const T* p, const T* t,
                              const float* weights, const T* grad_out,
                              T* grad_p, T* grad_t, int64_t D, int64_t H, int64_t W,
                              int64_t total, int reduction, float dr, bool ants,
                              bool need_p, bool need_t,int cache_planes) {
    constexpr int R=K/2, Z=Dim==3 ? TZ : 1;
    constexpr int SX=TX+2*R, SY=TY+2*R, SZ=Dim==3 ? Z+2*R : 1;
    constexpr int RAW=SZ*SY*SX;
    constexpr float volume=Dim==3 ? K*K*K : K*K;
    const float factor=reduction==0 ? volume/static_cast<float>(total) : volume;
    const int tid=threadIdx.x, nt=TX*TY*Z, planes=need_p && need_t ? 5 : 3;
    const int64_t tiles_x=(W+TX-1)/TX;
    const int64_t bc=blockIdx.x/tiles_x;
    const int64_t x0=(blockIdx.x%tiles_x)*TX, y0=static_cast<int64_t>(blockIdx.y)*TY;
    const int64_t z0=static_cast<int64_t>(blockIdx.z)*Z;
    extern __shared__ float memory[];
    float* raw=memory;
    float* first=raw+planes*RAW;
    float* second=first+(Dim==3 ? planes*Z*SY*SX : 0);
    float out[5] = {};
    if (!ants) {
        for (int j=tid; j<RAW; j+=nt) {
            const int sx=j%SX, sy=j/SX%SY, sz=j/(SX*SY);
            const int64_t x=x0+sx-R, y=y0+sy-R, z=Dim==3 ? z0+sz-R : 0;
            float c[5] = {};
            if (x>=0 && x<W && y>=0 && y<H && z>=0 && z<D) {
                const int64_t idx=(bc*D+z)*H*W+y*W+x;
                const float go=upstream<T>(static_cast<float>(grad_out[reduction==2 ? idx : 0]),factor);
                coefficients<T>(stats,idx,total,go,cache_planes,need_p,need_t,c);
            }
            for (int q=0; q<planes; ++q) raw[q*RAW+j]=c[q];
        }
        __syncthreads();
        if constexpr (Dim==3) {
            for (int j=tid; j<planes*Z*SY*SX; j+=nt) {
                const int q=j/(Z*SY*SX), pos=j%(Z*SY*SX);
                const int x=pos%SX, y=pos/SX%SY, z=pos/(SX*SY);
                float sum=0.f;
                #pragma unroll
                for (int k=0; k<K; ++k) sum+=weights[k]*raw[q*RAW+((z+k)*SY+y)*SX+x];
                first[j]=rounded<T>(sum);
            }
            __syncthreads();
        }
        for (int j=tid; j<planes*Z*TY*SX; j+=nt) {
            const int q=j/(Z*TY*SX), pos=j%(Z*TY*SX);
            const int x=pos%SX, y=pos/SX%TY, z=pos/(SX*TY);
            float sum=0.f;
            #pragma unroll
            for (int k=0; k<K; ++k) {
                if constexpr (Dim==3) sum+=weights[k]*first[q*Z*SY*SX+(z*SY+y+k)*SX+x];
                else sum+=weights[k]*raw[q*RAW+(y+k)*SX+x];
            }
            second[j]=rounded<T>(sum);
        }
        __syncthreads();
    }
    const int x=tid%TX, y=tid/TX%TY, z=tid/(TX*TY);
    if (x0+x>=W || y0+y>=H || z0+z>=D) return;
    const int64_t idx=(bc*D+z0+z)*H*W+(y0+y)*W+x0+x;
    if (ants) {
        const float go=upstream<T>(static_cast<float>(grad_out[reduction==2 ? idx : 0]),factor);
        coefficients<T>(stats,idx,total,go,cache_planes,need_p,need_t,out);
    } else {
        for (int q=0; q<planes; ++q) {
            float sum=0.f;
            #pragma unroll
            for (int k=0; k<K; ++k) sum+=weights[k]*second[q*Z*TY*SX+(z*TY+y)*SX+x+k];
            out[q]=rounded<T>(sum);
        }
    }
    write_gradients(out,p,t,grad_p,grad_t,idx,need_p,need_t);
}

size_t shared_bytes(int dim, int k, bool backward, bool both) {
    const int r=k/2, z=dim==3 ? TZ : 1;
    const int sx=TX+2*r, sy=TY+2*r, sz=dim==3 ? z+2*r : 1;
    if (backward) {
        const int q=both ? 5 : 3;
        return sizeof(float)*q*(sz*sy*sx+(dim==3 ? z*sy*sx : 0)+z*TY*sx);
    }
    return sizeof(float)*(2*sz*sy*sx+(dim==3 ? 5*z*sy*sx : 0)+5*z*TY*sx);
}

int reduction_id(Reduction r) {
    return r==Reduction::MEAN ? 0 : r==Reduction::SUM ? 1 : 2;
}

void check_inputs(const torch::Tensor& p, const torch::Tensor& t, const torch::Tensor& w) {
    TORCH_CHECK(p.is_cuda() && p.is_contiguous() && (p.dim()==4 || p.dim()==5) && p.numel()>0,
                "tiled cc expects a nonempty contiguous CUDA BCHW/BCHWD tensor");
    TORCH_CHECK(t.device()==p.device() && t.dtype()==p.dtype() && t.sizes()==p.sizes() && t.is_contiguous(),
                "tiled cc target must match prediction shape/device/dtype");
    TORCH_CHECK(w.device()==p.device() && w.scalar_type()==at::kFloat && w.dim()==1 && w.is_contiguous(),
                "tiled cc weights must be a contiguous CUDA FP32 vector");
}

// All axes are fused inside a persistent tile. The only full-volume output is
// compact backward state; strip scratch is bounded independently of the image.
constexpr int STREAM_X=64, STREAM_CHUNK_X=128, STREAM_CHUNK_Y=8, STREAM_THREADS=256;
constexpr int64_t STREAM_BUDGET=16*1024*1024;

int stream_rows(int64_t k,bool backward=false) {
    return backward ? (k>=15 ? 32 : 16) : (k>31 ? 32 : 16);
}
int64_t stream_tiles(const torch::Tensor& p,int rows) {
    return p.size(0)*p.size(1)*(p.dim()==5 ? p.size(-3) : 1)*
        ((p.size(-2)+rows-1)/rows)*((p.size(-1)+STREAM_X-1)/STREAM_X);
}

template<typename T> struct StreamArgs {
    const T *p, *t, *go=nullptr;
    const float* state=nullptr;
    float *saved=nullptr, *scratch=nullptr;
    T *loss=nullptr, *gp=nullptr, *gt=nullptr;
    const float* weights;
    unsigned long long* queue=nullptr;
    int64_t d,h,w,total,k,tiles=0,stride=0;
    int columns=0,rows=0,chunk_rows=0,cache_planes=3;
    float volume,nr,dr;
    int reduction;
    bool need_p=false,need_t=false,single_target=false;
};

template<int Dim,int Rows,bool Backward,typename T>
__global__ void streamed_tile(StreamArgs<T> args) {
    constexpr int OWNED=Rows*STREAM_X/STREAM_THREADS;
    const int tid=threadIdx.x;
    const int planes=Backward && !(args.need_p && args.need_t) ? 3 : 5;
    const int columns=args.columns, zstride=args.chunk_rows*columns, ystride=args.rows*columns;
    float* zbuffer=args.scratch+static_cast<int64_t>(blockIdx.x)*args.stride;
    float* ybuffer=zbuffer+planes*zstride;
    const int64_t tiles_x=(args.w+STREAM_X-1)/STREAM_X, tiles_y=(args.h+Rows-1)/Rows;
    const int64_t radius=args.k/2, hw=args.h*args.w;
    const float factor=args.reduction==0 ? args.volume/static_cast<float>(args.total) : args.volume;
    __shared__ unsigned long long tile;
    __shared__ float reduction[STREAM_THREADS];
    while (true) {
        if (tid==0) tile=atomicAdd(args.queue,1ULL);
        __syncthreads();
        if (tile>=static_cast<unsigned long long>(args.tiles)) break;
        const int64_t x0=(tile%tiles_x)*STREAM_X, y0=(tile/tiles_x%tiles_y)*Rows;
        const int64_t bz=tile/(tiles_x*tiles_y), z0=bz%args.d, bc=bz/args.d;
        const int active_rows=static_cast<int>(min(int64_t(Rows),args.h-y0));
        const int active_cols=static_cast<int>(min(int64_t(STREAM_X),args.w-x0));
        const int64_t xbegin=max(int64_t(0),x0-radius), xend=min(args.w,x0+active_cols+radius);
        const int64_t ybegin=max(int64_t(0),y0-radius), yend=min(args.h,y0+active_rows+radius);
        const int64_t zbegin=max(int64_t(0),z0-radius), zend=min(args.d,z0+radius+1);
        float accum[OWNED][5] = {};
        for (int64_t xb=xbegin; xb<xend; xb+=columns) {
            const int nx=static_cast<int>(min(int64_t(columns),xend-xb));
            for (int pos=tid; pos<active_rows*nx; pos+=STREAM_THREADS) {
                const int at=pos/nx*columns+pos%nx;
                #pragma unroll
                for (int q=0; q<5; ++q) if (q<planes) ybuffer[q*ystride+at]=0.f;
            }
            __syncthreads();
            for (int64_t yb=ybegin; yb<yend; yb+=args.chunk_rows) {
                const int ny=static_cast<int>(min(int64_t(args.chunk_rows),yend-yb));
                for (int pos=tid; pos<ny*nx; pos+=STREAM_THREADS) {
                    const int ly=pos/nx, lx=pos%nx;
                    const int64_t xy=(yb+ly)*args.w+xb+lx;
                    float sums[5] = {};
                    if constexpr (Dim==3) {
                        for (int64_t z=zbegin; z<zend; ++z) {
                            const int64_t idx=(bc*args.d+z)*hw+xy;
                            const float weight=args.weights[z-z0+radius];
                            if constexpr (Backward) {
                                float c[5] = {};
                                const float go=upstream<T>(static_cast<float>(args.go[args.reduction==2 ? idx : 0]),factor);
                                coefficients<T>(args.state,idx,args.total,go,args.cache_planes,args.need_p,args.need_t,c);
                                #pragma unroll
                                for (int q=0; q<5; ++q) if (q<planes) sums[q]+=weight*c[q];
                            } else {
                                add_moments<T>(sums,static_cast<float>(args.p[idx]),static_cast<float>(args.t[idx]),weight);
                            }
                        }
                    } else {
                        const int64_t idx=bc*hw+xy;
                        if constexpr (Backward) {
                            const float go=upstream<T>(static_cast<float>(args.go[args.reduction==2 ? idx : 0]),factor);
                            coefficients<T>(args.state,idx,args.total,go,args.cache_planes,args.need_p,args.need_t,sums);
                        } else {
                            add_moments<T>(sums,static_cast<float>(args.p[idx]),static_cast<float>(args.t[idx]),1.f);
                        }
                    }
                    #pragma unroll
                    for (int q=0; q<5; ++q) if (q<planes)
                        zbuffer[q*zstride+ly*columns+lx]=rounded<T>(sums[q]);
                }
                __syncthreads();
                for (int pos=tid; pos<active_rows*nx; pos+=STREAM_THREADS) {
                    const int oy=pos/nx, lx=pos%nx, at=oy*columns+lx;
                    float sums[5] = {};
                    #pragma unroll
                    for (int q=0; q<5; ++q) if (q<planes) sums[q]=ybuffer[q*ystride+at];
                    for (int ly=0; ly<ny; ++ly) {
                        const int64_t tap=yb+ly-y0-oy+radius;
                        if (tap>=0 && tap<args.k) {
                            const float weight=args.weights[tap];
                            #pragma unroll
                            for (int q=0; q<5; ++q) if (q<planes)
                                sums[q]+=weight*zbuffer[q*zstride+ly*columns+lx];
                        }
                    }
                    #pragma unroll
                    for (int q=0; q<5; ++q) if (q<planes) ybuffer[q*ystride+at]=sums[q];
                }
                __syncthreads();
            }
            const int ox=tid%STREAM_X;
            if (ox<active_cols) {
                const int64_t first=max(int64_t(0),xb-x0-ox+radius);
                const int64_t last=min(args.k,xb+nx-x0-ox+radius);
                for (int64_t tap=first; tap<last; ++tap) {
                    const int lx=static_cast<int>(x0+ox-radius+tap-xb);
                    const float weight=args.weights[tap];
                    #pragma unroll
                    for (int o=0; o<OWNED; ++o) {
                        const int oy=tid/STREAM_X+o*(STREAM_THREADS/STREAM_X);
                        if (oy<active_rows) {
                            #pragma unroll
                            for (int q=0; q<5; ++q) if (q<planes)
                                accum[o][q]+=weight*rounded<T>(ybuffer[q*ystride+oy*columns+lx]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        float value=0.f;
        #pragma unroll
        for (int o=0; o<OWNED; ++o) {
            const int oy=tid/STREAM_X+o*(STREAM_THREADS/STREAM_X), ox=tid%STREAM_X;
            if (oy<active_rows && ox<active_cols) {
                const int64_t idx=(bc*args.d+z0)*hw+(y0+oy)*args.w+x0+ox;
                #pragma unroll
                for (int q=0; q<5; ++q) if (q<planes) accum[o][q]=rounded<T>(accum[o][q]);
                if constexpr (Backward) {
                    write_gradients(accum[o],args.p,args.t,args.gp,args.gt,idx,args.need_p,args.need_t);
                } else {
                    save_factors<T>(accum[o],args.saved,idx,args.total,args.volume,args.dr,args.reduction,args.cache_planes,args.single_target);
                    const float loss=ncc_value(accum[o],args.volume,args.nr,args.dr);
                    if (args.reduction==2) args.loss[idx]=static_cast<T>(loss);
                    else value+=loss;
                }
            }
        }
        if constexpr (!Backward) {
            if (args.reduction!=2) {
                reduction[tid]=value;
                __syncthreads();
                for (int step=STREAM_THREADS/2; step; step/=2) {
                    if (tid<step) reduction[tid]+=reduction[tid+step];
                    __syncthreads();
                }
                if (tid==0) args.loss[tile]=static_cast<T>(reduction[0]);
            }
        }
        __syncthreads();
    }
}

template<typename T>
__global__ void pointwise_backward(StreamArgs<T> args) {
    const int64_t idx=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (idx>=args.total) return;
    const float factor=args.reduction==0 ? args.volume/static_cast<float>(args.total) : args.volume;
    const float go=upstream<T>(static_cast<float>(args.go[args.reduction==2 ? idx : 0]),factor);
    float c[5] = {};
    coefficients<T>(args.state,idx,args.total,go,args.cache_planes,args.need_p,args.need_t,c);
    write_gradients(c,args.p,args.t,args.gp,args.gt,idx,args.need_p,args.need_t);
}

template<typename T>
StreamArgs<T> stream_args(const torch::Tensor& p,const torch::Tensor& t,const torch::Tensor& w,
                          Reduction reduction,float nr,float dr) {
    StreamArgs<T> args;
    args.p=p.data_ptr<T>(); args.t=t.data_ptr<T>(); args.weights=w.data_ptr<float>();
    args.d=p.dim()==5 ? p.size(-3) : 1; args.h=p.size(-2); args.w=p.size(-1);
    args.total=p.numel(); args.k=w.numel();
    args.volume=static_cast<float>(p.dim()==5 ? double(args.k)*args.k*args.k : double(args.k)*args.k);
    args.nr=nr; args.dr=dr; args.reduction=reduction_id(reduction);
    return args;
}

template<int Dim,int Rows,bool Backward,typename T>
void launch_stream(StreamArgs<T> args,const torch::Tensor& p) {
    const int planes=Backward && !(args.need_p && args.need_t) ? 3 : 5;
    args.columns=static_cast<int>(std::min<int64_t>(STREAM_CHUNK_X,args.w));
    args.rows=static_cast<int>(std::min<int64_t>(Rows,args.h));
    args.chunk_rows=static_cast<int>(std::min<int64_t>(STREAM_CHUNK_Y,args.h));
    args.stride=int64_t(planes)*(args.rows+args.chunk_rows)*args.columns;
    args.tiles=stream_tiles(p,Rows);
    const int64_t bytes=args.stride*sizeof(float);
    const int64_t budget=std::max(bytes,std::min<int64_t>(STREAM_BUDGET,2*p.numel()*p.element_size()));
    const auto* props=at::cuda::getDeviceProperties(p.get_device());
    const int64_t workers=std::min({args.tiles,int64_t(props->multiProcessorCount)*2,budget/bytes});
    torch::Tensor workspace=torch::empty({workers,args.stride},p.options().dtype(at::kFloat));
    torch::Tensor queue=torch::zeros({1},p.options().dtype(at::kLong));
    args.scratch=workspace.data_ptr<float>();
    args.queue=reinterpret_cast<unsigned long long*>(queue.data_ptr<int64_t>());
    streamed_tile<Dim,Rows,Backward,T><<<workers,STREAM_THREADS,0,at::cuda::getCurrentCUDAStream()>>>(args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<bool Backward,typename T>
void launch_stream(StreamArgs<T> args,const torch::Tensor& p) {
    if (p.dim()==5) {
        if (stream_rows(args.k,Backward)==16) launch_stream<3,16,Backward>(args,p);
        else launch_stream<3,32,Backward>(args,p);
    } else {
        if (stream_rows(args.k,Backward)==16) launch_stream<2,16,Backward>(args,p);
        else launch_stream<2,32,Backward>(args,p);
    }
}

template<typename T>
void streamed_forward(const torch::Tensor& p,const torch::Tensor& t,const torch::Tensor& w,
                      torch::Tensor& state,torch::Tensor& out,Reduction reduction,float nr,float dr) {
    auto args=stream_args<T>(p,t,w,reduction,nr,dr);
    args.saved=state.data_ptr<float>(); args.loss=out.data_ptr<T>();
    args.cache_planes=state.size(0);
    args.single_target=!p.requires_grad() && t.requires_grad();
    launch_stream<false>(args,p);
}

template<typename T>
void streamed_backward(const torch::Tensor& state,const torch::Tensor& p,const torch::Tensor& t,
                       const torch::Tensor& w,const torch::Tensor& go,torch::Tensor& gp,torch::Tensor& gt,
                       Reduction reduction,float dr,bool ants,bool need_p,bool need_t) {
    auto args=stream_args<T>(p,t,w,reduction,0.f,dr);
    args.state=state.data_ptr<float>(); args.go=go.data_ptr<T>(); args.cache_planes=state.size(0);
    args.need_p=need_p; args.need_t=need_t;
    args.gp=need_p ? gp.data_ptr<T>() : nullptr; args.gt=need_t ? gt.data_ptr<T>() : nullptr;
    if (ants || w.numel()==1) {
        pointwise_backward<<<(p.numel()+STREAM_THREADS-1)/STREAM_THREADS,STREAM_THREADS,0,
            at::cuda::getCurrentCUDAStream()>>>(args);
        return;
    }
    launch_stream<true>(args,p);
}

bool full_tile_supported(const torch::Tensor& input,int64_t k,bool both,bool ants) {
    if (k!=3 && k!=5 && k!=7 && k!=9) return false;
    const auto* props=at::cuda::getDeviceProperties(input.get_device());
    const auto grid=tile_grid(input);
    for (int axis=0; axis<3; ++axis) if (grid[axis]>props->maxGridSize[axis]) return false;
    const int dim=input.dim()-2;
    const size_t need=std::max(shared_bytes(dim,k,false,both),ants ? size_t(0) : shared_bytes(dim,k,true,both));
    return need<=std::max(props->sharedMemPerBlock,props->sharedMemPerBlockOptin);
}


template<int Dim, int K, typename T>
void launch_forward(const torch::Tensor& p, const torch::Tensor& t, const torch::Tensor& w,
                    torch::Tensor& stats, torch::Tensor& out, Reduction reduction, float nr, float dr) {
    const int64_t W=p.size(-1), H=p.size(-2), D=Dim==3 ? p.size(-3) : 1;
    const auto tiles=tile_grid(p);
    const dim3 grid(tiles[0],tiles[1],tiles[2]);
    const size_t shared=shared_bytes(Dim,K,false,false);
    if (shared>at::cuda::getDeviceProperties(p.get_device())->sharedMemPerBlock)
        C10_CUDA_CHECK(cudaFuncSetAttribute(tiled_forward<Dim,K,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));
    tiled_forward<Dim,K,T><<<grid,TX*TY*(Dim==3 ? TZ : 1),shared,at::cuda::getCurrentCUDAStream()>>>(
        p.data_ptr<T>(),t.data_ptr<T>(),w.data_ptr<float>(),stats.data_ptr<float>(),out.data_ptr<T>(),
        D,H,W,p.numel(),reduction_id(reduction),nr,dr,stats.size(0),!p.requires_grad() && t.requires_grad());
}

template<int Dim, int K, typename T>
void launch_backward(const torch::Tensor& stats,const torch::Tensor& p,const torch::Tensor& t,
                     const torch::Tensor& w,const torch::Tensor& go,torch::Tensor& gp,torch::Tensor& gt,
                     Reduction reduction,float dr,bool ants,bool need_p,bool need_t) {
    const int64_t W=p.size(-1), H=p.size(-2), D=Dim==3 ? p.size(-3) : 1;
    const auto tiles=tile_grid(p);
    const dim3 grid(tiles[0],tiles[1],tiles[2]);
    const size_t shared=ants ? 0 : shared_bytes(Dim,K,true,need_p && need_t);
    if (shared>at::cuda::getDeviceProperties(p.get_device())->sharedMemPerBlock)
        C10_CUDA_CHECK(cudaFuncSetAttribute(tiled_backward<Dim,K,T>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));
    tiled_backward<Dim,K,T><<<grid,TX*TY*(Dim==3 ? TZ : 1),shared,at::cuda::getCurrentCUDAStream()>>>(
        stats.data_ptr<float>(),p.data_ptr<T>(),t.data_ptr<T>(),w.data_ptr<float>(),go.data_ptr<T>(),
        need_p ? gp.data_ptr<T>() : nullptr,need_t ? gt.data_ptr<T>() : nullptr,
        D,H,W,p.numel(),reduction_id(reduction),dr,ants,need_p,need_t,stats.size(0));
}

#define DISPATCH_K(LAUNCH, ...) \
    if (w.numel()==3) { LAUNCH<Dim,3,scalar_t>(__VA_ARGS__); } \
    else if (w.numel()==5) { LAUNCH<Dim,5,scalar_t>(__VA_ARGS__); } \
    else if (w.numel()==7) { LAUNCH<Dim,7,scalar_t>(__VA_ARGS__); } \
    else if (w.numel()==9) { LAUNCH<Dim,9,scalar_t>(__VA_ARGS__); } \
    else TORCH_CHECK(false,"tiled cc supports windows 3,5,7,9");
} // namespace

bool cc_tiled_supported(torch::Tensor input,int64_t k,bool both,bool ants) {
    if (!input.is_cuda() || !input.is_contiguous() || input.numel()==0 ||
        (input.dim()!=4 && input.dim()!=5) || k<1 || k%2==0 ||
        (input.scalar_type()!=at::kFloat && input.scalar_type()!=at::kBFloat16 && input.scalar_type()!=at::kHalf)) return false;
    if (full_tile_supported(input,k,both,ants)) return true;
    const auto* props=at::cuda::getDeviceProperties(input.get_device());
    return props->maxThreadsPerBlock>=STREAM_THREADS && props->sharedMemPerBlock>=STREAM_THREADS*sizeof(float)+sizeof(int64_t);
}

std::vector<torch::Tensor> cc_tiled_forward(torch::Tensor p,torch::Tensor t,torch::Tensor w,
                                         Reduction reduction,float nr,float dr,bool both,bool ants) {
    check_inputs(p,t,w);
    TORCH_CHECK(cc_tiled_supported(p,w.numel(),both,ants),"tiled cc unsupported dtype/window/device resources");
    const c10::cuda::CUDAGuard guard(p.device());
    auto stats=torch::empty({both ? 5 : 3,p.numel()},p.options().dtype(at::kFloat));
    const int dim=p.dim()-2;
    const bool full=full_tile_supported(p,w.numel(),both,ants);
    const auto grid=tile_grid(p);
    const int64_t blocks=full ? grid[0]*grid[1]*grid[2] : stream_tiles(p,stream_rows(w.numel()));
    auto out=reduction==Reduction::NONE ? torch::empty_like(p) : torch::empty({blocks},p.options());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,p.scalar_type(),"cc_tiled_forward",[&] {
        if (!full) streamed_forward<scalar_t>(p,t,w,stats,out,reduction,nr,dr);
        else if (dim==3) { constexpr int Dim=3; DISPATCH_K(launch_forward,p,t,w,stats,out,reduction,nr,dr) }
        else { constexpr int Dim=2; DISPATCH_K(launch_forward,p,t,w,stats,out,reduction,nr,dr) }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (reduction!=Reduction::NONE) {
        out=out.sum();
        if (reduction==Reduction::MEAN) out=out/p.numel();
    }
    return {out,stats};
}

std::vector<torch::Tensor> cc_tiled_backward(torch::Tensor stats,torch::Tensor p,torch::Tensor t,
                                          torch::Tensor w,torch::Tensor go,Reduction reduction,
                                          float dr,bool ants,bool need_p,bool need_t) {
    check_inputs(p,t,w);
    TORCH_CHECK(cc_tiled_supported(p,w.numel(),need_p && need_t,ants),"tiled cc unsupported resources");
    TORCH_CHECK(stats.device()==p.device() && stats.scalar_type()==at::kFloat && stats.is_contiguous() && stats.dim()==2 &&
                (stats.size(0)==3 || stats.size(0)==5) && stats.size(1)==p.numel() &&
                (!(need_p && need_t) || stats.size(0)==5),"invalid tiled cc compact state");
    TORCH_CHECK(go.device()==p.device() && go.dtype()==p.dtype() && go.is_contiguous() &&
                go.numel()==(reduction==Reduction::NONE ? p.numel() : 1),"invalid tiled cc upstream gradient");
    const c10::cuda::CUDAGuard guard(p.device());
    auto gp=need_p ? torch::empty_like(p) : torch::empty({0},p.options());
    auto gt=need_t ? torch::empty_like(t) : torch::empty({0},t.options());
    if (!need_p && !need_t) return {gp,gt};
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,p.scalar_type(),"cc_tiled_backward",[&] {
        if (!full_tile_supported(p,w.numel(),need_p && need_t,ants))
            streamed_backward<scalar_t>(stats,p,t,w,go,gp,gt,reduction,dr,ants,need_p,need_t);
        else if (p.dim()==5) { constexpr int Dim=3; DISPATCH_K(launch_backward,stats,p,t,w,go,gp,gt,reduction,dr,ants,need_p,need_t) }
        else { constexpr int Dim=2; DISPATCH_K(launch_backward,stats,p,t,w,go,gp,gt,reduction,dr,ants,need_p,need_t) }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gp,gt};
}
