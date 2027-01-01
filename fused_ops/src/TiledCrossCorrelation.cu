// Copyright (c) 2026 Rohit Jena. All rights reserved.
// Distributed under the FireANTs License version 1.0; see LICENSE.
#include <array>
#include <torch/csrc/autograd/graph_task.h>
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

// Keep launch dimensions and reduction-buffer sizing on the same tile geometry.
std::array<int64_t,3> tile_grid(const torch::Tensor& input) {
    return {input.size(0)*input.size(1)*((input.size(-1)+TX-1)/TX),
            (input.size(-2)+TY-1)/TY,
            input.dim()==5 ? (input.size(-3)+TZ-1)/TZ : 1};
}

// Preserve the existing five-statistic representation and regularization. The
// large unfiltered moment volumes and cuDNN convolution workspaces disappear;
// backward builds/filter its coefficients entirely inside a shared-memory tile.
template<int Dim, int K, typename T>
__global__ void tiled_forward(const T* p, const T* t, const float* weights,
                             T* stats, T* output, int64_t D, int64_t H, int64_t W,
                             int64_t total, int reduction, float nr, float dr) {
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
            stats[q*total+idx]=static_cast<T>(sums[q]);
        }
        constexpr float volume=Dim==3 ? K*K*K : K*K;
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
__device__ inline void coefficients(const T* stats, int64_t idx, int64_t total,
                                   float go, float volume, float dr,
                                   bool need_p, bool need_t, float* c) {
    const float pi=static_cast<float>(stats[idx]);
    const float ti=static_cast<float>(stats[total+idx]);
    const float a=volume*(static_cast<float>(stats[4*total+idx])-pi*ti);
    float b=volume*(static_cast<float>(stats[2*total+idx])-pi*pi);
    float d=volume*(static_cast<float>(stats[3*total+idx])-ti*ti);
    // Deliberately use the existing fusedcc backward formula, including its
    // regularizer placement and ANTs approximation semantics.
    const float g=2.f*go*a/(b*d+dr);
    b+=dr; d+=dr;
    c[0]=rounded<T>(g);
    if (need_p) {
        c[1]=rounded<T>(g*a/b);
        c[2]=rounded<T>(g*(a/b*pi-ti));
        if (need_t) {
            c[3]=rounded<T>(g*a/d);
            c[4]=rounded<T>(g*(a/d*ti-pi));
        }
    } else {
        c[1]=rounded<T>(g*a/d);
        c[2]=rounded<T>(g*(a/d*ti-pi));
    }
}

template<typename T>
__device__ inline void write_gradients(const float* c,const T* p,const T* t,T* gp,T* gt,
                                       int64_t idx,bool need_p,bool need_t) {
    const float pv=static_cast<float>(p[idx]), tv=static_cast<float>(t[idx]);
    if (need_p) gp[idx]=static_cast<T>(c[0]*tv-c[1]*pv+c[2]);
    if (need_t) {
        const int q=need_p ? 3 : 1;
        gt[idx]=static_cast<T>(c[0]*pv-c[q]*tv+c[q+1]);
    }
}

template<int Dim, int K, typename T>
__global__ void tiled_backward(const T* stats, const T* p, const T* t,
                              const float* weights, const T* grad_out,
                              T* grad_p, T* grad_t, int64_t D, int64_t H, int64_t W,
                              int64_t total, int reduction, float dr, bool ants,
                              bool need_p, bool need_t) {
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
                const float go=rounded<T>(static_cast<float>(grad_out[reduction==2 ? idx : 0])*factor);
                coefficients(stats,idx,total,go,volume,dr,need_p,need_t,c);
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
        const float go=rounded<T>(static_cast<float>(grad_out[reduction==2 ? idx : 0])*factor);
        coefficients(stats,idx,total,go,volume,dr,need_p,need_t,out);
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

// Runtime-window separable tiling. Tap chunks keep shared memory independent of
// K; the slow-axis pass also creates moments/coefficients, and the last pass
// combines the loss/gradients without a separate full-volume kernel.
constexpr int AXIS_COLUMNS=32, AXIS_ROWS=8, AXIS_THREADS=AXIS_COLUMNS*AXIS_ROWS, TAP_CHUNK=32;
constexpr size_t AXIS_SHARED=sizeof(float)*5*(AXIS_ROWS+TAP_CHUNK-1)*AXIS_COLUMNS;

int64_t axis_blocks(const torch::Tensor& p, int axis) {
    const int64_t w=p.size(-1);
    if (axis==0) return p.numel()/w*((w+AXIS_THREADS-1)/AXIS_THREADS);
    const int64_t a=p.size(-1-axis);
    return p.numel()/(w*a)*((w+AXIS_COLUMNS-1)/AXIS_COLUMNS)*((a+AXIS_ROWS-1)/AXIS_ROWS);
}

template<typename T> struct AxisArgs {
    const T *p, *t, *source=nullptr, *go=nullptr;
    T *dest=nullptr, *loss=nullptr, *gp=nullptr, *gt=nullptr;
    const float* weights;
    int64_t d, h, w, total, k;
    float volume, nr, dr;
    int reduction;
    bool need_p=false, need_t=false;
};

template<int Axis, bool Backward, bool First, bool Final, typename T>
__global__ void tiled_axis(AxisArgs<T> args) {
    constexpr int columns=Axis==0 ? 1 : AXIS_COLUMNS;
    constexpr int rows=Axis==0 ? AXIS_THREADS : AXIS_ROWS;
    const int tid=threadIdx.x;
    const int planes=Backward && !(args.need_p && args.need_t) ? 3 : 5;
    const int64_t length=Axis==0 ? args.w : Axis==1 ? args.h : args.d;
    const int64_t tiles_a=(length+rows-1)/rows;
    const int64_t tiles_x=Axis==0 ? 1 : (args.w+columns-1)/columns;
    const int64_t block=blockIdx.x;
    const int64_t a0=(block/tiles_x%tiles_a)*rows;
    const int64_t x0=(block%tiles_x)*columns;
    const int64_t line=block/(tiles_x*tiles_a);
    const int64_t stride=Axis==0 ? 1 : Axis==1 ? args.w : args.h*args.w;
    const int64_t origin=Axis==0 ? line*args.w : Axis==1 ? line*args.h*args.w :
        (line/args.h*args.d*args.h+line%args.h)*args.w;
    const float factor=args.reduction==0 ? args.volume/static_cast<float>(args.total) : args.volume;
    extern __shared__ float memory[];
    float sums[5] = {};
    for (int64_t base=0; base<args.k; base+=TAP_CHUNK) {
        const int count=static_cast<int>((args.k-base<TAP_CHUNK ? args.k-base : TAP_CHUNK));
        const int positions=(rows+count-1)*columns;
        for (int pos=tid; pos<positions; pos+=AXIS_THREADS) {
            const int64_t a=a0+pos/columns+base-args.k/2, x=x0+pos%columns;
            const bool valid=a>=0 && a<length && x<args.w;
            const int64_t idx=origin+a*stride+x;
            if constexpr (First && !Backward) {
                memory[pos]=valid ? static_cast<float>(args.p[idx]) : 0.f;
                memory[positions+pos]=valid ? static_cast<float>(args.t[idx]) : 0.f;
            } else if constexpr (First && Backward) {
                float c[5] = {};
                if (valid) {
                    const float go=rounded<T>(static_cast<float>(args.go[args.reduction==2 ? idx : 0])*factor);
                    coefficients(args.source,idx,args.total,go,args.volume,args.dr,args.need_p,args.need_t,c);
                }
                for (int q=0; q<planes; ++q) memory[q*positions+pos]=c[q];
            } else {
                for (int q=0; q<planes; ++q)
                    memory[q*positions+pos]=valid ? static_cast<float>(args.source[q*args.total+idx]) : 0.f;
            }
        }
        __syncthreads();
        for (int tap=0; tap<count; ++tap) {
            const int pos=tid+tap*columns;
            const float weight=args.weights[base+tap];
            if constexpr (First && !Backward) {
                add_moments<T>(sums,memory[pos],memory[positions+pos],weight);
            } else {
                for (int q=0; q<planes; ++q) sums[q]+=weight*memory[q*positions+pos];
            }
        }
        __syncthreads();
    }
    const int64_t a=a0+tid/columns, x=x0+tid%columns;
    float value=0.f;
    if (a<length && x<args.w) {
        const int64_t idx=origin+a*stride+x;
        for (int q=0; q<planes; ++q) sums[q]=rounded<T>(sums[q]);
        if constexpr (Final && Backward) {
            write_gradients(sums,args.p,args.t,args.gp,args.gt,idx,args.need_p,args.need_t);
        } else {
            for (int q=0; q<planes; ++q) args.dest[q*args.total+idx]=static_cast<T>(sums[q]);
            if constexpr (Final) {
                value=ncc_value(sums,args.volume,args.nr,args.dr);
                if (args.reduction==2) args.loss[idx]=static_cast<T>(value);
            }
        }
    }
    if constexpr (Final && !Backward) {
        if (args.reduction!=2) {
            __syncthreads();
            memory[tid]=value;
            __syncthreads();
            for (int step=AXIS_THREADS/2; step; step/=2) {
                if (tid<step) memory[tid]+=memory[tid+step];
                __syncthreads();
            }
            if (tid==0) args.loss[block]=static_cast<T>(memory[0]);
        }
    }
}

template<typename T>
__global__ void pointwise_backward(AxisArgs<T> args) {
    const int64_t idx=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (idx>=args.total) return;
    const float factor=args.reduction==0 ? args.volume/static_cast<float>(args.total) : args.volume;
    const float go=rounded<T>(static_cast<float>(args.go[args.reduction==2 ? idx : 0])*factor);
    float c[5] = {};
    coefficients(args.source,idx,args.total,go,args.volume,args.dr,args.need_p,args.need_t,c);
    write_gradients(c,args.p,args.t,args.gp,args.gt,idx,args.need_p,args.need_t);
}

template<typename T>
AxisArgs<T> axis_args(const torch::Tensor& p,const torch::Tensor& t,const torch::Tensor& w,
                      Reduction reduction,float nr,float dr) {
    AxisArgs<T> args;
    args.p=p.data_ptr<T>(); args.t=t.data_ptr<T>(); args.weights=w.data_ptr<float>();
    args.d=p.dim()==5 ? p.size(-3) : 1; args.h=p.size(-2); args.w=p.size(-1);
    args.total=p.numel(); args.k=w.numel();
    args.volume=static_cast<float>(p.dim()==5 ? double(args.k)*args.k*args.k : double(args.k)*args.k);
    args.nr=nr; args.dr=dr; args.reduction=reduction_id(reduction);
    return args;
}

template<int Axis,bool Backward,bool First,bool Final,typename T>
void launch_axis(AxisArgs<T> args,const torch::Tensor& p) {
    tiled_axis<Axis,Backward,First,Final,T><<<axis_blocks(p,Axis),AXIS_THREADS,AXIS_SHARED,
        at::cuda::getCurrentCUDAStream()>>>(args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<typename T>
void streamed_forward(const torch::Tensor& p,const torch::Tensor& t,const torch::Tensor& w,
                      torch::Tensor& stats,torch::Tensor& out,Reduction reduction,float nr,float dr) {
    auto args=axis_args<T>(p,t,w,reduction,nr,dr);
    args.loss=out.data_ptr<T>();
    if (w.numel()==1) {
        args.dest=stats.data_ptr<T>();
        launch_axis<0,false,true,true>(args,p);
        return;
    }
    auto buffer=torch::empty_like(stats);
    if (p.dim()==5) {
        args.dest=stats.data_ptr<T>();
        launch_axis<2,false,true,false>(args,p);
        args.source=stats.data_ptr<T>(); args.dest=buffer.data_ptr<T>();
        launch_axis<1,false,false,false>(args,p);
    } else {
        args.dest=buffer.data_ptr<T>();
        launch_axis<1,false,true,false>(args,p);
    }
    args.source=buffer.data_ptr<T>(); args.dest=stats.data_ptr<T>();
    launch_axis<0,false,false,true>(args,p);
}

template<typename T>
void streamed_backward(const torch::Tensor& stats,const torch::Tensor& p,const torch::Tensor& t,
                       const torch::Tensor& w,const torch::Tensor& go,torch::Tensor& gp,torch::Tensor& gt,
                       Reduction reduction,float dr,bool ants,bool need_p,bool need_t) {
    auto args=axis_args<T>(p,t,w,reduction,0.f,dr);
    args.source=stats.data_ptr<T>(); args.go=go.data_ptr<T>();
    args.need_p=need_p; args.need_t=need_t;
    args.gp=need_p ? gp.data_ptr<T>() : nullptr; args.gt=need_t ? gt.data_ptr<T>() : nullptr;
    if (ants || w.numel()==1) {
        pointwise_backward<<<(p.numel()+AXIS_THREADS-1)/AXIS_THREADS,AXIS_THREADS,0,
            at::cuda::getCurrentCUDAStream()>>>(args);
        return;
    }
    const int planes=need_p && need_t ? 5 : 3;
    auto first=torch::empty({planes,p.numel()},p.options());
    args.dest=first.data_ptr<T>();
    if (p.dim()==5) {
        launch_axis<2,true,true,false>(args,p);
        // Once the slow-axis pass finishes, original statistics are dead unless
        // autograd retains the graph. Reuse them only for a nonretained backward.
        auto middle=torch::autograd::get_current_graph_task_keep_graph()
            ? torch::empty({planes,p.numel()},p.options()) : stats;
        args.source=first.data_ptr<T>(); args.dest=middle.data_ptr<T>();
        launch_axis<1,true,false,false>(args,p);
        args.source=middle.data_ptr<T>();
        launch_axis<0,true,false,true>(args,p);
    } else {
        launch_axis<1,true,true,false>(args,p);
        args.source=first.data_ptr<T>();
        launch_axis<0,true,false,true>(args,p);
    }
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
        p.data_ptr<T>(),t.data_ptr<T>(),w.data_ptr<float>(),stats.data_ptr<T>(),out.data_ptr<T>(),
        D,H,W,p.numel(),reduction_id(reduction),nr,dr);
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
        stats.data_ptr<T>(),p.data_ptr<T>(),t.data_ptr<T>(),w.data_ptr<float>(),go.data_ptr<T>(),
        need_p ? gp.data_ptr<T>() : nullptr,need_t ? gt.data_ptr<T>() : nullptr,
        D,H,W,p.numel(),reduction_id(reduction),dr,ants,need_p,need_t);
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
    for (int axis=0; axis<input.dim()-2; ++axis)
        if (axis_blocks(input,axis)>props->maxGridSize[0]) return false;
    return AXIS_SHARED<=props->sharedMemPerBlock;
}

std::vector<torch::Tensor> cc_tiled_forward(torch::Tensor p,torch::Tensor t,torch::Tensor w,
                                         Reduction reduction,float nr,float dr,bool both,bool ants) {
    check_inputs(p,t,w);
    TORCH_CHECK(cc_tiled_supported(p,w.numel(),both,ants),"tiled cc unsupported dtype/window/device resources");
    const c10::cuda::CUDAGuard guard(p.device());
    auto stats=torch::empty({5,p.numel()},p.options());
    const int dim=p.dim()-2;
    const bool full=full_tile_supported(p,w.numel(),both,ants);
    const auto grid=tile_grid(p);
    const int64_t blocks=full ? grid[0]*grid[1]*grid[2] : axis_blocks(p,0);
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
    TORCH_CHECK(stats.device()==p.device() && stats.dtype()==p.dtype() && stats.is_contiguous() && stats.numel()==5*p.numel(),"invalid tiled cc saved statistics");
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
