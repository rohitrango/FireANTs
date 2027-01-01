// Copyright (c) 2026 Rohit Jena. All rights reserved.
// Distributed under the FireANTs License version 1.0; see LICENSE.
#include "FieldSmoothing.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
constexpr int X=32, Y=4, Z=2, THREADS=256;

template<typename T> struct Args {
    const T *input, *k0, *k1, *k2;
    T* output;
    int64_t d,h,w,c,si[5],so[5];
    int n0,n1,n2;
    bool transpose;
};

// The five logical axes are batch, slow, middle, fast, channel. Reversing
// spatial axes and taps gives the adjoint in the original reverse-pass order.
template<int Dim,int K,typename T>
__global__ void smooth_tile(Args<T> a) {
    const int n0=Dim==3 ? (K ? K : a.n0) : 1;
    const int n1=K ? K : a.n1, n2=K ? K : a.n2;
    const int sz=Dim==3 ? Z : 1, sx=X+n2-1, sy=Y+n1-1;
    const int64_t tx=(a.w+X-1)/X, ty=(a.h+Y-1)/Y, tz=(a.d+sz-1)/sz;
    const int64_t tile=blockIdx.x;
    const int64_t x0=tile%tx*X, y0=tile/tx%ty*Y, z0=tile/(tx*ty)%tz*sz;
    const int64_t batch=tile/(tx*ty*tz);
    extern __shared__ float memory[];
    float* first=memory;
    float* second=first+int64_t(sz)*sy*sx*a.c;
    for (int64_t j=threadIdx.x;j<int64_t(sz)*sy*sx*a.c;j+=blockDim.x) {
        int64_t pos=j/a.c;
        const int64_t channel=j%a.c, x=x0+pos%sx-n2/2;
        pos/=sx;
        const int64_t y=y0+pos%sy-n1/2, z=z0+pos/sy;
        float value=0.f;
        if (x>=0 && x<a.w && y>=0 && y<a.h) {
            if constexpr (Dim==3) {
                #pragma unroll
                for (int k=0;k<n0;++k) {
                    const int64_t zz=z+k-n0/2;
                    if (zz>=0 && zz<a.d) {
                        const int64_t index=batch*a.si[0]+zz*a.si[1]+y*a.si[2]+x*a.si[3]+channel*a.si[4];
                        value+=static_cast<float>(a.k0[a.transpose ? n0-1-k : k])*static_cast<float>(a.input[index]);
                    }
                }
            } else {
                const int64_t index=batch*a.si[0]+y*a.si[2]+x*a.si[3]+channel*a.si[4];
                value=static_cast<float>(a.input[index]);
            }
        }
        first[j]=static_cast<float>(static_cast<T>(value));
    }
    __syncthreads();
    for (int64_t j=threadIdx.x;j<int64_t(sz)*Y*sx*a.c;j+=blockDim.x) {
        int64_t pos=j/a.c;
        const int64_t channel=j%a.c, x=pos%sx;
        pos/=sx;
        const int64_t y=pos%Y, z=pos/Y;
        float value=0.f;
        #pragma unroll
        for (int k=0;k<n1;++k) {
            const int64_t index=((z*sy+y+k)*sx+x)*a.c+channel;
            value+=static_cast<float>(a.k1[a.transpose ? n1-1-k : k])*first[index];
        }
        second[j]=static_cast<float>(static_cast<T>(value));
    }
    __syncthreads();
    for (int64_t j=threadIdx.x;j<int64_t(sz)*Y*X*a.c;j+=blockDim.x) {
        int64_t pos=j/a.c;
        const int64_t channel=j%a.c, x=pos%X;
        pos/=X;
        const int64_t y=pos%Y, z=pos/Y;
        if (x0+x>=a.w || y0+y>=a.h || z0+z>=a.d) continue;
        float value=0.f;
        #pragma unroll
        for (int k=0;k<n2;++k) {
            const int64_t index=((z*Y+y)*sx+x+k)*a.c+channel;
            value+=static_cast<float>(a.k2[a.transpose ? n2-1-k : k])*second[index];
        }
        const int64_t index=batch*a.so[0]+(z0+z)*a.so[1]+(y0+y)*a.so[2]+(x0+x)*a.so[3]+channel*a.so[4];
        a.output[index]=static_cast<T>(value);
    }
}

size_t shared_bytes(int dim,int64_t c,int n1,int n2) {
    return sizeof(float)*(dim==3 ? Z : 1)*(Y+n1-1+Y)*(X+n2-1)*c;
}

template<int Dim,typename T>
void launch(const torch::Tensor& x,const std::vector<torch::Tensor>& kernels,
            torch::Tensor& out,bool transpose) {
    Args<T> a{};
    a.input=x.data_ptr<T>(); a.output=out.data_ptr<T>(); a.transpose=transpose;
    a.c=x.size(-1);
    a.si[0]=x.stride(0); a.si[4]=x.stride(-1);
    a.so[0]=out.stride(0); a.so[4]=out.stride(-1);
    int64_t shape[3]={1,1,1}; int lengths[3]={1,1,1}; const T* taps[3]={nullptr,nullptr,nullptr};
    for (int axis=0;axis<Dim;++axis) {
        const int source=transpose ? Dim-axis : axis+1;
        const int dest=axis+4-Dim;
        shape[dest-1]=x.size(source);
        a.si[dest]=x.stride(source); a.so[dest]=out.stride(source);
        lengths[dest-1]=kernels[source-1].numel(); taps[dest-1]=kernels[source-1].data_ptr<T>();
    }
    a.d=shape[0]; a.h=shape[1]; a.w=shape[2];
    a.n0=lengths[0];a.n1=lengths[1];a.n2=lengths[2];
    a.k0=taps[0];a.k1=taps[1];a.k2=taps[2];
    const int64_t tiles=x.size(0)*((a.d+(Dim==3 ? Z : 1)-1)/(Dim==3 ? Z : 1))*((a.h+Y-1)/Y)*((a.w+X-1)/X);
    const auto shared=shared_bytes(Dim,a.c,a.n1,a.n2);
    auto stream=at::cuda::getCurrentCUDAStream();
    const bool uniform=a.n1==a.n2 && (Dim==2 || a.n0==a.n1);
    if (uniform && a.n1==3) smooth_tile<Dim,3,T><<<tiles,THREADS,shared,stream>>>(a);
    else if (uniform && a.n1==5) smooth_tile<Dim,5,T><<<tiles,THREADS,shared,stream>>>(a);
    else smooth_tile<Dim,0,T><<<tiles,THREADS,shared,stream>>>(a);
}
} // namespace

bool field_smoothing_supported(torch::Tensor x,std::vector<torch::Tensor> kernels) {
    if (!x.is_cuda() || (x.dim()!=4 && x.dim()!=5) || x.numel()==0 ||
        (x.scalar_type()!=at::kFloat && x.scalar_type()!=at::kHalf && x.scalar_type()!=at::kBFloat16) ||
        kernels.size()!=static_cast<size_t>(x.dim()-2)) return false;
    for (const auto& k:kernels)
        if (k.device()!=x.device() || k.dtype()!=x.dtype() || k.dim()!=1 || !k.is_contiguous() ||
            k.numel()<1 || k.numel()%2==0 || k.numel()>63) return false;
    const int dim=x.dim()-2;
    const auto* props=at::cuda::getDeviceProperties(x.get_device());
    const size_t shared=std::max(shared_bytes(dim,x.size(-1),kernels[dim-2].numel(),kernels[dim-1].numel()),
                                 shared_bytes(dim,x.size(-1),kernels[1].numel(),kernels[0].numel()));
    const int64_t tiles=x.size(0)*((x.size(1)+(dim==3 ? Z : Y)-1)/(dim==3 ? Z : Y))*
        ((x.size(2)+(dim==3 ? Y : X)-1)/(dim==3 ? Y : X))*
        (dim==3 ? (x.size(3)+X-1)/X : 1);
    const int64_t reverse_tiles=x.size(0)*((x.size(dim)+(dim==3 ? Z : Y)-1)/(dim==3 ? Z : Y))*
        ((x.size(dim-1)+(dim==3 ? Y : X)-1)/(dim==3 ? Y : X))*
        (dim==3 ? (x.size(1)+X-1)/X : 1);
    return shared<=props->sharedMemPerBlock && THREADS<=props->maxThreadsPerBlock &&
           std::max(tiles,reverse_tiles)<=props->maxGridSize[0];
}

void smooth_field_cuda(torch::Tensor x,std::vector<torch::Tensor> kernels,torch::Tensor out,bool transpose) {
    TORCH_CHECK(field_smoothing_supported(x,kernels),"unsupported fused field smoothing input/kernels/device");
    TORCH_CHECK(out.device()==x.device() && out.dtype()==x.dtype() && out.sizes()==x.sizes() && out.is_non_overlapping_and_dense(),
                "fused field smoothing output must match input and have dense nonoverlapping strides");
    TORCH_CHECK(x.storage().unsafeGetStorageImpl()!=out.storage().unsafeGetStorageImpl(),
                "fused field smoothing requires distinct input/output storage");
    const c10::cuda::CUDAGuard guard(x.device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,x.scalar_type(),"smooth_field",[&] {
        if (x.dim()==5) launch<3,scalar_t>(x,kernels,out,transpose);
        else launch<2,scalar_t>(x,kernels,out,transpose);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
