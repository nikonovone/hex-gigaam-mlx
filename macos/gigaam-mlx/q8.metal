// One SIMD group per 8*R x 8*C output tile. Scales stay in registers
// for all four 8-wide products that use the same GGUF block.
const uint M = src_shape[0], K = src_shape[1], N = scale_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint row = (lane / 4 & 4) + (lane / 2 % 4);
const uint col = (lane / 4 & 2) * 2 + lane % 2 * 2;
const uint m = threadgroup_position_in_grid.y * (R*8) + row;
const uint n = threadgroup_position_in_grid.x * (C*8) + col;
simdgroup_float8x8 acc[R][C];
#pragma clang loop unroll(full)
for (int i=0;i<R;i++)
    for(int j=0;j<C;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8>(0.f);
for(uint b=0;b<K/32;b++){
    half2 scales[C];
    char4 lo[C], hi[C];
    #pragma clang loop unroll(full)
    for(int j=0;j<C;j++){
        uint channel = n+8*j;
        scales[j]=*((device const half2*)(scale+b*N+channel));
        uint offset = ((b*N+channel-col)*32 + row*32 + col*4);
        lo[j]=*((device const char4*)(packed+offset));
        hi[j]=*((device const char4*)(packed+offset+4));
    }
    #pragma clang loop unroll(full)
    for(int u=0;u<4;u++){
        simdgroup_half8x8 a[R], w[C];
        #pragma clang loop unroll(full)
        for(int i=0;i<R;i++){
            uint r=min(m+8*i,M-1);
            half2 pair=*((device const half2*)(src+r*K+b*32+u*8+col));
            a[i].thread_elements()[0]=pair.x;
            a[i].thread_elements()[1]=pair.y;
        }
        #pragma clang loop unroll(full)
        for(int j=0;j<C;j++){
            char4 v=u<2?lo[j]:hi[j];
            half2 f=half2((u%2)==0?v.xy:v.zw)*scales[j];
            w[j].thread_elements()[0]=f.x;
            w[j].thread_elements()[1]=f.y;
        }
        #pragma clang loop unroll(full)
        for(int i=0;i<R;i++){
            #pragma clang loop unroll(full)
            for(int j=0;j<C;j++)
                simdgroup_multiply_accumulate(acc[i][j],a[i],w[j],acc[i][j]);
        }
    }
}
#pragma clang loop unroll(full)
for(int i=0;i<R;i++){
    uint r=m+8*i;
    if(r<M){
        #pragma clang loop unroll(full)
        for(int j=0;j<C;j++){
            uint p=n+8*j;
            half2 add=*((device const half2*)(bias+p));
            half2 val=half2(float2(acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1])+float2(add));
            if (OP==1) {
                val=val*half2(1.0f/(1.0f+metal::fast::exp(-float2(val))));
            } else if (OP==2) {
                val+=*((device const half2*)(skip+r*N+p));
            }
            *((device half2*)(dst+r*N+p))=val;
        }
    }
}
