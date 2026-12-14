#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr int H=320, N=1025, B=8;

void project(const float *w, const float *x, const float *bias, float *y, int rows) {
    std::memcpy(y,bias,rows*sizeof(float));
    cblas_sgemv(CblasRowMajor,CblasNoTrans,rows,H,1,w,H,x,1,1,y,1);
}
}

// GigaAM v4 greedy RNN-T. Predictor input projections are cached per token.
// Score multiple frames together until the next non-blank changes the state.
extern "C" int greedy(const float *x, int frames, const float *inputs,
                      const float *wh, const float *pw, const float *pb,
                      const float *ow, const float *ob, int *out) {
    float state[H]={}, cell[H]={}, gates[4*H], pred[H], joint[B*H], scores[B*N];
    int step=0, size=0, symbols=0, previous=N-1;
    const int width=4*H;
    while(step<frames) {
        project(wh,state,inputs+previous*4*H,gates,4*H);
        // sigmoid(z) = 0.5 + 0.5*tanh(z/2)
        for(int j=0;j<4*H;++j) if(j<2*H || j>=3*H) gates[j]*=0.5f;
        vvtanhf(gates,gates,&width);
        for(int j=0;j<H;++j) {
            cell[j]=0.5f*((1+gates[H+j])*cell[j]+(1+gates[j])*gates[2*H+j]);
        }
        vvtanhf(state,cell,&H);
        for(int j=0;j<H;++j) state[j]*=0.5f*(1+gates[3*H+j]);
        project(pw,state,pb,pred,H);
        bool emitted=false;
        while(step<frames && !emitted) {
            int rows=std::min(B,frames-step);
            for(int t=0;t<rows;++t)
                for(int j=0;j<H;++j)
                    joint[t*H+j]=std::max(0.f,pred[j]+x[(step+t)*H+j]);
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,rows,N,H,1,joint,H,ow,H,0,scores,N);
            for(int t=0;t<rows;++t) {
                float *row=scores+t*N;
                vDSP_vadd(row,1,ob,1,row,1,N);
                float best;
                vDSP_Length id;
                vDSP_maxvi(row,1,&best,&id,N);
                if(id!=N-1) {
                    out[size++]=previous=int(id);
                    emitted=true;
                    if(++symbols<5) break;
                }
                ++step;
                symbols=0;
                if(emitted) break;
            }
        }
    }
    return size;
}
