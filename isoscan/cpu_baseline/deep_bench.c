// DEEP100M-scale L0 full-scan + select measurement on synthetic codes.
// Same AVX-512 popcount L0 kernel as l0bench; content is random (latency/bandwidth
// only depend on layout+throughput, not code values). Sweeps N to expose the
// L3->DRAM bandwidth transition and the flat DRAM per-vector cost.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#define NB 4096
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static inline __m512i lutb(){__m128i t=_mm_set_epi8(4,3,3,2,3,2,2,1,3,2,2,1,2,1,1,0);return _mm512_broadcast_i32x4(t);}

static void l0_scan(const uint8_t* codes,const uint8_t* planes,const float* norm_sq,
                    const float* cvec,const uint16_t* Pi,float Aq,float Bq,float Cq,
                    long N,float* proxy,int nt){
    const __m512i lut=lutb(),lowm=_mm512_set1_epi8(0x0f),zero=_mm512_setzero_si512();
    __m512i pl[4];
    for(int b=0;b<4;b++) pl[b]=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(planes+16*b)));
    #pragma omp parallel for schedule(static) num_threads(nt)
    for(long blk=0;blk<N/4;blk++){
        __m512i v=_mm512_loadu_si512((const __m512i*)(codes+64*blk));
        __m512i acc=zero;
        for(int b=0;b<4;b++){
            __m512i x=_mm512_and_si512(v,pl[b]);
            __m512i lo=_mm512_and_si512(x,lowm),hi=_mm512_and_si512(_mm512_srli_epi16(x,4),lowm);
            __m512i pc=_mm512_add_epi8(_mm512_shuffle_epi8(lut,lo),_mm512_shuffle_epi8(lut,hi));
            acc=_mm512_add_epi64(acc,_mm512_slli_epi64(_mm512_sad_epu8(pc,zero),b));
        }
        uint64_t a[8]; _mm512_storeu_si512((__m512i*)a,acc);
        long base=4*blk;
        for(int j=0;j<4;j++){ long i=base+j; float rawi=(float)(a[2*j]+a[2*j+1]);
            proxy[i]=norm_sq[i]-2.0f*cvec[i]*(Aq*rawi+Bq*(float)Pi[i]+Cq); }
    }
}
static double sel_time(const float* proxy,long N,long K0,int* cand,int nt){
    double t0=now();
    float mn=proxy[0],mx=proxy[0];
    #pragma omp parallel for reduction(min:mn) reduction(max:mx) num_threads(nt) schedule(static)
    for(long i=1;i<N;i++){float v=proxy[i];mn=v<mn?v:mn;mx=v>mx?v:mx;}
    float scale=(NB-1)/(mx-mn+1e-20f);
    long hist[NB]; memset(hist,0,sizeof(hist));
    #pragma omp parallel num_threads(nt)
    { long lh[NB];memset(lh,0,sizeof(lh));
      #pragma omp for schedule(static) nowait
      for(long i=0;i<N;i++){int b=(int)((proxy[i]-mn)*scale);lh[b]++;}
      for(int b=0;b<NB;b++) if(lh[b]){
        #pragma omp atomic
        hist[b]+=lh[b]; } }
    long cum=0; int cutoff=NB-1;
    for(int b=0;b<NB;b++){cum+=hist[b]; if(cum>=K0){cutoff=b;break;}}
    float thr=mn+(cutoff+1)/scale; long cnt=0,cap=K0+16384;
    for(long i=0;i<N&&cnt<cap;i++) if(proxy[i]<=thr) cand[cnt++]=(int)i;
    return now()-t0;
}
static int cmpd(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return x<y?-1:x>y;}

int main(int argc,char**argv){
    long Nmax=argc>1?atol(argv[1])*1000000L:100000000L;
    int nt=argc>2?atoi(argv[2]):1;
    int reps=argc>3?atoi(argv[3]):15;
    fprintf(stderr,"allocating for Nmax=%ld nt=%d ...\n",Nmax,nt);
    uint8_t* codes=aligned_alloc(64,(size_t)Nmax*16);
    float* norm_sq=aligned_alloc(64,(size_t)Nmax*4);
    float* cvec=aligned_alloc(64,(size_t)Nmax*4);
    uint16_t* Pi=aligned_alloc(64,(size_t)Nmax*2);
    float* proxy=aligned_alloc(64,(size_t)Nmax*4);
    long K0max=(long)(0.016*Nmax)+16384;
    int* cand=aligned_alloc(64,(size_t)(K0max+16384)*4);
    if(!codes||!norm_sq||!cvec||!Pi||!proxy||!cand){fprintf(stderr,"alloc failed\n");return 2;}
    fprintf(stderr,"touching pages...\n");
    srand(1234);
    #pragma omp parallel for schedule(static) num_threads(2)
    for(long i=0;i<Nmax;i++){
        uint64_t x=(uint64_t)i*2654435761u+0x9e3779b97f4a7c15ULL; x^=x>>31; x*=0xbf58476d1ce4e5b9ULL;
        ((uint64_t*)codes)[2*i]=x; ((uint64_t*)codes)[2*i+1]=x*0xd6e8feb86659fd93ULL;
        norm_sq[i]=1.0f+(i%1000)*0.001f; cvec[i]=0.5f+(i%777)*0.0003f; Pi[i]=(uint16_t)(__builtin_popcountll(x)+__builtin_popcountll(x*3));
    }
    uint8_t planes[64]; for(int i=0;i<64;i++) planes[i]=rand()&0xff;
    long Ns[]={1000000,4000000,16000000,64000000,Nmax};
    int nN=sizeof(Ns)/sizeof(Ns[0]);
    printf("{\n  \"cpu\":\"Xeon 6248R VM\", \"threads\":%d,\n  \"sweep\":[\n",nt);
    for(int s=0;s<nN;s++){
        long N=Ns[s]; if(N>Nmax) N=Nmax;
        long K0=(long)(0.016*N);
        double *tl=malloc(sizeof(double)*reps),*ts=malloc(sizeof(double)*reps);
        for(int r=0;r<reps+2;r++){
            double t0=now(); l0_scan(codes,planes,norm_sq,cvec,Pi,30.0f,-2.0f,800.0f,N,proxy,nt);
            double t1=now(); double st=sel_time(proxy,N,K0,cand,nt);
            if(r>=2){ tl[r-2]=(t1-t0)*1e3; ts[r-2]=st*1e3; }
        }
        qsort(tl,reps,sizeof(double),cmpd); qsort(ts,reps,sizeof(double),cmpd);
        double l0=tl[reps/2], sel=ts[reps/2];
        double gb=(double)N*16.0/1e9;
        printf("    {\"N\":%ld,\"K0\":%ld,\"L0_ms\":%.2f,\"sel_ms\":%.2f,\"L0_ns_per_vec\":%.3f,\"L0_GBps_codes\":%.1f,\"L0_GBps_total\":%.1f}%s\n",
               N,K0,l0,sel,l0*1e6/N, gb/(l0/1e3), ((double)N*30.0/1e9)/(l0/1e3), s<nN-1?",":"");
        fflush(stdout);
    }
    printf("  ]\n}\n");
    return 0;
}
