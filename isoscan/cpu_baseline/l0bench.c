// IsoScan-equivalent CPU cascade: RaBitQ 1-bit L0 full-scan (AVX-512 vpshufb/vpsadbw
// popcount) + global top-K0 select + int4 L1 refine + top-100.  SIFT1M, batch=1.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#define D 128
#define K 100

static double now(){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }

static void* rd(const char* f, size_t bytes){
    int fd=open(f,O_RDONLY); if(fd<0){perror(f);exit(1);}
    void* p=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE|MAP_POPULATE,fd,0);
    if(p==MAP_FAILED){perror("mmap");exit(1);}
    close(fd); return p;
}

// nibble popcount LUT broadcast to all 4 128-bit lanes
static inline __m512i lut_bcast(){
    __m128i t=_mm_set_epi8(4,3,3,2,3,2,2,1,3,2,2,1,2,1,1,0);
    return _mm512_broadcast_i32x4(t);
}

// L0: compute proxy[] for all N vectors for one query.
// codes: N*16 u8 ; planes: 4*16 u8 ; norm_sq,cvec: N f32 ; Pi: N u16 ; aff: Aq,Bq,Cq
static void l0_scan(const uint8_t* codes, const uint8_t* planes,
                    const float* norm_sq, const float* cvec, const uint16_t* Pi,
                    float Aq, float Bq, float Cq, long N, float* proxy, int nthreads){
    const __m512i lut=lut_bcast();
    const __m512i lowm=_mm512_set1_epi8(0x0f);
    const __m512i zero=_mm512_setzero_si512();
    __m512i pl[4];
    for(int b=0;b<4;b++) pl[b]=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(planes+16*b)));
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for(long blk=0; blk<N/4; blk++){
        __m512i v=_mm512_loadu_si512((const __m512i*)(codes+64*blk)); // 4 vectors
        __m512i acc=zero;
        for(int b=0;b<4;b++){
            __m512i x=_mm512_and_si512(v,pl[b]);
            __m512i lo=_mm512_and_si512(x,lowm);
            __m512i hi=_mm512_and_si512(_mm512_srli_epi16(x,4),lowm);
            __m512i pc=_mm512_add_epi8(_mm512_shuffle_epi8(lut,lo),_mm512_shuffle_epi8(lut,hi));
            __m512i s=_mm512_sad_epu8(pc,zero);        // 8x u64: popcount per 64-bit word
            acc=_mm512_add_epi64(acc,_mm512_slli_epi64(s,b));
        }
        uint64_t a[8]; _mm512_storeu_si512((__m512i*)a,acc);
        long base=4*blk;
        for(int j=0;j<4;j++){
            long i=base+j;
            float rawi=(float)(a[2*j]+a[2*j+1]);
            float ipq=Aq*rawi + Bq*(float)Pi[i] + Cq;
            proxy[i]=norm_sq[i]-2.0f*cvec[i]*ipq;
        }
    }
}

// scalar popcnt reference L0 (for throughput comparison)
static void l0_scan_scalar(const uint8_t* codes, const uint8_t* planes,
                    const float* norm_sq, const float* cvec, const uint16_t* Pi,
                    float Aq, float Bq, float Cq, long N, float* proxy, int nthreads){
    uint64_t p0[2],p1[2],p2[2],p3[2];
    memcpy(p0,planes+0,16); memcpy(p1,planes+16,16); memcpy(p2,planes+32,16); memcpy(p3,planes+48,16);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for(long i=0;i<N;i++){
        uint64_t w0,w1; memcpy(&w0,codes+16*i,8); memcpy(&w1,codes+16*i+8,8);
        long rawi = (long)(_mm_popcnt_u64(w0&p0[0])+_mm_popcnt_u64(w1&p0[1]))*1
                  + (long)(_mm_popcnt_u64(w0&p1[0])+_mm_popcnt_u64(w1&p1[1]))*2
                  + (long)(_mm_popcnt_u64(w0&p2[0])+_mm_popcnt_u64(w1&p2[1]))*4
                  + (long)(_mm_popcnt_u64(w0&p3[0])+_mm_popcnt_u64(w1&p3[1]))*8;
        float ipq=Aq*(float)rawi + Bq*(float)Pi[i] + Cq;
        proxy[i]=norm_sq[i]-2.0f*cvec[i]*ipq;
    }
}

typedef struct{float v; int id;} HE;
static void heap_sift_down(HE* h,int n,int i){
    for(;;){int l=2*i+1,r=2*i+2,m=i;
        if(l<n&&h[l].v>h[m].v)m=l; if(r<n&&h[r].v>h[m].v)m=r;
        if(m==i)break; HE t=h[i];h[i]=h[m];h[m]=t; i=m;}
}
// histogram / radix select of ~K0 smallest proxies -> candidate ids in cand[].
// 3 sequential passes (min/max, histogram, collect); cache-friendly. sv unused.
#define NB 2048
// robust top-K0 select: 2-level histogram (zoom into the cutoff bin) so the
// threshold is value-accurate even when the proxy range has outliers. This avoids
// index-order truncation that corrupts candidate sets for heavy-tailed queries.
static void histo(const float* proxy,long N,float lo,float hi,long* hist,int nthreads){
    float scale=(NB-1)/(hi-lo+1e-20f);
    memset(hist,0,sizeof(long)*NB);
    #pragma omp parallel num_threads(nthreads)
    {
        long lh[NB]; memset(lh,0,sizeof(lh));
        #pragma omp for schedule(static) nowait
        for(long i=0;i<N;i++){ float v=proxy[i]; if(v<lo||v>hi)continue;
            int b=(int)((v-lo)*scale); if(b<0)b=0; else if(b>=NB)b=NB-1; lh[b]++; }
        for(int b=0;b<NB;b++) if(lh[b]){
            #pragma omp atomic
            hist[b]+=lh[b]; }
    }
}
static int select_topk0(const float* proxy,long N,int K0,int* cand,int nthreads){
    float mn=proxy[0],mx=proxy[0];
    #pragma omp parallel for reduction(min:mn) reduction(max:mx) num_threads(nthreads) schedule(static)
    for(long i=1;i<N;i++){ float v=proxy[i]; mn=v<mn?v:mn; mx=v>mx?v:mx; }
    long hist[NB];
    float lo=mn, hi=mx; long below=0;   // count strictly below current window
    float thr=mx;
    for(int level=0; level<3; level++){
        histo(proxy,N,lo,hi,hist,nthreads);
        float bw=(hi-lo)/NB; long cum=below; int b;
        for(b=0;b<NB;b++){ long c=hist[b]; if(cum+c>=K0){ thr=lo+(b+1)*bw;
                if(c<=1024 || bw<1e-4f){ b=NB; } // cutoff bin small -> threshold accurate
                else { hi=lo+(b+1)*bw; lo=lo+b*bw; below=cum; } break; }
            cum+=c; }
        if(b==NB) break;      // converged
    }
    int cnt=0, cap=K0+16384;
    for(long i=0;i<N && cnt<cap;i++) if(proxy[i]<=thr) cand[cnt++]=(int)i;
    return cnt;
}

static inline void heap_push(HE* h,int* n,float v,int id){
    if(*n<K){ h[*n].v=v; h[*n].id=id; (*n)++;
        if(*n==K) for(int k=K/2-1;k>=0;k--) heap_sift_down(h,K,k);
    } else if(v<h[0].v){ h[0].v=v; h[0].id=id; heap_sift_down(h,K,0); }
}
// L1 int4 refine (packed nibbles) -> top-100 ids by dl1
static void l1_refine(const int* cand,int nc,const uint8_t* c4,const uint16_t* omin16,
                      const uint16_t* step16,const float* O1norm,float qnorm,float Sq,
                      const float* q,int* out_ids,int* out_n,int nthreads){
    HE gh[K*64]; int gn=0;  // collected local tops (K per thread)
    #pragma omp parallel num_threads(nthreads)
    {
        HE h[K]; int n=0;
        #pragma omp for schedule(static) nowait
        for(int c=0;c<nc;c++){
            if(c+8<nc) __builtin_prefetch(c4+(long)cand[c+8]*64,0,0);
            int id=cand[c];
            const uint8_t* p=c4+(long)id*64;
            float omin=_cvtsh_ss(omin16[id]), step=_cvtsh_ss(step16[id]);
            float cdotq=0.f;
            for(int j=0;j<64;j++){ cdotq += (float)(p[j]&0xf)*q[2*j] + (float)(p[j]>>4)*q[2*j+1]; }
            float dl1=O1norm[id]-2.0f*(omin*Sq+step*cdotq)+qnorm;
            heap_push(h,&n,dl1,id);
        }
        #pragma omp critical
        { for(int i=0;i<n;i++) gh[gn++]=h[i]; }
    }
    // merge local tops -> global top-K
    HE h[K]; int n=0;
    for(int i=0;i<gn;i++) heap_push(h,&n,gh[i].v,gh[i].id);
    for(int i=0;i<n;i++) out_ids[i]=h[i].id;
    *out_n=n;
}

static int cmpd(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return x<y?-1:x>y;}

int main(int argc,char**argv){
    const char* DIR="/home/caesar/.tmp/cpu_bench/data";
    int K0 = argc>1?atoi(argv[1]):512;
    int nthreads = argc>2?atoi(argv[2]):1;
    int nq_time = argc>3?atoi(argv[3]):1000;
    int use_scalar = argc>4?atoi(argv[4]):0;
    int recall_nq = argc>5?atoi(argv[5]):2000;
    char f[512];
    long N,Nq,Dd,B1,Kk;
    { snprintf(f,512,"%s/meta.txt",DIR); FILE* fp=fopen(f,"r");
      fscanf(fp,"N %ld Nq %ld D %ld B1 %ld K %ld",&N,&Nq,&Dd,&B1,&Kk); fclose(fp);}
    fprintf(stderr,"N=%ld Nq=%ld K0=%d threads=%d scalar=%d\n",N,Nq,K0,nthreads,use_scalar);

    snprintf(f,512,"%s/l0_codes.u8",DIR);    uint8_t* codes=rd(f,(size_t)N*16);
    snprintf(f,512,"%s/l0_popfull.u16",DIR);  uint16_t* Pi=rd(f,(size_t)N*2);
    snprintf(f,512,"%s/norm_sq.f32",DIR);     float* norm_sq=rd(f,(size_t)N*4);
    snprintf(f,512,"%s/cvec.f32",DIR);        float* cvec=rd(f,(size_t)N*4);
    snprintf(f,512,"%s/l1_codes_i4.u8",DIR);  uint8_t* c4=rd(f,(size_t)N*64);
    snprintf(f,512,"%s/l1_omin.f16",DIR);     uint16_t* omin16=rd(f,(size_t)N*2);
    snprintf(f,512,"%s/l1_step.f16",DIR);     uint16_t* step16=rd(f,(size_t)N*2);
    snprintf(f,512,"%s/l1_O1norm.f32",DIR);   float* O1norm=rd(f,(size_t)N*4);
    snprintf(f,512,"%s/q_planes.u8",DIR);     uint8_t* qpl=rd(f,(size_t)Nq*4*16);
    snprintf(f,512,"%s/q_affine.f32",DIR);    float* qaff=rd(f,(size_t)Nq*4*4);
    snprintf(f,512,"%s/q_Sq.f32",DIR);        float* qSq=rd(f,(size_t)Nq*4);
    snprintf(f,512,"%s/oquery.f32",DIR);      float* oq=rd(f,(size_t)Nq*D*4);
    snprintf(f,512,"%s/gt.i32",DIR);          int32_t* gt=rd(f,(size_t)Nq*100*4);

    float* proxy; if(posix_memalign((void**)&proxy,64,(size_t)N*4)){perror("proxy");exit(1);}
    int* candbuf; if(posix_memalign((void**)&candbuf,64,(size_t)(K0+16384)*4)){perror("cand");exit(1);}

    void (*l0fn)(const uint8_t*,const uint8_t*,const float*,const float*,const uint16_t*,float,float,float,long,float*,int)
        = use_scalar? l0_scan_scalar : l0_scan;

    // recall over all Nq (untimed correctness), plus timing over nq_time queries
    long recall_hits=0; long recall_q=0; long ceil_hits=0; int debug=getenv("DBG")?1:0;
    double *tL0=malloc(sizeof(double)*nq_time), *tSel=malloc(sizeof(double)*nq_time),
           *tL1=malloc(sizeof(double)*nq_time), *tTot=malloc(sizeof(double)*nq_time);

    fprintf(stderr,"loaded ok, starting recall loop\n");
    long recall_cap = recall_nq<Nq?recall_nq:Nq;
    long rstart = getenv("RSTART")?atol(getenv("RSTART")):0;
    // warmup (bring codes into cache/page in) + recall
    for(long q=rstart;q<rstart+recall_cap && q<Nq;q++){
        // progress
        const uint8_t* planes=qpl+(size_t)q*64;
        float Aq=qaff[q*4+0],Bq=qaff[q*4+1],Cq=qaff[q*4+2],qnorm=qaff[q*4+3];
        l0fn(codes,planes,norm_sq,cvec,Pi,Aq,Bq,Cq,N,proxy,nthreads);
        int nc=select_topk0(proxy,N,K0,candbuf,nthreads);
        int ids[K],nn; l1_refine(candbuf,nc,c4,omin16,step16,O1norm,qnorm,qSq[q],oq+(size_t)q*D,ids,&nn,nthreads);
        // recall vs gt + candidate ceiling
        int h=0,ceil=0; const int32_t* g=gt+q*100;
        for(int a=0;a<nn;a++){ for(int b=0;b<100;b++) if(ids[a]==g[b]){h++;break;} }
        for(int b=0;b<100;b++){ for(int a=0;a<nc;a++) if(candbuf[a]==g[b]){ceil++;break;} }
        recall_hits+=h; recall_q++; ceil_hits+=ceil;
        if(debug && h<50) fprintf(stderr,"  q=%ld h=%d ceil=%d nc=%d\n",q,h,ceil,nc);
    }
    double recall=(double)recall_hits/(recall_q*100.0);
    double ceilr=(double)ceil_hits/(recall_q*100.0);

    // timing
    for(int it=0; it<nq_time; it++){
        long q=it % Nq;
        const uint8_t* planes=qpl+(size_t)q*64;
        float Aq=qaff[q*4+0],Bq=qaff[q*4+1],Cq=qaff[q*4+2],qnorm=qaff[q*4+3];
        double t0=now();
        l0fn(codes,planes,norm_sq,cvec,Pi,Aq,Bq,Cq,N,proxy,nthreads);
        double t1=now();
        int nc=select_topk0(proxy,N,K0,candbuf,nthreads);
        double t2=now();
        int ids[K],nn; l1_refine(candbuf,nc,c4,omin16,step16,O1norm,qnorm,qSq[q],oq+(size_t)q*D,ids,&nn,nthreads);
        double t3=now();
        tL0[it]=(t1-t0)*1e6; tSel[it]=(t2-t1)*1e6; tL1[it]=(t3-t2)*1e6; tTot[it]=(t3-t0)*1e6;
    }
    qsort(tL0,nq_time,sizeof(double),cmpd); qsort(tSel,nq_time,sizeof(double),cmpd);
    qsort(tL1,nq_time,sizeof(double),cmpd); qsort(tTot,nq_time,sizeof(double),cmpd);
    #define P50(a) a[nq_time/2]
    #define P99(a) a[(int)(nq_time*0.99)]
    double gbytes=(double)N*16.0/1e9; // L0 code stream per query
    printf("{\n");
    printf("  \"N\": %ld, \"K0\": %d, \"threads\": %d, \"kernel\": \"%s\",\n",N,K0,nthreads,use_scalar?"scalar_popcnt":"avx512_pshufb");
    printf("  \"recall@100\": %.4f, \"cand_ceiling\": %.4f, \"nq_recall\": %ld, \"nq_timed\": %d,\n",recall,ceilr,recall_q,nq_time);
    printf("  \"L0_us\":  {\"p50\": %.2f, \"p99\": %.2f},\n",P50(tL0),P99(tL0));
    printf("  \"sel_us\": {\"p50\": %.2f, \"p99\": %.2f},\n",P50(tSel),P99(tSel));
    printf("  \"L1_us\":  {\"p50\": %.2f, \"p99\": %.2f},\n",P50(tL1),P99(tL1));
    printf("  \"total_us\": {\"p50\": %.2f, \"p99\": %.2f},\n",P50(tTot),P99(tTot));
    printf("  \"L0_ns_per_vec\": %.4f, \"L0_GBps\": %.1f\n",P50(tL0)*1000.0/N, gbytes/(P50(tL0)*1e-6));
    printf("}\n");
    return 0;
}
