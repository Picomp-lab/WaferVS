#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <string.h>
#include <omp.h>
#include <immintrin.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  long bytes = argc>1?atol(argv[1])*1000000L:16000000L; // MB
  int nt = argc>2?atoi(argv[2]):1;
  long n=bytes/8; uint64_t* a=aligned_alloc(64,n*8);
  for(long i=0;i<n;i++)a[i]=i;
  volatile uint64_t sink=0;
  for(int w=0;w<3;w++){ // warmup + timed
    double t0=now(); uint64_t s=0;
    #pragma omp parallel for reduction(+:s) num_threads(nt) schedule(static)
    for(long i=0;i<n;i++) s+=__builtin_popcountll(a[i]);
    double t1=now(); sink+=s;
    if(w==2) printf("popcount-read %ldMB nt=%d: %.2f ms  %.1f GB/s\n",bytes/1000000,nt,(t1-t0)*1e3,bytes/(t1-t0)/1e9);
  }
  // pure read bandwidth (sum)
  for(int w=0;w<3;w++){
    double t0=now(); uint64_t s=0;
    #pragma omp parallel for reduction(+:s) num_threads(nt) schedule(static)
    for(long i=0;i<n;i++) s+=a[i];
    double t1=now(); sink+=s;
    if(w==2) printf("pure-read     %ldMB nt=%d: %.2f ms  %.1f GB/s\n",bytes/1000000,nt,(t1-t0)*1e3,bytes/(t1-t0)/1e9);
  }
  return sink==42?1:0;
}
