// plain replacement of the few AVX-512 operations used by lp.h
#pragma once
#include <cmath>
#include <algorithm>
struct alignas(64) __m512d{ double v[8]; }; typedef unsigned char __mmask8; enum{_CMP_GT_OQ,_CMP_LE_OQ};
#define L8 for(int i=0;i<8;i++)
static inline __m512d _mm512_set1_pd(double a){ __m512d r; L8 r.v[i]=a; return r; }
static inline __m512d _mm512_setzero_pd(){ return _mm512_set1_pd(0); }
static inline __m512d _mm512_load_pd(const double*p){ __m512d r; L8 r.v[i]=p[i]; return r; }
static inline void _mm512_store_pd(double*p,__m512d a){ L8 p[i]=a.v[i]; }
static inline __m512d _mm512_fmadd_pd(__m512d a,__m512d b,__m512d c){ L8 c.v[i]+=a.v[i]*b.v[i]; return c; }
static inline __m512d _mm512_mul_pd(__m512d a,__m512d b){ L8 a.v[i]*=b.v[i]; return a; }
static inline __m512d _mm512_abs_pd(__m512d a){ L8 a.v[i]=fabs(a.v[i]); return a; }
static inline __m512d _mm512_min_pd(__m512d a,__m512d b){ L8 a.v[i]=a.v[i]<b.v[i]?a.v[i]:b.v[i]; return a; }
static inline __mmask8 _mm512_cmp_pd_mask(__m512d a,__m512d b,int op){ unsigned k=0; if(op==_CMP_GT_OQ) L8 k|=(unsigned)(a.v[i]>b.v[i])<<i; else L8 k|=(unsigned)(a.v[i]<=b.v[i])<<i; return k; }
static inline __m512d _mm512_mask_div_pd(__m512d s,__mmask8 k,__m512d a,__m512d b){ L8 if(k>>i&1) s.v[i]=a.v[i]/b.v[i]; return s; }
static inline __m512d _mm512_mask_min_pd(__m512d s,__mmask8 k,__m512d a,__m512d b){ L8 if(k>>i&1) s.v[i]=a.v[i]<b.v[i]?a.v[i]:b.v[i]; return s; }
static inline __m512d _mm512_mask3_fmadd_pd(__m512d a,__m512d b,__m512d c,__mmask8 k){ L8 if(k>>i&1) c.v[i]+=a.v[i]*b.v[i]; return c; }
static inline double _mm512_reduce_min_pd(__m512d a){ double m=a.v[0]; L8 m=a.v[i]<m?a.v[i]:m; return m; }
static inline double _mm512_reduce_add_pd(__m512d a){ double m=0; L8 m+=a.v[i]; return m; }
