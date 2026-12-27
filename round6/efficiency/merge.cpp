// C ABI; exact on discrete concave finite supports, guarded fallback.
#include <cmath>
#include <algorithm>
#include <limits>
extern "C" int merge_concave(const double *a, int na, const double *b, int nb, double *z) {
    if (na <= 0 || nb <= 0) return -1;
    for (int i=0;i<na;i++) if(!std::isfinite(a[i])) return -2;
    for (int j=0;j<nb;j++) if(!std::isfinite(b[j])) return -2;
    for (int i=1;i<na-1;i++)
        if ((long double)a[i+1]-(long double)a[i] > (long double)a[i]-(long double)a[i-1]) return 1;
    for (int j=1;j<nb-1;j++)
        if ((long double)b[j+1]-(long double)b[j] > (long double)b[j]-(long double)b[j-1]) return 1;
    int i=0,j=0;
    z[0] = a[0]+b[0];
    while (i<na-1 || j<nb-1) {
        if (j==nb-1 || (i<na-1 &&
            (long double)a[i+1]-(long double)a[i] >= (long double)b[j+1]-(long double)b[j])) ++i;
        else ++j;
        z[i+j]=a[i]+b[j]; // no accumulated increments
    }
    return 0;
}

extern "C" int project_monotone(const double *a,int na,int a0,
                                 const double *b,int nb,int b0,
                                 double th,double nneg,double npos,
                                 int pcneg,int pcpos,bool lower,double *out) {
    if(na<=0 || nb<=0) return 2;
    for(int i=0;i<na;i++) if(!std::isfinite(a[i]))return 1;
    for(int j=0;j<nb;j++) if(!std::isfinite(b[j]))return 1;
    for(int i=1;i<na;i++) if(lower ? a[i]>a[i-1] : a[i]<a[i-1])return 1;
    for(int j=1;j<nb;j++) if(lower ? b[j]<b[j-1] : b[j]>b[j-1])return 1;
    // Lower: a nonincreasing, b nondecreasing. Upper: vice versa.
    int j=lower ? 0 : -1; bool found=false;
    double best=lower ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
    for(int i=0;i<na;i++){
      if(lower) {
        while(j<nb && a[i]+b[j] < th)++j;
        if(j==nb)break;
      } else {
        while(j+1<nb && a[i]+b[j+1] >= th)++j;
        if(j<0)continue;
      }
      const double v=(double)(j+b0+pcpos)/npos - (double)(i+a0+pcneg)/nneg;
      if(lower)best=std::min(best,v); else best=std::max(best,v);
      found=true;
    }
    if(!found)return 2;
    *out=best;return 0;
}
#include <vector>
// Construct certified score brackets for finite arrays with arbitrarily tiny
// concavity violations. Upward rounded suffix-max increments dominate every
// true increment; cumulative upward rounding dominates the envelope maximum.
// Lower scores are feasible original pairs, so bracket old floating maxplus.
extern "C" int merge_bracket(const double *a,int na,const double *b,int nb,double *lower,double *upper){
  if(na<=0||nb<=0)return 1;
  for(int i=0;i<na;i++)if(!std::isfinite(a[i]))return 1;
  for(int j=0;j<nb;j++)if(!std::isfinite(b[j]))return 1;
  const long double inf=std::numeric_limits<long double>::infinity();
  std::vector<long double> A(na-1),B(nb-1);
  for(int i=na-2;i>=0;--i){
    long double d=std::nextafter((long double)a[i+1]-(long double)a[i],inf);
    A[i]= i<na-2 ? std::max(d,A[i+1]) : d;
  }
  for(int j=nb-2;j>=0;--j){
    long double d=std::nextafter((long double)b[j+1]-(long double)b[j],inf);
    B[j]= j<nb-2 ? std::max(d,B[j+1]) : d;
  }
  int i=0,j=0;long double u=std::nextafter((long double)a[0]+(long double)b[0],inf);
  lower[0]=a[0]+b[0];upper[0]=std::nextafter((double)u,std::numeric_limits<double>::infinity());
  while(i<na-1||j<nb-1){
    if(j==nb-1 ||(i<na-1 && A[i]>=B[j])){u=std::nextafter(u+A[i],inf);++i;}
    else {u=std::nextafter(u+B[j],inf);++j;}
    lower[i+j]=a[i]+b[j];
    upper[i+j]=std::max(lower[i+j],std::nextafter((double)u,std::numeric_limits<double>::infinity()));
  }
  return 0;
}
