// Positive-part current masks and fractional root updates for the 10 uV local limit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

API int box_candidates(int n,int ng,int dim,int np,int nm,
  const int* keys,const int* ptr,const double* h,const double* current,const double* groupcap,
  const double* coeff,const double* hi,const int* order,const double* lo,const double* scale,
  double pad,double* best,int* winner,std::int64_t* stats) {
  if(n<=0) return 1;
  *winner=order[0];*best=-1;
  for(int at=0;at<n;at++) {
    int j=order[at];
    if(j<0 || j>=nm) return 2;
    if(hi[j]+pad<*best) break;
    const double* cj=coeff+j*np;
    double score=0;
    stats[0]++;
    for(int g=0;g<ng;g++) {
      if(ptr[g]==ptr[g+1]) continue;
      const int* ids=keys+g*dim;
      double vals[16]={};
      double low=0,high=0,linear=0;
      if(dim>16) return 3;
      for(int k=0;k<dim;k++) {
        vals[k]=cj[ids[k]];
        if(groupcap[g*dim+k]>0) { low=std::min(low,vals[k]);high=std::max(high,vals[k]); }
        linear+=vals[k]*groupcap[g*dim+k];
      }
      if(low>=0) score+=linear;
      else if(high>0) {
        stats[1]++;stats[2]+=ptr[g+1]-ptr[g];
        for(int i=ptr[g];i<ptr[g+1];i++) {
          double v=0;
          for(int k=0;k<dim;k++) v+=h[i*dim+k]*vals[k];
          score+=current[i]*std::max(v,0.);
        }
      }
    }
    if(score>*best) {*best=score;*winner=j;}
    if(score<lo[j]-pad || score>hi[j]+pad) return 4;
  }
  return 0;
}

API int box_pack(int ng,int d,const int* keys,const int* ptr,
 const int* original,const double* weight,const double* cap,const double* coeff,
 unsigned char* mask,double* value,double* amps) {
 int count=0;*value=0;*amps=0;
 for(int g=0;g<ng;g++) {
  double v[16];if(d>16)return -1;
  for(int j=0;j<d;j++)v[j]=coeff[keys[g*d+j]];
  for(int i=ptr[g];i<ptr[g+1];i++) {
   double gain=0;for(int j=0;j<d;j++)gain+=weight[i*d+j]*v[j];
   if(gain>0){int t=original[i];mask[t/8]|=1<<(t%8);count++;*amps+=cap[i];*value+=cap[i]*gain;}
  }
 }
 return count;
}


// Exact positive-part update for one monitor. A homogeneous-sign component
// contributes its full harmonic current moment without visiting its pins.

API int stream_root(
    int groups, int dim, const int* keys, const int* ptr, const double* weights,
    const double* cap, const double* group_cap, const double* coef,
    const double* w, double wm, double delta, double start, double* result) {
    std::vector<double> aa(dim), bb(dim), cc(dim);
    double t=start;
    for(int pass=0;pass<=ptr[groups]+1;++pass) {
        double a=0.,b=0.;
        for(int g=0;g<groups;++g) {
            if(ptr[g]==ptr[g+1])continue;
            const int off=g*dim;
            bool all=true,any=false;
            double fulla=0.,fullb=0.;
            for(int j=0;j<dim;++j) {
                auto id=keys[off+j];
                aa[j]=coef[id]; bb[j]=wm*w[id]; cc[j]=aa[j]-t*bb[j];
                const double mass=group_cap[off+j];
                if(mass>0.) {
                    all=all && cc[j]>=0.; any=any || cc[j]>0.;
                    fulla+=mass*aa[j]; fullb+=mass*bb[j];
                }
            }
            if(!any) continue;
            if(all) {
                a+=fulla;b+=fullb;
                continue;
            }
            for(int i=ptr[g];i<ptr[g+1];++i) {
                auto h=weights+i*dim;
                double test=0.;
                for(int j=0;j<dim;++j)test+=h[j]*cc[j];
                if(test<=0.)continue;
                double ai=0.,bi=0.;
                for(int j=0;j<dim;++j) {ai+=h[j]*aa[j];bi+=h[j]*bb[j];}
                a+=cap[i]*ai;b+=cap[i]*bi;
            }
        }
        if(b==0.) {
            *result=a>delta?std::numeric_limits<double>::infinity():t;
            return pass+1;
        }
        double next=(a-delta)/b;
        if(next<=t || next-t<=4.*std::numeric_limits<double>::epsilon()*std::abs(next)) {
            *result=std::max(t,next);
            return pass+1;
        }
        t=next;
    }
    return -1;
}


// Exact box linear-fractional row oracle. Each update uses a real on/off mask.

API
int guard_root(const double* intercept,const double* response,const double* cap,int n,
               double monitor,double delta,double start,double* ratio,int* steps) {
    double t=start;
    for(int it=0;it<=n+1;++it) {
        double a=0.,b=0.;
        for(int i=0;i<n;++i) {
            double slope=monitor*response[i];
            if(intercept[i]>t*slope) {
                a+=intercept[i]*cap[i];
                b+=slope*cap[i];
            }
        }
        *steps=it+1;
        if(b==0.) {
            *ratio=a>delta?std::numeric_limits<double>::infinity():t;
            return a>delta?2:(it?1:0);
        }
        double next=(a-delta)/b;
        if(next<=t || next-t<=4.*std::numeric_limits<double>::epsilon()*std::abs(next)) {
            *ratio=std::max(t,next);
            return it||next>start?1:0;
        }
        t=next;
    }
    return -1;
}
