// Same loss as the NumPy reference. Compute symmetric pairs of activations,
// first derivatives and directional mixed derivatives in one streaming pass.
#include <cmath>
#include <algorithm>
constexpr int K=48;
template<int L,bool grad> double calc(int N,const double* pars,const double *X,const double *Y,const double *G,double beta,double *der){
 constexpr int D=(L+2)*K;
 double inv=1./sqrt(double(K)),total=0,gb=0;
 alignas(64) double p[L+2][K],out[L+2][K]={};
 for(int j=0;j<K;j++){
    double avg=0;
    for(int i=0;i<L;i++)avg+=pars[1+i*K+j]/L;
    for(int i=0;i<L;i++)p[i][j]=pars[1+i*K+j]-avg;
    p[L][j]=pars[1+L*K+j];p[L+1][j]=pars[1+(L+1)*K+j]*inv;
 }
 for(int n=0;n<N;n++){
    alignas(64) double f[2][K],fp[2][K],fb[2][K],fpp[2][K],fpb[2][K];
    double dx[L]={};double err=pars[0]-Y[n];
    for(int r=0;r<2;r++){
       alignas(64) double t[K]={};
       for(int i=0;i<L;i++){
         double x=X[n*L+(r? L-1-i:i)];
         for(int j=0;j<K;j++)t[j]+=p[i][j]*x;
       }
       double v=0;
       for(int j=0;j<K;j++){
          double b=p[L][j],z=t[j]+b,w=t[j]-b;
          double s=sqrt(1+z*z),q=sqrt(1+w*w),si=1/s,qi=1/q;
          f[r][j]=.5*(s+q);
          fp[r][j]=.5*(z*si+w*qi);fb[r][j]=.5*(z*si-w*qi);
          if(grad){
              fpp[r][j]=.5*(si*si*si+qi*qi*qi);fpb[r][j]=.5*(si*si*si-qi*qi*qi);
          }
          v+=f[r][j]*p[L+1][j];
       }
       err+=.5*v;
       if(grad)for(int i=0;i<L;i++){
          double s=0;
          for(int j=0;j<K;j++)s+=p[i][j]*p[L+1][j]*fp[r][j];
          dx[r?L-1-i:i]+=.5*s;
       }
    }
    total+=err*err;gb+=2*err;
    if(grad)for(int i=0;i<L;i++){
        dx[i]-=G[n*L+i];total+=beta*dx[i]*dx[i];dx[i]*=beta;
    }
    for(int r=0;r<2;r++){
       alignas(64) double t[K]={},dz[K],df[K];
       if(grad)for(int i=0;i<L;i++){
         double d=dx[r?L-1-i:i];
         for(int j=0;j<K;j++)t[j]+=p[i][j]*d;
       }
       for(int j=0;j<K;j++){
          double a=p[L+1][j];
          out[L+1][j]+=err*f[r][j]+(grad?t[j]*fp[r][j]:0.);
          out[L][j]+=a*(err*fb[r][j]+(grad?t[j]*fpb[r][j]:0.));
          dz[j]=a*(err*fp[r][j]+(grad?t[j]*fpp[r][j]:0.));
          df[j]=a*fp[r][j];
       }
       for(int i=0;i<L;i++){
         int ii=r?L-1-i:i;
         double x=X[n*L+ii],d=dx[ii];
         for(int j=0;j<K;j++)out[i][j]+=x*dz[j]+(grad?d*df[j]:0.);
       }
    }
 }
 der[0]=gb/N;
 for(int j=0;j<K;j++){
   double m=0;for(int i=0;i<L;i++)m+=out[i][j]/L;
   for(int i=0;i<L;i++)der[1+i*K+j]=(out[i][j]-m)/N;
   der[1+L*K+j]=out[L][j]/N;der[1+(L+1)*K+j]=out[L+1][j]*inv/N;
 }
 return total/N;
}
extern "C" double compute(int L,int N,const double* p,const double* X,const double* Y,const double* G,double b,double* d){
 #define CHOOSE(x) if(L==x)return b?calc<x,true>(N,p,X,Y,G,b,d):calc<x,false>(N,p,X,Y,G,b,d);
 CHOOSE(6) CHOOSE(8) CHOOSE(10)
 return -1;
}
