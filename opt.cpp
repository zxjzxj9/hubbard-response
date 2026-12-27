// Small fixed-dimensional spectral projected gradient solver. Each test case
// is independent. The hidden weights already contain both reflection copies.
#include <cmath>
#include <algorithm>
#include <array>
using V=std::array<double,DIM>;
double dot(const V &x,const V &y){
 double v=0.;for(int i=0;i<DIM;i++)v+=x[i]*y[i];return v;
}
V step(const V &x, double a,const V &d){
 V z;for(int i=0;i<DIM;i++)z[i]=x[i]+a*d[i];return z;
}
V project(V z, bool density, double radius){
 double mean=0.;for(double a:z)mean+=a/double(DIM);
 for(double &a:z)a-=mean;
 double lo=*std::min_element(z.begin(),z.end()),hi=*std::max_element(z.begin(),z.end());
 if(density){
   if(lo>=-4 && hi<=4) return z;
   // clip(x - shift, -4, 4), sum zero
   for(int j=0;j<50;j++){
     double c=(lo+hi)*.5,s=0; for(double a:z)s+=std::clamp(a-c,-4.,4.);
     if(s>0)lo=c;else hi=c;
   }
   for(double &a:z)a=std::clamp(a-(lo+hi)*.5,-4.,4.);
 }else{
   // Projection onto centered raw potentials with range <= 2*radius.
   // Choose the clipping interval so clipping leaves the mean unchanged.
   if(hi-lo<=2*radius)return z;
   lo+=radius;hi-=radius;
   for(int j=0;j<50;j++){
     double c=(lo+hi)*.5,s=0; for(double a:z)s+=std::clamp(a,c-radius,c+radius)-a;
     if(s<0)lo=c;else hi=c;
   }
   double c=(lo+hi)*.5;for(double &a:z)a=std::clamp(a,c-radius,c+radius);
 }
 return z;
}
double objective(const double* w, int k, const V &x, const V& q, V& g){
 double y=*w++ +dot(q,x);g=q;
 if(k==-1){
    for(int i=0;i<DIM;i++){
        double h=0.;
        for(int j=0;j<DIM;j++) h+=(*w++)*x[j];
        y+=.5*h*x[i];g[i]+=h;
    }
    for(int i=0;i<DIM-1;i++,w+=3){
        double d=x[i+1]-x[i],z=d*d;
        y+=z*z*(w[0]+z*(w[1]+z*w[2]));
        double a=d*z*(4*w[0]+z*(6*w[1]+8*z*w[2]));
        g[i]-=a;g[i+1]+=a;
    }
    return y;
 }
 for(int j=0;j<k;j++,w+=DIM+2){
     double z=0.;for(int i=0;i<DIM;i++)z+=x[i]*w[i];
     double l=z+w[DIM],r=z-w[DIM],s=sqrt(1.+l*l),t=sqrt(1.+r*r);
     y+=w[DIM+1]*(s+t);
     double u=w[DIM+1]*(l/s+r/t);
     for(int i=0;i<DIM;i++)g[i]+=w[i]*u;
 }
 return y;
}
extern "C" void solve_many(const double* w,int k, int n, const double *qraw,
              const double *start, int density, double radius, double *out){
 for(int i=0;i<n;i++,out+=DIM+3,start+=DIM,qraw+=DIM){
  V x,q,g; for(int j=0;j<DIM;j++){x[j]=start[j];q[j]=qraw[j];}
  x=project(x,density,radius);
  double f=objective(w,k,x,q,g),a=3.;
  int it;
  for(it=0;it<1000;it++){
   V z=project(step(x,-a,g),density,radius),d=step(z,-1.,x),h;
   double slope=dot(d,g);
   if(dot(d,d)<1.e-17*std::min(a*a,1.)) break;
   double scale=1.,fz=objective(w,k,z,q,h);
   for(int l=0;l<35 && fz>f+.0001*scale*slope+1.e-13;l++){
      scale*=.5;z=step(x,scale,d);fz=objective(w,k,z,q,h);
   }
   V dg=step(h,-1.,g);
   double curv=dot(d,dg);
   a=curv>0?std::clamp(scale*dot(d,d)/curv,.002,2000.):10.;
   x=z;g=h;f=fz;
  }
  V res=step(project(step(x,-1,g),density,radius),-1.,x);
  for(int j=0;j<DIM;j++)out[j]=x[j];
  out[DIM]=f;out[DIM+1]=sqrt(dot(res,res));out[DIM+2]=it;
 }
}
