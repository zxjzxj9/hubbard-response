// Matrix-free preconditioned conjugate-gradient ED. Minimize the Rayleigh
// quotient on the full spin-exchange-even subspace in an orthonormal basis.
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
using vec=vector<double>;
inline double dot(const vec& a,const vec& b){
 double t=0; for(int i=0;i<(int)a.size();i++)t+=a[i]*b[i];return t;
}
extern "C" int ground(int n, const int *row, const int *col, const double *weight,
 const double* diag, const double *start, double *solution, double* info){
 auto mv=[&](const vec& a,vec& out){
   for(int i=0;i<n;i++){
     double s=diag[i]*a[i];
     for(int j=row[i];j<row[i+1];j++)s+=weight[j]*a[col[j]];
     out[i]=s;
   }
 };
 vec x(start,start+n),h(n),p(n),hp(n),z(n),inv(n);
 mv(x,h);
 double e=dot(x,h)/dot(x,x),prev=1;
 const double shift=min(e,*min_element(diag,diag+n)-.3);
 for(int i=0;i<n;i++)inv[i]=1./(diag[i]-shift+.05);
 for(int k=0;k<800;k++){
    if(k%40==0){
      double ns=1/sqrt(dot(x,x));for(auto& a:x)a*=ns;
      mv(x,h);e=dot(x,h);
    }
    double rr=0,rz=0;
    for(int i=0;i<n;i++){
      double r=e*x[i]-h[i];rr+=r*r; z[i]=r*inv[i];rz+=r*z[i];
    }
    if(rr<1.e-20){
      copy(x.begin(),x.end(),solution);info[0]=e;info[1]=sqrt(rr);return k;
    }
    double b=k?rz/prev:0;prev=rz;
    double pr=0;
    for(int i=0;i<n;i++){p[i]=z[i]+b*p[i];pr+=x[i]*p[i];}
    double pn=0;
    for(int i=0;i<n;i++){p[i]-=pr*x[i];pn+=p[i]*p[i];}
    mv(p,hp);
    double off=dot(h,p),den=dot(p,hp)-e*pn;
    double alpha=den>=0 ? -2*off/(den+sqrt(den*den+4*pn*off*off)) :
      (den-sqrt(den*den+4*pn*off*off))/(2*pn*off);
    double ns=1./sqrt(1+pn*alpha*alpha);
    e+=alpha*off;
    for(int i=0;i<n;i++){x[i]=(x[i]+alpha*p[i])*ns;h[i]=(h[i]+alpha*hp[i])*ns;}
 }
 return -1;
}
