// Whole-window multiplicities. Every copy of the original ID is excluded
// from both numerator and denominator of the off-diagonal AUC.
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
extern "C" void triples(int n,int draws,const double* x,const int* w,double cut,double* out){
 std::vector<int> idx(n),l(2*n),r(2*n),cum(n+1);
 std::vector<double> a(n);
 std::iota(idx.begin(),idx.end(),0);
 std::sort(idx.begin(),idx.end(),[&](int i,int j){return x[3*i]<x[3*j];});
 for(int i=0;i<n;i++)a[i]=x[3*idx[i]];
 for(int i=0;i<2*n;i++){
  double z=x[3*(i/2)+1+i%2];
  l[i]=std::lower_bound(a.begin(),a.end(),z)-a.begin();
  r[i]=std::upper_bound(a.begin(),a.end(),z)-a.begin();
 }
 for(int d=0;d<draws;d++,w+=n,out+=8){
  int sum=0;
  double rep=0;
  for(int i=0;i<n;i++){sum+=w[idx[i]];cum[i+1]=sum;rep+=double(w[i])*w[i];}
  double t=sum;
  double thresh=sum?a[std::upper_bound(cum.begin()+1,cum.end(),sum-1-sum/20)-cum.begin()-1]:0;
  double win=0,tie=0,auc=0,diag=0,fpr=0,tpr=0,fp=0,tp=0;
  for(int i=0;i<n;i++){
   if(!w[i])continue;
   double m=w[i],orig=x[3*i];
   fpr+=m*(orig>thresh);fp+=m*(orig>cut);
   for(int j=2*i;j<2*i+2;j++){
    double z=x[3*i+1+j%2],u=(z>orig)+.5*(z==orig);
    win+=m*u;tie+=m*(z==orig);diag+=m*m*u;
    auc+=m*.5*(cum[l[j]]+cum[r[j]]);
    tpr+=m*(z>thresh);tp+=m*(z>cut);
   }
  }
  out[0]=auc/(2*t*t);
  out[1]=t*t>rep?(auc-diag)/(2*(t*t-rep)):NAN;
  out[2]=win/(2*t);out[3]=tie/(2*t);
  out[4]=sum>=20?fpr/t:NAN;out[5]=sum>=20?tpr/(2*t):NAN;
  out[6]=fp/t;out[7]=tp/(2*t);
 }
}
