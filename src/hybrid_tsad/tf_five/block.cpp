// Re-evaluate weighted ranks with ties intact on synchronized time-block draws.
#include <cstdint>
#include <cmath>
extern "C" void blocks(int n,int groups,int nd,const int* bin,const uint8_t* truth,
 const uint8_t* last,const uint8_t* over,const int* w,double* result) {
 for(int rep=0;rep<nd;++rep){
    const int *mult=w+rep*groups;
    int pos=0,neg=0;
    for(int i=0;i<n;++i)(truth[i]?pos:neg)+=mult[bin[i]];
    double *out=result+rep*10;
    if (!pos || !neg){
      for(int i=0;i<10;++i)out[i]=NAN;
      continue;
    }
    int p=0,q=0,a=0,b=0,p5=0,q5=0,hit[6]={};
    double wins=0,ap=0;
    for(int i=0;i<n;++i){
      int z=mult[bin[i]];
      if(z){
       (truth[i]?a:b)+=z;
       for(int t=0;t<3;++t)if(over[i*3+t])hit[t*2+truth[i]]+=z;
      }
      if (!last[i])continue;
      wins+=a*(neg-q-b*.5);
      p+=a;q+=b;
      if(a)ap+=double(p)*a/(p+q);
      if(q*20<=neg){q5=q;p5=p;}
      a=b=0;
    }
    out[0]=ap/pos;out[1]=wins/pos/neg;
    out[2]=double(q5)/neg;out[3]=double(p5)/pos;
    for(int t=0;t<6;t++)out[4+t]=double(hit[t])/(t%2?pos:neg);
 }
}
