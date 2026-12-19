// Evaluate the fixed 250-threshold, radius 0..100 protocol on ordered block draws.
// Reuse the descending score permutation and only touch fringes for range expansion.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
constexpr int Q=250, K=1024;
struct Event { int a,b,first; };
}
extern "C" void volumes(int n,int groups,int draws,const int *idx,const uint8_t *last,
 const uint8_t *y,const int *weights,const int *order,double *output){
 std::vector<uint8_t> first(n),rank(n+K*groups);
 std::vector<Event> spans;
 std::vector<double> ext(rank.size());
 std::vector<uint8_t> truth(rank.size());

 for(int r=0;r<draws;r++){
  const int *w=weights+r*groups;
  int total=groups*K-w[groups-1]*(groups*K-n);
  int count=0,positive=0,bin=0;
  int pred[Q]={},raw[Q]={};
  for(int i=0;i<n;){
   int start=i,p=0,q=0;
   do{int j=idx[i],m=w[j/K]; q+=m; p+=m*y[j];}while(!last[i++]);
   if(!q)continue;
   for(int j=start;j<i;j++)first[idx[j]]=bin;
   count+=q;positive+=p;
   while(bin<Q && (bin==249 ? total-1 : int(((total-1)/249.0)*bin))<count){
    pred[bin]=count;raw[bin]=positive;bin++;
   }
  }
  if(!positive||positive==total){
   output[2*r]=output[2*r+1]=NAN;
   continue;
  }
  spans.clear();
  int t=0;bool prev=false;
  for(int j=0;j<groups;j++){
   int a=order[r*groups+j]*K;
   for(int i=a;i<std::min(n,a+K);i++,t++){
    rank[t]=first[i];truth[t]=y[i];
    if(y[i]){
     if(!prev)spans.push_back({t,t,rank[t]});
     Event &e=spans.back();e.b=t;e.first=std::min(e.first,int(rank[t]));
    }
    prev=y[i];
   }
  }
  double sumpr=0,sumroc=0;
  for(int step=0;step<=100;step++){
   int h=step/2,stop=-1,best=Q,events=0;
   int hits[Q]={};
   double extra[Q]={},decay[51]={};
   for(int i=1;i<=h;i++)decay[i]=std::sqrt(1.-double(i)/step);
   for(int z=0;z<int(spans.size());z++){
    Event e=spans[z];
    int left=std::max(0,e.a-h),right=std::min(total-1,e.b+h);
    if(left>stop){
     if(best<Q)hits[best]++;
     events++;best=Q;
    }
    stop=right;best=std::min(best,e.first);
    for(int i=left;i<e.a;i++)best=std::min(best,int(rank[i]));
    for(int i=e.b+1;i<=right;i++)best=std::min(best,int(rank[i]));
    // A short event does not block the extension of another event behind it.
    auto add=[&](int i,int distance){
     if(truth[i] || ext[i]==1)return;
     double next=std::min(1.,ext[i]+decay[distance]);
     extra[rank[i]]+=next-ext[i];ext[i]=next;
    };
    for(int i=left;i<e.a;i++)add(i,e.a-i);
    for(int i=e.b+1;i<=right;i++)add(i,i-e.b);
   }
   for(const auto& e:spans){
    std::fill(ext.begin()+std::max(0,e.a-h),ext.begin()+e.a,0.);
    std::fill(ext.begin()+e.b+1,ext.begin()+std::min(total,e.b+h+1),0.);
   }
   hits[best]++;
   double x=0,u=0,prev_t=0,prev_f=0;
   for(int j=0;j<Q;j++){
    x+=extra[j];u+=hits[j];
    double tp=raw[j]+x,pn=positive+x*.5;
    double tpr=std::min(1.,tp/pn)*u/events,fpr=(pred[j]-tp)/(total-pn);
    sumpr+=(tpr-prev_t)*tp/pred[j];
    sumroc+=(fpr-prev_f)*(tpr+prev_t)*.5;
    prev_t=tpr;prev_f=fpr;
   }
   sumroc+=(1.-prev_f)*(1.+prev_t)*.5;
  }
  output[2*r]=sumpr/101;
  output[2*r+1]=sumroc/101;
 }
}
