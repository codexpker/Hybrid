// Preassign phase before resampling. Keep full tied groups, including block duplicates.
#include <cstdint>
#include <limits>
extern "C" void phase(int n,int blocks,int draws,const int32_t* id,const uint8_t* stage,
 const uint8_t* end,const uint8_t* alarm,const int32_t* counts,double* result){
 for(int j=0;j<draws;++j){
    const auto* w=counts+j*blocks;
    double total=0,pos=0,rec=0,fp=0,g[4]={},v[4]={};
    for(int i=0;i<n;++i){
        int s=stage[i], k=w[id[i]];
        total+=k;
        if(s==4){rec+=k;fp+=alarm[i]*k;}
        else if(s){pos+=k;g[s]+=k;}
        if(end[i] && (g[1]+g[2]+g[3])>0){
            for(int a=1;a<=3;++a){v[a]+=g[a]*pos/total;g[a]=0;}
        }
    }
    for(int a=1;a<=3;++a)result[4*j+a-1]=pos?v[a]/pos:std::numeric_limits<double>::quiet_NaN();
    result[4*j+3]=rec?fp/rec:std::numeric_limits<double>::quiet_NaN();
 }
}
