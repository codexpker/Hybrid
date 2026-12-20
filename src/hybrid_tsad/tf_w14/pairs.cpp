// Count strict reversals in O(n log n). Tied scores never count as strict reversals.
#include <algorithm>
#include <vector>
#include <numeric>
#include <cstdint>
#include <cmath>
struct Bit {
    std::vector<int> v;
    Bit(int n): v(n+1,0){}
    void add(int k){ for(++k;k<int(v.size());k+=k&-k)++v[k]; }
    int before(int k){int n=0;for(;k;k-=k&-k)n+=v[k];return n;}
};
extern "C" void flips(int n,const uint8_t* y,const double* base,const double* s,double limit,double* result){
    std::vector<int> idx(n);
    std::iota(idx.begin(),idx.end(),0);
    std::sort(idx.begin(),idx.end(),[&](int i,int j){return base[i]<base[j];});
    std::vector<double> b,q;
    for(int i:idx) if(!y[i]){b.push_back(base[i]);q.push_back(s[i]);}
    std::sort(q.begin(),q.end());
    Bit bit(q.size());
    int added=0;
    for(int j=0;j<n;){
        int end=j+1;
        while(end<n && base[idx[end]]==base[idx[j]])++end;
        for(int z=j;z<end;z++){
            int i=idx[z];
            if(!y[i])continue;
            int right=std::upper_bound(b.begin(),b.end(),base[i])-b.begin();
            int l=std::lower_bound(q.begin(),q.end(),s[i])-q.begin();
            int r=std::upper_bound(q.begin(),q.end(),s[i])-q.begin();
            result[0]+=b.size();
            result[1]+=b.size()-right;
            result[2]+=b.end()-std::upper_bound(b.begin(),b.end(),base[i]+limit);
            result[3]+=added-bit.before(r);
            result[4]+=right-added;
            result[5]+=std::lower_bound(b.begin(),b.end(),base[i]-limit)-b.begin();
            result[6]+=l;
        }
        for(int z=j;z<end;z++){
            int i=idx[z];
            if(!y[i]){bit.add(std::lower_bound(q.begin(),q.end(),s[i])-q.begin());++added;}
        }
        for(int z=j;z<end;z++){
            int i=idx[z];
            if(y[i])result[6]-=bit.before(std::lower_bound(q.begin(),q.end(),s[i])-q.begin());
        }
        j=end;
    }
}
