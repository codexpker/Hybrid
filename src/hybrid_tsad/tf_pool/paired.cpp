// Weighted receiver/background bootstrap. The caller sorts decreasingly,
// places controls first in the unsorted vector and repeats each background ID.
#include <cstdint>
extern "C" void paired(const int32_t *order, const uint8_t *last,
                       const uint8_t *above, const int32_t *weight,
                       int n, int negatives, int size, int draws, double *output) {
    const double ratio = double(negatives) / (size - negatives);
    for (int b = 0; b < draws; ++b) {
        int n0=0, n1=0, group0=0, group1=0, fp=0, tp=0, empirical0=0, empirical1=0;
        double wins=0, precision=0;
        for (int j=0; j<size; ++j) {
            const int i=order[j], mult=weight[b*n + i%n];
            if (i<negatives) {
                group0+=mult;
                fp+=mult*above[j];
            } else {
                group1+=mult;
                tp+=mult*above[j];
            }
            if (!last[j]) continue;
            wins+=group1*(negatives-n0-.5*group0);
            n0+=group0;
            n1+=group1;
            if (group1) precision+=group1*(ratio*n1)/(n0+ratio*n1);
            if (20*n0<=negatives) {
                empirical0=n0;
                empirical1=n1;
            }
            group0=group1=0;
        }
        double *p=output+6*b;
        p[0]=wins/(double(n0)*n1);
        p[1]=precision/n1;
        p[2]=double(empirical0)/n0;
        p[3]=double(empirical1)/n1;
        p[4]=double(fp)/n0;
        p[5]=double(tp)/n1;
    }
}
